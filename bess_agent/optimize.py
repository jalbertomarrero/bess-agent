"""Deterministic LP dispatch optimizer and Swiss policy-regime switch.

Solves behind-the-meter BESS co-optimization (self-consumption, monthly peak
shaving, and Day-Ahead spot arbitrage) as a monthly-coupled sparse linear
program using SciPy's HiGHS solver (lazy-imported so core package imports stay
lightweight).

Windowing & foresight caveat:
    The profile is partitioned by calendar month ``(year, month)`` and solved
    as one sparse LP per month, carrying end-of-month state of charge into the
    start of the next month (starting at ``soc_min * capacity_kwh`` in month 1).
    This keeps monthly demand-charge coupling exact while solving a full year
    at 15-minute resolution (~35,040 steps) in under 2 seconds. Because the
    optimizer has perfect foresight within each month, treat LP results as a
    deterministic upper bound on dispatch value.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulate import Battery, SimResult, Tariff, _check_inputs, cost_breakdown

REGIMES = ("da_only", "single_imbalance_2026", "flexibility_stack")

_TIE_BREAKER_EUR_PER_KWH = 1e-9


@dataclass(frozen=True)
class PolicyRegime:
    """Policy and market-participation regime for LP dispatch optimization."""

    name: str = "da_only"
    reserve_kw: float = 0.0
    reserve_duration_h: float = 0.25
    reserve_price_eur_per_kw_year: float = 0.0
    vpp_fee_share: float = 0.20
    max_import_kw: float | None = None
    max_export_kw: float | None = None

    def __post_init__(self) -> None:
        if self.name not in REGIMES:
            raise ValueError(f"unknown regime {self.name!r}; choose from {REGIMES}")
        if self.reserve_kw < 0:
            raise ValueError("reserve_kw must be >= 0")
        if self.reserve_duration_h < 0:
            raise ValueError("reserve_duration_h must be >= 0")
        if self.reserve_price_eur_per_kw_year < 0:
            raise ValueError("reserve_price_eur_per_kw_year must be >= 0")
        if not 0.0 <= self.vpp_fee_share < 1.0:
            raise ValueError("vpp_fee_share must be in [0, 1)")
        if self.max_import_kw is not None and self.max_import_kw < 0:
            raise ValueError("max_import_kw must be >= 0")
        if self.max_export_kw is not None and self.max_export_kw < 0:
            raise ValueError("max_export_kw must be >= 0")


def _effective_limit(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _check_aligned_series(name: str, s: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    if not isinstance(s, pd.Series) or not s.index.equals(index):
        raise ValueError(f"{name} must be a pd.Series aligned to load_kw.index")
    if s.isna().any():
        raise ValueError(f"{name} contains NaN values")
    return s.to_numpy(dtype=float)


def _imbalance_cost_breakdown(
    grid_kw: pd.Series,
    scheduled_net_kw: np.ndarray,
    spot: pd.Series,
    imbalance_eur_mwh: pd.Series,
    tariff: Tariff,
    dt_h: float,
) -> dict:
    """Cost breakdown under Switzerland's Single Imbalance Pricing (Jan 2026).

    Day-Ahead energy is settled on ``scheduled_net_kw`` at ``spot``; metered
    grid fees and monthly demand charges apply to ``grid_kw``; deviations
    ``(grid_kw - scheduled_net_kw)`` settle symmetrically at
    ``imbalance_eur_mwh``.
    """
    g = grid_kw.to_numpy(dtype=float)
    s = spot.to_numpy(dtype=float)
    imb = imbalance_eur_mwh.to_numpy(dtype=float)

    imp = np.clip(g, 0.0, None)
    exp = np.clip(-g, 0.0, None)
    sched_imp = np.clip(scheduled_net_kw, 0.0, None)
    sched_exp = np.clip(-scheduled_net_kw, 0.0, None)

    da_import_energy = float((sched_imp * dt_h * (s / 1000.0)).sum())
    grid_adder_cost = float((imp * dt_h * tariff.grid_adder_eur_per_kwh).sum())
    import_cost = da_import_energy + grid_adder_cost
    export_rev = float(
        (sched_exp * dt_h * np.clip(s, 0.0, None) / 1000.0 * tariff.export_factor).sum()
    )
    monthly_peak = pd.Series(imp, index=grid_kw.index).groupby(
        [grid_kw.index.year, grid_kw.index.month]
    ).max()
    demand = float(monthly_peak.sum() * tariff.demand_charge_eur_per_kw_month)
    imbalance_cost = float(((g - scheduled_net_kw) * dt_h * (imb / 1000.0)).sum())
    return {
        "import_kwh": float(imp.sum() * dt_h),
        "export_kwh": float(exp.sum() * dt_h),
        "import_cost_eur": import_cost,
        "export_revenue_eur": export_rev,
        "demand_charge_eur": demand,
        "imbalance_cost_eur": imbalance_cost,
        "total_cost_eur": import_cost - export_rev + demand + imbalance_cost,
        "peak_import_kw": float(imp.max()),
    }


def _solve_month_lp(
    net: np.ndarray,
    imp_price: np.ndarray,
    exp_price: np.ndarray,
    dt: float,
    power_max: float,
    eta: float,
    e_min: float,
    e_max: float,
    e_init: float,
    demand_charge: float,
    degradation_cost: float,
    max_import_kw: float | None,
    max_export_kw: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve one calendar month of behind-the-meter BESS LP co-optimization.

    Decision variable layout (5*T + 1 continuous variables):
        [0 .. T-1]     c_t     battery AC charge power (kW)
        [T .. 2T-1]    d_t     battery AC discharge power (kW)
        [2T .. 3T-1]   e_t     battery stored energy at end of step t (kWh)
        [3T .. 4T-1]   g_pos_t grid import power (kW)
        [4T .. 5T-1]   g_neg_t grid export power (kW)
        [5T]           P_m     monthly peak import power (kW)

    When every step is convex (imp_price >= max(exp_price, 0)), the problem is
    a pure LP. For rare deep-negative-price steps, physical exclusivity is
    enforced via variable bounds where sign is determined and minimal binary
    indicators only when grid flow can cross zero under non-convex pricing.
    """
    from scipy import sparse
    from scipy.optimize import linprog

    n = len(net)
    t_idx = np.arange(n, dtype=int)

    # Handle rare deep-negative-price steps without binaries whenever sign is
    # determined by bounds:
    # - When imp_price < 0 (or exp_price < 0 with net < 0) and net <= max_import_kw,
    #   discharging loses money -> d_t = 0.
    # - When imp_price < exp_price and d_t == 0 and net >= 0, site cannot export -> g_neg_t = 0.
    # - When imp_price < exp_price and net + power_max <= 0, site cannot import -> g_pos_t = 0.
    neg_incentive = (imp_price < 0.0) | ((exp_price < 0.0) & (net < 0.0))
    if max_import_kw is not None:
        forbid_dis = neg_incentive & (net <= max_import_kw)
    else:
        forbid_dis = neg_incentive

    nc_grid = imp_price < exp_price
    forbid_exp = nc_grid & forbid_dis & (net >= 0.0)
    forbid_imp = nc_grid & (net + power_max <= 0.0)
    grid_nc = np.flatnonzero(nc_grid & ~forbid_exp & ~forbid_imp)

    n_z = len(grid_nc)
    n_vars = 5 * n + 1 + n_z

    off_c = 0
    off_d = n
    off_e = 2 * n
    off_gp = 3 * n
    off_gn = 4 * n
    idx_pm = 5 * n
    off_z = 5 * n + 1

    # Objective vector (minimize total EUR cost)
    obj = np.zeros(n_vars, dtype=float)
    obj[off_c : off_c + n] = dt * _TIE_BREAKER_EUR_PER_KWH
    obj[off_d : off_d + n] = dt * (degradation_cost + _TIE_BREAKER_EUR_PER_KWH) / eta
    obj[off_gp : off_gp + n] = dt * imp_price
    obj[off_gn : off_gn + n] = -dt * exp_price
    obj[idx_pm] = demand_charge

    # Equality constraints (2*n rows):
    #   [0 .. n-1]    g_pos_t - g_neg_t - c_t + d_t = net_t
    #   [n .. 2n-1]   e_t - e_{t-1} - (eta * dt) * c_t + (dt / eta) * d_t = 0
    eq_rows_parts = [
        t_idx, t_idx, t_idx, t_idx,
        n + t_idx, n + t_idx, n + t_idx,
    ]
    eq_cols_parts = [
        off_gp + t_idx, off_gn + t_idx, off_c + t_idx, off_d + t_idx,
        off_e + t_idx, off_c + t_idx, off_d + t_idx,
    ]
    eq_vals_parts = [
        np.ones(n), -np.ones(n), -np.ones(n), np.ones(n),
        np.ones(n), np.full(n, -eta * dt), np.full(n, dt / eta),
    ]
    if n > 1:
        t_prev = np.arange(1, n, dtype=int)
        eq_rows_parts.append(n + t_prev)
        eq_cols_parts.append(off_e + t_prev - 1)
        eq_vals_parts.append(-np.ones(n - 1))

    a_eq = sparse.coo_matrix(
        (
            np.concatenate(eq_vals_parts),
            (np.concatenate(eq_rows_parts), np.concatenate(eq_cols_parts)),
        ),
        shape=(2 * n, n_vars),
    ).tocsc()

    b_eq = np.zeros(2 * n, dtype=float)
    b_eq[:n] = net
    b_eq[n] = e_init

    # Inequality constraints:
    #   [0 .. n-1]    g_pos_t - P_m <= 0
    ub_rows_parts = [t_idx, t_idx]
    ub_cols_parts = [off_gp + t_idx, np.full(n, idx_pm, dtype=int)]
    ub_vals_parts = [np.ones(n), -np.ones(n)]
    n_ub = n

    if n_z > 0:
        z_k = np.arange(n_z, dtype=int)
        m_imp = np.maximum(net[grid_nc] + power_max, 0.0)
        if max_import_kw is not None:
            m_imp = np.minimum(m_imp, max_import_kw)
        m_exp = np.maximum(-net[grid_nc] + power_max, 0.0)
        if max_export_kw is not None:
            m_exp = np.minimum(m_exp, max_export_kw)

        # g_pos_t - m_imp * z_k <= 0
        r1 = n_ub + z_k
        ub_rows_parts.extend([r1, r1])
        ub_cols_parts.extend([off_gp + grid_nc, off_z + z_k])
        ub_vals_parts.extend([np.ones(n_z), -m_imp])
        n_ub += n_z

        # g_neg_t + m_exp * z_k <= m_exp
        r2 = n_ub + z_k
        ub_rows_parts.extend([r2, r2])
        ub_cols_parts.extend([off_gn + grid_nc, off_z + z_k])
        ub_vals_parts.extend([np.ones(n_z), m_exp])
        n_ub += n_z
        b_ub_z = np.concatenate([np.zeros(n_z), m_exp])
    else:
        b_ub_z = np.empty(0, dtype=float)

    a_ub = sparse.coo_matrix(
        (
            np.concatenate(ub_vals_parts),
            (np.concatenate(ub_rows_parts), np.concatenate(ub_cols_parts)),
        ),
        shape=(n_ub, n_vars),
    ).tocsc()
    b_ub = np.concatenate([np.zeros(n, dtype=float), b_ub_z])

    # Variable bounds
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[off_c : off_c + n] = power_max
    ub[off_d : off_d + n] = np.where(forbid_dis, 0.0, power_max)
    lb[off_e : off_e + n] = e_min
    ub[off_e : off_e + n] = e_max
    if max_import_kw is not None:
        ub[off_gp : off_gp + n] = max_import_kw
        ub[idx_pm] = max_import_kw
    if max_export_kw is not None:
        ub[off_gn : off_gn + n] = max_export_kw
    if np.any(forbid_imp):
        ub[off_gp : off_gp + n] = np.where(forbid_imp, 0.0, ub[off_gp : off_gp + n])
    if np.any(forbid_exp):
        ub[off_gn : off_gn + n] = np.where(forbid_exp, 0.0, ub[off_gn : off_gn + n])
    if n_z > 0:
        ub[off_z : off_z + n_z] = 1.0

    integrality = None
    options = None
    if n_z > 0:
        integrality = np.zeros(n_vars, dtype=int)
        integrality[off_z : off_z + n_z] = 1
        options = {"mip_rel_gap": 1e-4, "time_limit": 5.0}

    res = linprog(
        c=obj,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=np.column_stack((lb, ub)),
        integrality=integrality,
        method="highs",
        options=options,
    )
    if not res.success or res.x is None:
        raise ValueError(f"LP solver failed ({res.status}): {res.message}")

    x = res.x
    ch = np.clip(x[off_c : off_c + n], 0.0, None)
    dis = np.clip(x[off_d : off_d + n], 0.0, None)
    soc = np.clip(x[off_e : off_e + n], e_min, e_max)
    return ch, dis, soc


def optimize_dispatch(
    load_kw: pd.Series,
    pv_kw: pd.Series,
    spot_eur_mwh: pd.Series,
    battery: Battery | None,
    tariff: Tariff,
    regime: PolicyRegime | str = "da_only",
    degradation_cost_eur_per_kwh: float = 0.01,
    imbalance_eur_mwh: pd.Series | None = None,
    forecast_error_kw: pd.Series | None = None,
    reserve_price_eur_per_mw_h: pd.Series | None = None,
) -> SimResult:
    """Co-optimize battery dispatch via monthly-coupled sparse LP (HiGHS).

    Parameters
    ----------
    load_kw, pv_kw, spot_eur_mwh:
        Aligned, regular-step ``pd.Series`` with ``DatetimeIndex`` and no NaNs.
    battery:
        Battery specification, or ``None`` for a no-battery baseline.
    tariff:
        Tariff parameters (spot adder, monthly demand charge, export factor,
        and optional grid connection limits).
    regime:
        ``PolicyRegime`` instance or regime name from ``REGIMES``.
    degradation_cost_eur_per_kwh:
        Throughput cost applied to battery-side discharged energy (EUR/kWh) to
        reflect cycling wear and avoid zero-margin cycling. Must be ``>= 0``.
    imbalance_eur_mwh, forecast_error_kw:
        Used when ``regime.name == "single_imbalance_2026"``.
        ``imbalance_eur_mwh`` is required (15-min aligned, no NaNs).
        ``forecast_error_kw`` defaults to ``None`` (0.0 everywhere: pure
        passive balancing where the Day-Ahead schedule equals ``net_kw``);
        when supplied, ``(grid_kw - (net_kw - forecast_error_kw))`` settles at
        ``imbalance_eur_mwh``.
    reserve_price_eur_per_mw_h:
        Optional gross ancillary capacity price series in ``EUR/MW/h`` (aligned
        to ``load_kw.index``, non-negative, no NaNs) used when
        ``regime.name == "flexibility_stack"``. Falls back to scalar
        ``regime.reserve_price_eur_per_kw_year`` when ``None``. Net-to-site
        revenue applies ``(1 - regime.vpp_fee_share)``.

    Returns
    -------
    SimResult
        Compatible with ``simulate()``, ``evaluate_result()``, ``evaluate_case()``,
        and ``sweep_sizes()``. ``strategy`` is set to ``f"lp:{regime.name}"``.
    """
    reg = PolicyRegime(regime) if isinstance(regime, str) else regime
    if not isinstance(reg, PolicyRegime):
        raise ValueError("regime must be a PolicyRegime or regime name string")
    if degradation_cost_eur_per_kwh < 0:
        raise ValueError("degradation_cost_eur_per_kwh must be >= 0")

    dt = _check_inputs(load_kw, pv_kw, spot_eur_mwh)
    idx = load_kw.index
    net = (load_kw - pv_kw).to_numpy(dtype=float)
    spot = spot_eur_mwh.to_numpy(dtype=float)
    n_total = len(net)

    # Validate regime-specific inputs and compute effective marginal prices
    scheduled_net: np.ndarray | None = None
    if reg.name == "single_imbalance_2026":
        if imbalance_eur_mwh is None:
            raise ValueError("single_imbalance_2026 requires imbalance_eur_mwh")
        imb = _check_aligned_series("imbalance_eur_mwh", imbalance_eur_mwh, idx)
        if forecast_error_kw is None:
            err = np.zeros(n_total, dtype=float)
        else:
            err = _check_aligned_series("forecast_error_kw", forecast_error_kw, idx)
        scheduled_net = net - err
        imp_price = imb / 1000.0 + tariff.grid_adder_eur_per_kwh
        exp_price = imb / 1000.0
        baseline = _imbalance_cost_breakdown(
            pd.Series(net, index=idx), scheduled_net, spot_eur_mwh, imbalance_eur_mwh, tariff, dt
        )
    else:
        imp_price = spot / 1000.0 + tariff.grid_adder_eur_per_kwh
        exp_price = np.maximum(spot, 0.0) / 1000.0 * tariff.export_factor
        baseline = cost_breakdown(pd.Series(net, index=idx), spot_eur_mwh, tariff, dt)

    strategy_label = f"lp:{reg.name}"
    zeros = pd.Series(0.0, index=idx)
    if battery is None:
        if reg.name == "flexibility_stack" and reg.reserve_kw > 0:
            raise ValueError("flexibility_stack with reserve_kw > 0 requires a Battery")
        return SimResult(
            strategy_label,
            None,
            pd.Series(net, index=idx, name="grid_kw"),
            zeros.rename("charge_kw"),
            zeros.rename("discharge_kw"),
            zeros.rename("soc_kwh"),
            baseline,
            baseline,
            None,
            dt,
        )

    eta = battery.one_way_eff
    e_min = battery.soc_min * battery.capacity_kwh
    e_max = battery.soc_max * battery.capacity_kwh
    power_max = battery.power_kw

    reserve_rev = 0.0
    if reg.name == "flexibility_stack":
        if reg.reserve_kw > battery.power_kw:
            raise ValueError(
                f"reserve_kw ({reg.reserve_kw}) exceeds battery.power_kw ({battery.power_kw})"
            )
        e_res = reg.reserve_kw * reg.reserve_duration_h
        if e_min + e_res >= e_max - e_res:
            raise ValueError(
                f"reserve energy headroom ({2 * e_res:.2f} kWh symmetric) collapses usable "
                f"SoC corridor ({e_max - e_min:.2f} kWh)"
            )
        power_max = battery.power_kw - reg.reserve_kw
        e_min = e_min + e_res
        e_max = e_max - e_res
        if reserve_price_eur_per_mw_h is not None:
            res_p = _check_aligned_series(
                "reserve_price_eur_per_mw_h", reserve_price_eur_per_mw_h, idx
            )
            if (res_p < 0.0).any():
                raise ValueError("reserve_price_eur_per_mw_h must be >= 0")
            gross_rev = float((reg.reserve_kw / 1000.0) * (res_p * dt).sum())
        else:
            span_years = (n_total * dt) / 8760.0
            gross_rev = float(reg.reserve_kw * reg.reserve_price_eur_per_kw_year * span_years)
        reserve_rev = gross_rev * (1.0 - reg.vpp_fee_share)

    max_imp = _effective_limit(tariff.max_import_kw, reg.max_import_kw)
    max_exp = _effective_limit(tariff.max_export_kw, reg.max_export_kw)

    ch_all = np.zeros(n_total, dtype=float)
    dis_all = np.zeros(n_total, dtype=float)
    soc_all = np.zeros(n_total, dtype=float)

    # Partition into contiguous calendar months (year, month) in chronological order
    month_keys = idx.year * 12 + idx.month
    boundaries = np.flatnonzero(np.diff(month_keys) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n_total]))

    e_init = e_min
    for s_i, e_i in zip(starts, ends):
        ch_m, dis_m, soc_m = _solve_month_lp(
            net=net[s_i:e_i],
            imp_price=imp_price[s_i:e_i],
            exp_price=exp_price[s_i:e_i],
            dt=dt,
            power_max=power_max,
            eta=eta,
            e_min=e_min,
            e_max=e_max,
            e_init=e_init,
            demand_charge=tariff.demand_charge_eur_per_kw_month,
            degradation_cost=degradation_cost_eur_per_kwh,
            max_import_kw=max_imp,
            max_export_kw=max_exp,
        )
        ch_all[s_i:e_i] = ch_m
        dis_all[s_i:e_i] = dis_m
        soc_all[s_i:e_i] = soc_m
        e_init = float(soc_m[-1])

    grid = pd.Series(net + ch_all - dis_all, index=idx, name="grid_kw")
    if reg.name == "single_imbalance_2026":
        assert scheduled_net is not None and imbalance_eur_mwh is not None
        costs = _imbalance_cost_breakdown(
            grid, scheduled_net, spot_eur_mwh, imbalance_eur_mwh, tariff, dt
        )
    else:
        costs = cost_breakdown(grid, spot_eur_mwh, tariff, dt)
        if reg.name == "flexibility_stack":
            costs["reserve_revenue_eur"] = reserve_rev
            costs["total_cost_eur"] = float(costs["total_cost_eur"] - reserve_rev)

    return SimResult(
        strategy_label,
        battery,
        grid,
        pd.Series(ch_all, index=idx, name="charge_kw"),
        pd.Series(dis_all, index=idx, name="discharge_kw"),
        pd.Series(soc_all, index=idx, name="soc_kwh"),
        costs,
        baseline,
        None,
        dt,
    )
