"""Rule-based battery dispatch simulation for a site with load, PV and spot prices.

Sign conventions: load_kw, pv_kw >= 0; grid_kw > 0 is import, < 0 is export.
Net load = load - pv. The battery sits behind the meter.

Strategies (each evaluated on its own; stacking them is the LP stretch goal):
  self_consumption  charge from PV surplus, discharge to cover net import
  peak_shaving      discharge above a power threshold, recharge below it
  arbitrage         charge in cheap quarter of each day, discharge in the
                    expensive quarter, only if the spread beats losses + margin

All strategies also absorb PV surplus (it would otherwise be exported).
Dispatch is greedy and causal except arbitrage, which uses the day's prices
(day-ahead prices are known) and peak_shaving's auto-threshold, which uses
perfect hindsight of the year's load. Treat results as an optimistic bound
for rule-based control.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

STRATEGIES = ("self_consumption", "peak_shaving", "arbitrage")


@dataclass(frozen=True)
class Battery:
    capacity_kwh: float
    power_kw: float
    roundtrip_eff: float = 0.90
    soc_min: float = 0.05
    soc_max: float = 0.95

    def __post_init__(self) -> None:
        if self.capacity_kwh <= 0:
            raise ValueError("capacity_kwh must be > 0")
        if self.power_kw < 0:
            raise ValueError("power_kw must be >= 0")
        if not 0 < self.roundtrip_eff <= 1:
            raise ValueError("roundtrip_eff must be in (0, 1]")
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError("need 0 <= soc_min < soc_max <= 1")

    @property
    def one_way_eff(self) -> float:
        return math.sqrt(self.roundtrip_eff)

    @property
    def usable_kwh(self) -> float:
        return (self.soc_max - self.soc_min) * self.capacity_kwh


@dataclass(frozen=True)
class Tariff:
    """Simple C&I tariff: spot + per-kWh adder on import, monthly demand charge."""

    grid_adder_eur_per_kwh: float = 0.10  # network fees, levies, supplier margin
    demand_charge_eur_per_kw_month: float = 8.0  # on the monthly peak import kW
    export_factor: float = 1.0  # export price = max(spot, 0) * factor
    max_import_kw: float | None = None  # optional grid connection import cap (kW)
    max_export_kw: float | None = None  # optional grid connection export cap (kW)

    def __post_init__(self) -> None:
        if self.max_import_kw is not None and self.max_import_kw < 0:
            raise ValueError("max_import_kw must be >= 0")
        if self.max_export_kw is not None and self.max_export_kw < 0:
            raise ValueError("max_export_kw must be >= 0")


# Indicative Swiss C&I DSO tariff presets (placeholders, not binding DSO quotes).
# Underlying rates are documented in CHF and converted to EUR via swiss_tariff_preset().
#   grid_adder_chf_per_kwh: network usage (Netznutzung) + Swissgrid/KEV/Stromreserve levies
#   demand_charge_chf_per_kw_month: monthly peak power charge (Leistungspreis)
#   export_factor: feed-in tariff fraction of positive Day-Ahead spot price
SWISS_TARIFF_PRESETS: dict[str, dict[str, float | str]] = {
    "ch_ci_lv": {
        "description": "Indicative Swiss C&I low-voltage (Netzebene 7): 11.5 Rp./kWh grid+levies, 9.50 CHF/kW/mo",
        "grid_adder_chf_per_kwh": 0.115,
        "demand_charge_chf_per_kw_month": 9.50,
        "export_factor": 0.90,
    },
    "ch_ci_mv": {
        "description": "Indicative Swiss C&I medium-voltage (Netzebene 5): 7.5 Rp./kWh grid+levies, 8.00 CHF/kW/mo",
        "grid_adder_chf_per_kwh": 0.075,
        "demand_charge_chf_per_kw_month": 8.00,
        "export_factor": 0.95,
    },
    "ch_ci_hv": {
        "description": "Indicative Swiss C&I high-voltage (Netzebene 3): 5.0 Rp./kWh grid+levies, 6.50 CHF/kW/mo",
        "grid_adder_chf_per_kwh": 0.050,
        "demand_charge_chf_per_kw_month": 6.50,
        "export_factor": 1.00,
    },
}


def swiss_tariff_preset(
    name: str,
    chf_per_eur: float = 0.93,
    max_import_kw: float | None = None,
    max_export_kw: float | None = None,
) -> Tariff:
    """Build an EUR-denominated ``Tariff`` from an indicative Swiss C&I preset.

    Converts the documented CHF/Rp. DSO rates in ``SWISS_TARIFF_PRESETS`` to EUR
    using ``chf_per_eur`` so all downstream simulation, optimization, and
    financial calculations remain strictly EUR-denominated.
    """
    if name not in SWISS_TARIFF_PRESETS:
        raise ValueError(
            f"unknown Swiss tariff preset {name!r}; choose from {tuple(SWISS_TARIFF_PRESETS)}"
        )
    if chf_per_eur <= 0:
        raise ValueError("chf_per_eur must be > 0")
    spec = SWISS_TARIFF_PRESETS[name]
    return Tariff(
        grid_adder_eur_per_kwh=float(spec["grid_adder_chf_per_kwh"]) / chf_per_eur,
        demand_charge_eur_per_kw_month=float(spec["demand_charge_chf_per_kw_month"]) / chf_per_eur,
        export_factor=float(spec["export_factor"]),
        max_import_kw=max_import_kw,
        max_export_kw=max_export_kw,
    )


def _check_inputs(load: pd.Series, pv: pd.Series, spot: pd.Series) -> float:
    if not (load.index.equals(pv.index) and load.index.equals(spot.index)):
        raise ValueError("load, pv and spot must share the same index")
    if not isinstance(load.index, pd.DatetimeIndex) or len(load) < 2:
        raise ValueError("inputs need a DatetimeIndex with at least 2 rows")
    for name, s in (("load", load), ("pv", pv), ("spot", spot)):
        if s.isna().any():
            raise ValueError(f"{name} contains NaN values")
    if np.unique(np.diff(load.index.asi8)).size != 1:
        raise ValueError("time index is not regular (gaps or mixed steps)")
    return float((load.index[1] - load.index[0]) / pd.Timedelta(hours=1))


def cost_breakdown(grid_kw: pd.Series, spot: pd.Series, tariff: Tariff, dt_h: float) -> dict:
    g = grid_kw.to_numpy(dtype=float)
    s = spot.to_numpy(dtype=float)
    imp = np.clip(g, 0.0, None)
    exp = np.clip(-g, 0.0, None)
    import_cost = float((imp * dt_h * (s / 1000.0 + tariff.grid_adder_eur_per_kwh)).sum())
    export_rev = float(
        (exp * dt_h * np.clip(s, 0.0, None) / 1000.0 * tariff.export_factor).sum()
    )
    monthly_peak = pd.Series(imp, index=grid_kw.index).groupby(
        [grid_kw.index.year, grid_kw.index.month]
    ).max()
    demand = float(monthly_peak.sum() * tariff.demand_charge_eur_per_kw_month)
    return {
        "import_kwh": float(imp.sum() * dt_h),
        "export_kwh": float(exp.sum() * dt_h),
        "import_cost_eur": import_cost,
        "export_revenue_eur": export_rev,
        "demand_charge_eur": demand,
        "total_cost_eur": import_cost - export_rev + demand,
        "peak_import_kw": float(imp.max()),
    }


_MODES = {"self_consumption": 0, "peak_shaving": 1, "arbitrage": 2}


def _dispatch(net, dt, power, eta, e_min, e_max, e0, mode, threshold, low, high, cap=None):
    """Core loop on plain Python lists (fast enough; ~35k steps per year).

    ``cap`` (arbitrage only): per-step import limit for grid charging, so charging
    never lifts the monthly peak above what the site would have drawn anyway.
    """
    n = len(net)
    ch = [0.0] * n
    dis = [0.0] * n
    soc = [0.0] * n
    e = e0
    for t in range(n):
        x = net[t]
        cw = 0.0  # wanted charge, kW AC
        dw = 0.0  # wanted discharge, kW AC
        if mode == 0:
            if x < 0:
                cw = -x
            else:
                dw = x
        elif mode == 1:
            if x > threshold:
                dw = x - threshold
            else:
                cw = threshold - x  # headroom: never create a new peak while charging
        else:
            if high[t] and x > 0:
                dw = x
            elif low[t]:
                cw = min(power, max(cap[t] - x, 0.0))
            elif x < 0:
                cw = -x
        if cw > 0:
            c = min(cw, power, (e_max - e) / (eta * dt))
            if c > 0:
                ch[t] = c
                e += c * eta * dt
        elif dw > 0:
            d = min(dw, power, (e - e_min) * eta / dt)
            if d > 0:
                dis[t] = d
                e -= d / eta * dt
        soc[t] = e
    return ch, dis, soc


def auto_peak_threshold(net: np.ndarray, dt: float, battery: Battery, tol_kw: float = 0.1) -> float:
    """Lowest single grid-import threshold the battery can hold all year (bisection).

    Uses hindsight of the whole year and one global threshold, so months with
    lower peaks gain nothing extra. A monthly or LP formulation would do better.
    """
    eta = battery.one_way_eff
    e_min = battery.soc_min * battery.capacity_kwh
    e_max = battery.soc_max * battery.capacity_kwh
    base_peak = float(max(net.max(), 0.0))
    lo = max(base_peak - battery.power_kw, 0.0)
    hi = base_peak
    net_l = net.tolist()
    while hi - lo > tol_kw:
        mid = 0.5 * (lo + hi)
        ch, dis, _ = _dispatch(
            net_l, dt, battery.power_kw, eta, e_min, e_max, e_min, 1, mid, None, None
        )
        peak = float(np.max(net + np.asarray(ch) - np.asarray(dis)))
        if peak <= mid + 1e-6:
            hi = mid
        else:
            lo = mid
    return hi


def _arbitrage_flags(spot: pd.Series, battery: Battery, tariff: Tariff, margin_eur_mwh: float):
    idx = spot.index
    day = idx.normalize()
    g = spot.groupby(day)
    q_lo = g.transform(lambda x: x.quantile(0.25)).to_numpy()
    q_hi = g.transform(lambda x: x.quantile(0.75)).to_numpy()
    s = spot.to_numpy()
    low0, high0 = s <= q_lo, s >= q_hi
    # average price actually paid / earned in each day's cheap and expensive windows
    m_lo = pd.Series(np.where(low0, s, np.nan), index=idx).groupby(day).transform("mean").to_numpy()
    m_hi = pd.Series(np.where(high0, s, np.nan), index=idx).groupby(day).transform("mean").to_numpy()
    adder_mwh = tariff.grid_adder_eur_per_kwh * 1000.0
    # margin per MWh charged: value of delivered energy minus cost of charged energy.
    # The grid adder is paid on charging and avoided on discharging, so it costs the losses.
    viable = (m_hi + adder_mwh) * battery.roundtrip_eff - (m_lo + adder_mwh) > margin_eur_mwh
    return (low0 & viable).tolist(), (high0 & viable).tolist()


@dataclass
class SimResult:
    strategy: str
    battery: Battery | None
    grid_kw: pd.Series
    charge_kw: pd.Series
    discharge_kw: pd.Series
    soc_kwh: pd.Series
    costs: dict
    baseline_costs: dict
    peak_threshold_kw: float | None
    dt_h: float

    def savings(self) -> dict:
        b, c = self.baseline_costs, self.costs
        energy = (b["import_cost_eur"] - b["export_revenue_eur"]) - (
            c["import_cost_eur"] - c["export_revenue_eur"]
        )
        demand = b["demand_charge_eur"] - c["demand_charge_eur"]
        out = {
            "energy_savings_eur": energy,
            "demand_savings_eur": demand,
            "annual_savings_eur": b["total_cost_eur"] - c["total_cost_eur"],
        }
        if "imbalance_cost_eur" in b or "imbalance_cost_eur" in c:
            out["imbalance_savings_eur"] = b.get("imbalance_cost_eur", 0.0) - c.get(
                "imbalance_cost_eur", 0.0
            )
        if "reserve_revenue_eur" in b or "reserve_revenue_eur" in c:
            out["reserve_revenue_eur"] = c.get("reserve_revenue_eur", 0.0) - b.get(
                "reserve_revenue_eur", 0.0
            )
        return out

    def stats(self) -> dict:
        if self.battery is None:
            return {"efc_per_year": 0.0, "battery_throughput_kwh": 0.0}
        eta = self.battery.one_way_eff
        discharged = float(self.discharge_kw.sum() * self.dt_h / eta)  # battery side
        return {
            "efc_per_year": discharged / self.battery.usable_kwh,
            "battery_throughput_kwh": discharged,
        }

    def summary(self) -> dict:
        out = {
            "strategy": self.strategy,
            "capacity_kwh": self.battery.capacity_kwh if self.battery else 0.0,
            "power_kw": self.battery.power_kw if self.battery else 0.0,
            "baseline_cost_eur": self.baseline_costs["total_cost_eur"],
            "cost_with_battery_eur": self.costs["total_cost_eur"],
            "peak_import_baseline_kw": self.baseline_costs["peak_import_kw"],
            "peak_import_with_battery_kw": self.costs["peak_import_kw"],
            "peak_threshold_kw": self.peak_threshold_kw,
        }
        out.update(self.savings())
        out.update(self.stats())
        return out


def simulate(
    load_kw: pd.Series,
    pv_kw: pd.Series,
    spot_eur_mwh: pd.Series,
    battery: Battery | None,
    tariff: Tariff,
    strategy: str,
    peak_threshold_kw: float | None = None,
    min_margin_eur_mwh: float = 20.0,
) -> SimResult:
    """Simulate one strategy over the whole profile. Battery starts at soc_min."""
    if strategy not in _MODES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    dt = _check_inputs(load_kw, pv_kw, spot_eur_mwh)
    idx = load_kw.index
    net = (load_kw - pv_kw).to_numpy(dtype=float)
    baseline = cost_breakdown(pd.Series(net, index=idx), spot_eur_mwh, tariff, dt)

    zeros = pd.Series(0.0, index=idx)
    if battery is None:
        return SimResult(
            strategy, None, pd.Series(net, index=idx), zeros, zeros, zeros, baseline, baseline, None, dt
        )

    eta = battery.one_way_eff
    e_min = battery.soc_min * battery.capacity_kwh
    e_max = battery.soc_max * battery.capacity_kwh
    low = high = cap = None
    threshold = 0.0
    used_threshold = None
    if strategy == "peak_shaving":
        threshold = (
            float(peak_threshold_kw)
            if peak_threshold_kw is not None
            else auto_peak_threshold(net, dt, battery)
        )
        used_threshold = threshold
    elif strategy == "arbitrage":
        low, high = _arbitrage_flags(spot_eur_mwh, battery, tariff, min_margin_eur_mwh)
        # cap grid charging at the site's own monthly peak import (no new demand peaks)
        imp = pd.Series(np.clip(net, 0.0, None), index=idx)
        cap = imp.groupby([idx.year, idx.month]).transform("max").to_numpy().tolist()

    ch, dis, soc = _dispatch(
        net.tolist(), dt, battery.power_kw, eta, e_min, e_max, e_min,
        _MODES[strategy], threshold, low, high, cap,
    )
    ch_a, dis_a = np.asarray(ch), np.asarray(dis)
    grid = pd.Series(net + ch_a - dis_a, index=idx, name="grid_kw")
    costs = cost_breakdown(grid, spot_eur_mwh, tariff, dt)
    return SimResult(
        strategy,
        battery,
        grid,
        pd.Series(ch_a, index=idx, name="charge_kw"),
        pd.Series(dis_a, index=idx, name="discharge_kw"),
        pd.Series(soc, index=idx, name="soc_kwh"),
        costs,
        baseline,
        used_threshold,
        dt,
    )
