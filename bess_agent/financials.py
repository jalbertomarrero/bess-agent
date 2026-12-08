"""Cost model, ageing, cash flows and case evaluation / sensitivity sweeps.

The savings come from the dispatch simulation; everything here is plain
arithmetic on top of them. Capacity fade is applied to savings as a simple
proportional haircut, which is a first-order approximation (exact only when the
battery is energy-limited every day).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulate import Battery, SimResult, Tariff, simulate


@dataclass(frozen=True)
class CostModel:
    capex_per_kwh: float = 300.0  # EUR per kWh installed (cells, racks, BMS)
    capex_per_kw: float = 100.0  # EUR per kW (PCS, transformer, grid connection, EPC)
    opex_pct_of_capex: float = 0.015  # fixed O&M per year
    calendar_life_years: float = 15.0
    cycle_life_efc: float = 6000.0  # equivalent full cycles to end of life
    eol_capacity_fraction: float = 0.80
    discount_rate: float = 0.06

    def capex(self, battery: Battery) -> float:
        return battery.capacity_kwh * self.capex_per_kwh + battery.power_kw * self.capex_per_kw


def estimate_lifetime_years(efc_per_year: float, cm: CostModel) -> float:
    if efc_per_year <= 0:
        return cm.calendar_life_years
    return min(cm.calendar_life_years, cm.cycle_life_efc / efc_per_year)


def capacity_fade_per_year(life_years: float, cm: CostModel) -> float:
    return (1.0 - cm.eol_capacity_fraction) / life_years


def cashflows(
    annual_savings_y1: float, capex: float, opex_per_year: float, years: int, fade_per_year: float
) -> np.ndarray:
    cf = np.zeros(years + 1)
    cf[0] = -capex
    for t in range(1, years + 1):
        cf[t] = annual_savings_y1 * max(1.0 - fade_per_year * (t - 1), 0.0) - opex_per_year
    return cf


def npv(rate: float, cf: np.ndarray) -> float:
    t = np.arange(len(cf))
    return float(np.sum(cf / (1.0 + rate) ** t))


def irr(cf: np.ndarray, lo: float = -0.9, hi: float = 5.0) -> float | None:
    f_lo, f_hi = npv(lo, cf), npv(hi, cf)
    if f_lo * f_hi > 0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid, cf)
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def payback_years(cf: np.ndarray) -> float | None:
    """Simple (undiscounted) payback with linear interpolation inside the year."""
    cum = np.cumsum(cf)
    for t in range(1, len(cf)):
        if cum[t] >= 0:
            return float(t - 1 + (-cum[t - 1]) / cf[t])
    return None


def evaluate_result(
    res: SimResult,
    cost_model: CostModel = CostModel(),
) -> dict:
    """Compute lifetime economics from any full-year ``SimResult`` (rule-based or LP)."""
    if res.battery is None:
        raise ValueError("evaluate_result requires a SimResult with a Battery")
    span_days = (res.grid_kw.index[-1] - res.grid_kw.index[0]).days + 1
    if span_days < 360:
        raise ValueError(
            f"profile covers {span_days} days; annual economics need about a full year (>= 360 days)"
        )
    summ = res.summary()
    life = estimate_lifetime_years(summ["efc_per_year"], cost_model)
    years = max(int(math.floor(life)), 1)
    fade = capacity_fade_per_year(life, cost_model)
    capex = cost_model.capex(res.battery)
    opex = capex * cost_model.opex_pct_of_capex
    cf = cashflows(summ["annual_savings_eur"], capex, opex, years, fade)
    r = irr(cf)
    summ.update(
        {
            "capex_eur": capex,
            "opex_eur_per_year": opex,
            "life_years": life,
            "npv_eur": npv(cost_model.discount_rate, cf),
            "irr": r,
            "payback_years": payback_years(cf),
        }
    )
    return summ


def evaluate_case(
    load_kw: pd.Series,
    pv_kw: pd.Series,
    spot_eur_mwh: pd.Series,
    battery: Battery,
    tariff: Tariff,
    strategy: str,
    cost_model: CostModel = CostModel(),
    peak_threshold_kw: float | None = None,
    regime=None,
    imbalance_eur_mwh: pd.Series | None = None,
    forecast_error_kw: pd.Series | None = None,
    reserve_price_eur_per_mw_h: pd.Series | None = None,
) -> dict:
    """Simulate or LP-optimize one year, then compute lifetime economics.

    Needs ~a full year of data (>= 360 days). Pass a Milestone 1 strategy name
    (``"self_consumption"``, ``"peak_shaving"``, ``"arbitrage"``) or an LP
    strategy (``"lp"`` / ``"lp:da_only"`` / ``"lp:single_imbalance_2026"`` /
    ``"lp:flexibility_stack"``).
    """
    span_days = (load_kw.index[-1] - load_kw.index[0]).days + 1
    if span_days < 360:
        raise ValueError(
            f"profile covers {span_days} days; annual economics need about a full year (>= 360 days)"
        )
    if strategy == "lp" or strategy.startswith("lp:"):
        from .optimize import optimize_dispatch

        effective_regime = (
            regime
            if regime is not None
            else ("da_only" if strategy == "lp" else strategy.split(":", 1)[1])
        )
        res = optimize_dispatch(
            load_kw,
            pv_kw,
            spot_eur_mwh,
            battery,
            tariff,
            regime=effective_regime,
            imbalance_eur_mwh=imbalance_eur_mwh,
            forecast_error_kw=forecast_error_kw,
            reserve_price_eur_per_mw_h=reserve_price_eur_per_mw_h,
        )
    else:
        res = simulate(
            load_kw, pv_kw, spot_eur_mwh, battery, tariff, strategy, peak_threshold_kw=peak_threshold_kw
        )
    return evaluate_result(res, cost_model)


def sweep_sizes(
    load_kw: pd.Series,
    pv_kw: pd.Series,
    spot_eur_mwh: pd.Series,
    tariff: Tariff,
    strategy: str,
    capacities_kwh: list[float],
    duration_h: float = 2.0,
    cost_model: CostModel = CostModel(),
    roundtrip_eff: float = 0.90,
) -> pd.DataFrame:
    """Evaluate several battery sizes (power = capacity / duration_h)."""
    rows = []
    for cap in capacities_kwh:
        bat = Battery(cap, cap / duration_h, roundtrip_eff=roundtrip_eff)
        rows.append(evaluate_case(load_kw, pv_kw, spot_eur_mwh, bat, tariff, strategy, cost_model))
    cols = [
        "capacity_kwh", "power_kw", "capex_eur", "annual_savings_eur", "energy_savings_eur",
        "demand_savings_eur", "npv_eur", "irr", "payback_years", "efc_per_year", "life_years",
    ]
    return pd.DataFrame(rows)[cols]
