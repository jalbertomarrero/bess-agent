import math

import numpy as np
import pandas as pd
import pytest

from bess_agent import STRATEGIES, Battery, simulate

BAT = Battery(capacity_kwh=200, power_kw=100)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_energy_balance_and_limits(site, strategy):
    res = simulate(site.load, site.pv, site.spot, BAT, site.tariff, strategy)
    net = (site.load - site.pv).to_numpy()
    ch, dis = res.charge_kw.to_numpy(), res.discharge_kw.to_numpy()
    np.testing.assert_allclose(res.grid_kw.to_numpy(), net + ch - dis, atol=1e-9)
    assert (ch * dis).max() == 0.0, "charging and discharging in the same step"
    assert ch.max() <= BAT.power_kw + 1e-9 and dis.max() <= BAT.power_kw + 1e-9
    soc = res.soc_kwh.to_numpy()
    assert soc.min() >= BAT.soc_min * BAT.capacity_kwh - 1e-6
    assert soc.max() <= BAT.soc_max * BAT.capacity_kwh + 1e-6
    eta, dt = math.sqrt(BAT.roundtrip_eff), 0.25
    stored = (ch * eta * dt).sum() - (dis / eta * dt).sum()
    assert soc[-1] - BAT.soc_min * BAT.capacity_kwh == pytest.approx(stored, abs=1e-6)


def test_zero_power_battery_equals_baseline(site):
    res = simulate(site.load, site.pv, site.spot, Battery(100, 0), site.tariff, "peak_shaving")
    assert res.costs["total_cost_eur"] == pytest.approx(res.baseline_costs["total_cost_eur"])
    assert res.savings()["annual_savings_eur"] == pytest.approx(0.0, abs=1e-6)


def test_no_battery_returns_baseline(site):
    res = simulate(site.load, site.pv, site.spot, None, site.tariff, "self_consumption")
    assert res.savings()["annual_savings_eur"] == 0.0


def test_self_consumption_reduces_export_and_import(site):
    res = simulate(site.load, site.pv, site.spot, BAT, site.tariff, "self_consumption")
    assert res.costs["export_kwh"] < res.baseline_costs["export_kwh"]
    assert res.costs["import_kwh"] < res.baseline_costs["import_kwh"]
    assert res.savings()["annual_savings_eur"] > 0
    assert res.savings()["demand_savings_eur"] == pytest.approx(0.0, abs=1e-6)  # evening peaks untouched


def test_peak_shaving_cuts_peak_within_power_limit(site):
    res = simulate(site.load, site.pv, site.spot, BAT, site.tariff, "peak_shaving")
    base_peak = res.baseline_costs["peak_import_kw"]
    new_peak = res.costs["peak_import_kw"]
    assert base_peak - BAT.power_kw - 1e-6 <= new_peak < base_peak - 1.0
    assert new_peak <= res.peak_threshold_kw + 0.5
    assert res.savings()["demand_savings_eur"] > 0


def test_peak_shaving_respects_explicit_threshold(site):
    base = simulate(site.load, site.pv, site.spot, None, site.tariff, "peak_shaving")
    thr = base.baseline_costs["peak_import_kw"] - 20.0
    res = simulate(site.load, site.pv, site.spot, BAT, site.tariff, "peak_shaving", peak_threshold_kw=thr)
    assert res.peak_threshold_kw == thr
    assert res.costs["peak_import_kw"] <= thr + 1e-6  # 20 kW shave is easy for 200 kWh / 100 kW


def test_arbitrage_earns_money_without_raising_demand_charge(site):
    res = simulate(site.load, site.pv, site.spot, BAT, site.tariff, "arbitrage")
    sv = res.savings()
    assert sv["energy_savings_eur"] > 0
    assert sv["demand_savings_eur"] >= -1e-6
    assert res.costs["peak_import_kw"] <= res.baseline_costs["peak_import_kw"] + 1e-6


def test_arbitrage_idles_when_spread_is_too_small(site):
    flat = pd.Series(80.0, index=site.index)
    res = simulate(site.load, pd.Series(0.0, index=site.index), flat, BAT, site.tariff, "arbitrage")
    assert res.discharge_kw.sum() == 0.0
    assert res.savings()["annual_savings_eur"] == pytest.approx(0.0, abs=1e-6)


def test_input_validation(site):
    with pytest.raises(ValueError, match="strategy"):
        simulate(site.load, site.pv, site.spot, BAT, site.tariff, "magic")
    with pytest.raises(ValueError, match="same index"):
        simulate(site.load, site.pv.iloc[:-1], site.spot, BAT, site.tariff, "arbitrage")
    bad = site.load.copy()
    bad.iloc[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        simulate(bad, site.pv, site.spot, BAT, site.tariff, "arbitrage")
    with pytest.raises(ValueError):
        Battery(0, 10)
    with pytest.raises(ValueError):
        Battery(100, 50, roundtrip_eff=1.5)
