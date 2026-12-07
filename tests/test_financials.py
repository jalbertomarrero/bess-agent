import numpy as np
import pytest

from bess_agent import Battery, CostModel, evaluate_case, sweep_sizes
from bess_agent.financials import cashflows, estimate_lifetime_years, irr, npv, payback_years


def test_irr_known_case():
    assert irr(np.array([-100.0, 110.0])) == pytest.approx(0.10, abs=1e-6)


def test_npv_is_zero_at_irr():
    cf = np.array([-1000.0, 300.0, 300.0, 300.0, 300.0])
    r = irr(cf)
    assert npv(r, cf) == pytest.approx(0.0, abs=1e-6)


def test_irr_none_when_no_sign_change():
    assert irr(np.array([-100.0, -1.0, -1.0])) is None  # never recovers anything


def test_irr_deeply_negative_when_only_partly_recovered():
    # 2 back on 100 invested: a valid, very negative IRR (about -89%)
    assert irr(np.array([-100.0, 1.0, 1.0])) == pytest.approx(-0.895, abs=1e-3)


def test_payback_interpolates_and_handles_never():
    assert payback_years(np.array([-100.0, 50.0, 50.0, 50.0])) == pytest.approx(2.0)
    assert payback_years(np.array([-100.0, 25.0, 25.0, 25.0])) is None
    assert payback_years(np.array([-100.0, 80.0, 80.0])) == pytest.approx(1.25)


def test_cashflows_apply_fade_and_opex():
    cf = cashflows(1000.0, 5000.0, 100.0, years=3, fade_per_year=0.1)
    np.testing.assert_allclose(cf, [-5000.0, 900.0, 800.0, 700.0])


def test_lifetime_cycle_vs_calendar_limit():
    cm = CostModel()
    assert estimate_lifetime_years(0.0, cm) == cm.calendar_life_years
    assert estimate_lifetime_years(100.0, cm) == cm.calendar_life_years
    assert estimate_lifetime_years(1000.0, cm) == pytest.approx(6.0)


def test_capex_arithmetic():
    cm = CostModel(capex_per_kwh=300.0, capex_per_kw=100.0)
    assert cm.capex(Battery(200, 100)) == 70_000.0


def test_evaluate_case_is_internally_consistent(site):
    out = evaluate_case(site.load, site.pv, site.spot, Battery(200, 100), site.tariff, "peak_shaving")
    assert out["annual_savings_eur"] == pytest.approx(out["energy_savings_eur"] + out["demand_savings_eur"])
    assert out["baseline_cost_eur"] - out["cost_with_battery_eur"] == pytest.approx(out["annual_savings_eur"])
    assert out["capex_eur"] == 70_000.0
    assert 1 <= out["life_years"] <= 15
    assert out["payback_years"] is None or out["payback_years"] > 0


def test_evaluate_case_rejects_short_profiles(site):
    n = 96 * 90
    with pytest.raises(ValueError, match="full year"):
        evaluate_case(site.load.iloc[:n], site.pv.iloc[:n], site.spot.iloc[:n], Battery(200, 100), site.tariff, "arbitrage")


def test_sweep_shape_and_monotone_capex(site):
    df = sweep_sizes(site.load, site.pv, site.spot, site.tariff, "self_consumption", [50, 100, 200])
    assert list(df["capacity_kwh"]) == [50, 100, 200]
    assert df["capex_eur"].is_monotonic_increasing
    assert df["power_kw"].tolist() == [25.0, 50.0, 100.0]
