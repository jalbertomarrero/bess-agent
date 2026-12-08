"""Tests for Milestone 2 Phase 1: da_only LP dispatch optimizer."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from bess_agent import (
    Battery,
    CostModel,
    PolicyRegime,
    REGIMES,
    STRATEGIES,
    SWISS_TARIFF_PRESETS,
    SimResult,
    Tariff,
    evaluate_case,
    evaluate_result,
    optimize_dispatch,
    simulate,
    sweep_sizes,
    swiss_tariff_preset,
    synthetic_imbalance_prices,
    synthetic_reserve_prices,
)


def _assert_physics(
    res: SimResult,
    load: pd.Series,
    pv: pd.Series,
    power_max_override: float | None = None,
    e_min_override: float | None = None,
    e_max_override: float | None = None,
) -> None:
    bat = res.battery
    assert bat is not None
    net = load - pv
    p_max = bat.power_kw if power_max_override is None else power_max_override
    e_min = bat.soc_min * bat.capacity_kwh if e_min_override is None else e_min_override
    e_max = bat.soc_max * bat.capacity_kwh if e_max_override is None else e_max_override
    # Energy balance
    np.testing.assert_allclose(
        res.grid_kw.to_numpy(),
        (net + res.charge_kw - res.discharge_kw).to_numpy(),
        atol=1e-6,
    )
    # Power bounds
    assert (res.charge_kw >= -1e-9).all()
    assert (res.discharge_kw >= -1e-9).all()
    assert (res.charge_kw <= p_max + 1e-6).all()
    assert (res.discharge_kw <= p_max + 1e-6).all()
    # Mutual exclusivity (< 1e-6 kW)
    simultaneous = np.minimum(res.charge_kw.to_numpy(), res.discharge_kw.to_numpy())
    assert simultaneous.max() < 1e-6
    # SoC bounds and step-by-step conservation
    soc = res.soc_kwh.to_numpy()
    assert soc.min() >= e_min - 1e-6
    assert soc.max() <= e_max + 1e-6
    eta = bat.one_way_eff
    e_prev = np.concatenate(([e_min], soc[:-1]))
    delta_e = res.charge_kw.to_numpy() * eta * res.dt_h - res.discharge_kw.to_numpy() / eta * res.dt_h
    np.testing.assert_allclose(soc - e_prev, delta_e, atol=1e-5)


class TestOptimizeDaOnly:
    def test_physics_and_dominance_over_rule_based(self, site):
        bat = Battery(capacity_kwh=400.0, power_kw=200.0)
        t0 = time.perf_counter()
        lp_res = optimize_dispatch(
            site.load,
            site.pv,
            site.spot,
            bat,
            site.tariff,
            regime="da_only",
            degradation_cost_eur_per_kwh=0.0,
        )
        elapsed = time.perf_counter() - t0

        assert isinstance(lp_res, SimResult)
        assert lp_res.strategy == "lp:da_only"
        assert elapsed < 5.0
        _assert_physics(lp_res, site.load, site.pv)

        # Optimality dominance: LP with 0 degradation must beat or match every rule-based strategy
        for strat in STRATEGIES:
            rb_res = simulate(site.load, site.pv, site.spot, bat, site.tariff, strat)
            assert lp_res.costs["total_cost_eur"] <= rb_res.costs["total_cost_eur"] + 1e-3, (
                f"LP cost {lp_res.costs['total_cost_eur']:.2f} exceeded "
                f"{strat} cost {rb_res.costs['total_cost_eur']:.2f}"
            )

    def test_flat_prices_and_load_zero_cycling(self):
        idx = pd.date_range("2025-01-01", periods=96 * 7, freq="15min")
        load = pd.Series(100.0, index=idx)
        pv = pd.Series(0.0, index=idx)
        spot = pd.Series(80.0, index=idx)
        bat = Battery(capacity_kwh=200.0, power_kw=100.0)
        res = optimize_dispatch(load, pv, spot, bat, Tariff(), regime="da_only")
        _assert_physics(res, load, pv)
        assert res.stats()["efc_per_year"] < 1e-6
        assert abs(res.savings()["annual_savings_eur"]) < 1e-5

    def test_negative_spot_prices_deep_and_moderate(self):
        idx = pd.date_range("2025-06-01", periods=96 * 3, freq="15min")
        load = pd.Series(60.0, index=idx)
        pv = pd.Series(20.0, index=idx)
        # Mix of deeply negative (-200 EUR/MWh => import_price < 0) and high (+150 EUR/MWh)
        prices = np.where((idx.hour >= 11) & (idx.hour < 15), -200.0, 150.0)
        spot = pd.Series(prices, index=idx)
        bat = Battery(capacity_kwh=200.0, power_kw=100.0)
        tariff = Tariff(grid_adder_eur_per_kwh=0.10, demand_charge_eur_per_kw_month=0.0)

        res = optimize_dispatch(
            load, pv, spot, bat, tariff, regime="da_only", degradation_cost_eur_per_kwh=0.0
        )
        _assert_physics(res, load, pv)
        # Battery should charge during deep negative price window and discharge during expensive hours
        assert res.charge_kw[spot < 0].sum() > 0
        assert res.discharge_kw[spot > 0].sum() > 0
        assert res.costs["total_cost_eur"] < res.baseline_costs["total_cost_eur"]

    def test_battery_none_matches_baseline(self):
        idx = pd.date_range("2025-01-01", periods=96 * 2, freq="15min")
        load = pd.Series(80.0, index=idx)
        pv = pd.Series(10.0, index=idx)
        spot = pd.Series(90.0, index=idx)
        res = optimize_dispatch(load, pv, spot, None, Tariff(), regime="da_only")
        assert res.battery is None
        assert res.strategy == "lp:da_only"
        assert res.costs == res.baseline_costs
        assert res.savings()["annual_savings_eur"] == 0.0

    def test_grid_import_and_export_limits(self):
        idx = pd.date_range("2025-05-01", periods=96 * 2, freq="15min")
        # Short spike to 120 kW import and 120 kW PV export
        load = pd.Series(40.0, index=idx)
        pv = pd.Series(0.0, index=idx)
        load.iloc[10:14] = 120.0
        pv.iloc[40:44] = 160.0  # net = -120 kW
        spot = pd.Series(80.0, index=idx)
        bat = Battery(capacity_kwh=300.0, power_kw=100.0)
        tariff = Tariff(max_import_kw=90.0, max_export_kw=90.0)

        res = optimize_dispatch(load, pv, spot, bat, tariff, regime="da_only")
        _assert_physics(res, load, pv)
        assert res.grid_kw.max() <= 90.0 + 1e-6
        assert (-res.grid_kw).max() <= 90.0 + 1e-6

    def test_financials_compatibility(self, site):
        bat = Battery(capacity_kwh=400.0, power_kw=200.0)
        cm = CostModel()

        res = optimize_dispatch(site.load, site.pv, site.spot, bat, site.tariff, regime="da_only")
        from_res = evaluate_result(res, cm)
        from_case = evaluate_case(
            site.load, site.pv, site.spot, bat, site.tariff, strategy="lp:da_only", cost_model=cm
        )
        assert from_res["strategy"] == "lp:da_only"
        assert from_case["npv_eur"] == pytest.approx(from_res["npv_eur"])
        assert from_case["annual_savings_eur"] == pytest.approx(from_res["annual_savings_eur"])

        df = sweep_sizes(
            site.load,
            site.pv,
            site.spot,
            site.tariff,
            strategy="lp:da_only",
            capacities_kwh=[200.0, 400.0],
            cost_model=cm,
        )
        assert list(df["capacity_kwh"]) == [200.0, 400.0]
        assert (df["annual_savings_eur"] > 0).all()

    def test_validation_errors(self):
        assert REGIMES == ("da_only", "single_imbalance_2026", "flexibility_stack")
        with pytest.raises(ValueError, match="unknown regime"):
            PolicyRegime("invalid_regime")
        with pytest.raises(ValueError, match="max_import_kw"):
            Tariff(max_import_kw=-1.0)
        with pytest.raises(ValueError, match="max_export_kw"):
            Tariff(max_export_kw=-1.0)

        idx = pd.date_range("2025-01-01", periods=96, freq="15min")
        s = pd.Series(50.0, index=idx)
        bat = Battery(100.0, 50.0)
        with pytest.raises(ValueError, match="degradation_cost"):
            optimize_dispatch(s, s, s, bat, Tariff(), degradation_cost_eur_per_kwh=-0.01)

        s_nan = s.copy()
        s_nan.iloc[5] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            optimize_dispatch(s_nan, s, s, bat, Tariff())


class TestFlexibilityStack:
    def test_headroom_bounds_and_reserve_revenue(self):
        idx = pd.date_range("2025-03-01", periods=96 * 7, freq="15min")
        load = pd.Series(80.0 + 40.0 * np.sin(np.linspace(0, 14 * np.pi, len(idx))), index=idx)
        pv = pd.Series(np.maximum(0.0, 50.0 * np.sin(np.linspace(0, 7 * np.pi, len(idx)))), index=idx)
        spot = pd.Series(80.0 + 60.0 * np.cos(np.linspace(0, 14 * np.pi, len(idx))), index=idx)
        bat = Battery(capacity_kwh=400.0, power_kw=200.0)
        regime = PolicyRegime(
            name="flexibility_stack",
            reserve_kw=60.0,
            reserve_duration_h=0.5,
            reserve_price_eur_per_kw_year=120.0,
        )
        res = optimize_dispatch(load, pv, spot, bat, Tariff(), regime=regime)

        e_res = 60.0 * 0.5  # 30 kWh symmetric
        e_min_eff = bat.soc_min * bat.capacity_kwh + e_res
        e_max_eff = bat.soc_max * bat.capacity_kwh - e_res
        _assert_physics(
            res,
            load,
            pv,
            power_max_override=bat.power_kw - 60.0,
            e_min_override=e_min_eff,
            e_max_override=e_max_eff,
        )
        assert res.strategy == "lp:flexibility_stack"
        expected_rev = 60.0 * 120.0 * (1.0 - 0.20) * (len(idx) * 0.25 / 8760.0)
        assert res.costs["reserve_revenue_eur"] == pytest.approx(expected_rev)
        sav = res.savings()
        assert sav["reserve_revenue_eur"] == pytest.approx(expected_rev)
        assert sav["annual_savings_eur"] == pytest.approx(
            sav["energy_savings_eur"] + sav["demand_savings_eur"] + expected_rev
        )

    def test_reserve_price_series_and_vpp_fee_sensitivity(self):
        idx = pd.date_range("2025-03-01", periods=96 * 7, freq="15min")
        load = pd.Series(90.0, index=idx)
        pv = pd.Series(10.0, index=idx)
        spot = pd.Series(80.0, index=idx)
        bat = Battery(capacity_kwh=400.0, power_kw=200.0)
        res_prices = synthetic_reserve_prices(idx, product="fcr", seed=4)

        reg_direct = PolicyRegime(
            name="flexibility_stack",
            reserve_kw=50.0,
            reserve_duration_h=0.5,
            vpp_fee_share=0.0,
        )
        reg_vpp = PolicyRegime(
            name="flexibility_stack",
            reserve_kw=50.0,
            reserve_duration_h=0.5,
            vpp_fee_share=0.25,
        )
        r_direct = optimize_dispatch(
            load, pv, spot, bat, Tariff(), regime=reg_direct, reserve_price_eur_per_mw_h=res_prices
        )
        r_vpp = optimize_dispatch(
            load, pv, spot, bat, Tariff(), regime=reg_vpp, reserve_price_eur_per_mw_h=res_prices
        )
        expected_gross = (50.0 / 1000.0) * float((res_prices * 0.25).sum())
        assert r_direct.costs["reserve_revenue_eur"] == pytest.approx(expected_gross)
        assert r_vpp.costs["reserve_revenue_eur"] == pytest.approx(expected_gross * 0.75)

        with pytest.raises(ValueError, match="vpp_fee_share"):
            PolicyRegime("flexibility_stack", vpp_fee_share=1.0)
        with pytest.raises(ValueError, match="vpp_fee_share"):
            PolicyRegime("flexibility_stack", vpp_fee_share=-0.1)

        neg_res = res_prices.copy()
        neg_res.iloc[0] = -1.0
        with pytest.raises(ValueError, match="reserve_price_eur_per_mw_h"):
            optimize_dispatch(
                load, pv, spot, bat, Tariff(), regime=reg_vpp, reserve_price_eur_per_mw_h=neg_res
            )

    def test_infeasible_reserve_raises(self):
        idx = pd.date_range("2025-01-01", periods=96, freq="15min")
        s = pd.Series(50.0, index=idx)
        bat = Battery(capacity_kwh=100.0, power_kw=50.0)  # usable = 90 kWh

        # Reserve exceeds power
        with pytest.raises(ValueError, match="exceeds battery.power_kw"):
            optimize_dispatch(
                s, s, s, bat, Tariff(), regime=PolicyRegime("flexibility_stack", reserve_kw=60.0)
            )

        # Symmetric energy headroom collapses usable SoC corridor (2 * 50 * 1.0 = 100 >= 90)
        with pytest.raises(ValueError, match="SoC corridor"):
            optimize_dispatch(
                s,
                s,
                s,
                bat,
                Tariff(),
                regime=PolicyRegime("flexibility_stack", reserve_kw=50.0, reserve_duration_h=1.0),
            )

        # battery=None with reserve_kw > 0
        with pytest.raises(ValueError, match="requires a Battery"):
            optimize_dispatch(
                s, s, s, None, Tariff(), regime=PolicyRegime("flexibility_stack", reserve_kw=10.0)
            )


class TestSingleImbalance2026:
    def test_passive_balancing_zero_forecast_error(self):
        idx = pd.date_range("2025-04-01", periods=96 * 3, freq="15min")
        load = pd.Series(80.0, index=idx)
        pv = pd.Series(10.0, index=idx)
        spot = pd.Series(90.0, index=idx)
        # Imbalance price alternates between -150 EUR/MWh (system long) and +300 EUR/MWh (system short)
        imb_vals = np.where((idx.hour >= 10) & (idx.hour < 14), -150.0, 90.0)
        imb_vals = np.where((idx.hour >= 18) & (idx.hour < 21), 300.0, imb_vals)
        imb = pd.Series(imb_vals, index=idx)
        bat = Battery(capacity_kwh=200.0, power_kw=100.0)
        tariff = Tariff(grid_adder_eur_per_kwh=0.10, demand_charge_eur_per_kw_month=0.0)

        res = optimize_dispatch(
            load,
            pv,
            spot,
            bat,
            tariff,
            regime="single_imbalance_2026",
            degradation_cost_eur_per_kwh=0.0,
            imbalance_eur_mwh=imb,
            forecast_error_kw=None,
        )
        _assert_physics(res, load, pv)
        assert res.strategy == "lp:single_imbalance_2026"
        assert res.baseline_costs["imbalance_cost_eur"] == pytest.approx(0.0)
        assert res.costs["imbalance_cost_eur"] < 0.0  # passive balancing profit
        sav = res.savings()
        assert sav["imbalance_savings_eur"] > 0.0
        assert sav["annual_savings_eur"] == pytest.approx(
            sav["energy_savings_eur"] + sav["demand_savings_eur"] + sav["imbalance_savings_eur"]
        )
        assert sav["annual_savings_eur"] == pytest.approx(
            res.baseline_costs["total_cost_eur"] - res.costs["total_cost_eur"]
        )

    def test_with_forecast_error_hedging(self):
        idx = pd.date_range("2025-05-01", periods=96 * 3, freq="15min")
        load = pd.Series(100.0, index=idx)
        pv = pd.Series(20.0, index=idx)
        spot = pd.Series(80.0, index=idx)
        imb = pd.Series(
            np.where((idx.hour >= 17) & (idx.hour < 20), 280.0, 40.0),
            index=idx,
        )
        # Positive forecast error (site under-scheduled) during expensive short hours
        err = pd.Series(np.where((idx.hour >= 17) & (idx.hour < 20), 30.0, -10.0), index=idx)
        bat = Battery(capacity_kwh=200.0, power_kw=100.0)

        res = optimize_dispatch(
            load,
            pv,
            spot,
            bat,
            Tariff(),
            regime="single_imbalance_2026",
            imbalance_eur_mwh=imb,
            forecast_error_kw=err,
        )
        _assert_physics(res, load, pv)
        expected_base_imb = float((err * 0.25 * (imb / 1000.0)).sum())
        assert res.baseline_costs["imbalance_cost_eur"] == pytest.approx(expected_base_imb)
        assert res.costs["total_cost_eur"] < res.baseline_costs["total_cost_eur"]

    def test_matches_da_only_when_imbalance_equals_positive_spot(self):
        idx = pd.date_range("2025-02-01", periods=96 * 5, freq="15min")
        load = pd.Series(90.0 + 30.0 * np.sin(np.linspace(0, 10 * np.pi, len(idx))), index=idx)
        pv = pd.Series(np.maximum(0.0, 40.0 * np.sin(np.linspace(0, 5 * np.pi, len(idx)))), index=idx)
        spot = pd.Series(100.0 + 50.0 * np.cos(np.linspace(0, 10 * np.pi, len(idx))), index=idx)
        bat = Battery(capacity_kwh=200.0, power_kw=100.0)
        tariff = Tariff(export_factor=1.0)

        da = optimize_dispatch(load, pv, spot, bat, tariff, regime="da_only")
        si = optimize_dispatch(
            load,
            pv,
            spot,
            bat,
            tariff,
            regime="single_imbalance_2026",
            imbalance_eur_mwh=spot,
            forecast_error_kw=None,
        )
        assert si.costs["total_cost_eur"] == pytest.approx(da.costs["total_cost_eur"], rel=1e-5)

    def test_imbalance_validation_errors(self):
        idx = pd.date_range("2025-01-01", periods=96, freq="15min")
        s = pd.Series(50.0, index=idx)
        bat = Battery(100.0, 50.0)

        with pytest.raises(ValueError, match="requires imbalance_eur_mwh"):
            optimize_dispatch(s, s, s, bat, Tariff(), regime="single_imbalance_2026")

        wrong_idx = pd.Series(50.0, index=idx + pd.Timedelta(minutes=15))
        with pytest.raises(ValueError, match="aligned"):
            optimize_dispatch(
                s, s, s, bat, Tariff(), regime="single_imbalance_2026", imbalance_eur_mwh=wrong_idx
            )

        imb_nan = s.copy()
        imb_nan.iloc[0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            optimize_dispatch(
                s, s, s, bat, Tariff(), regime="single_imbalance_2026", imbalance_eur_mwh=imb_nan
            )

        with pytest.raises(ValueError, match="aligned"):
            optimize_dispatch(
                s,
                s,
                s,
                bat,
                Tariff(),
                regime="single_imbalance_2026",
                imbalance_eur_mwh=s,
                forecast_error_kw=wrong_idx,
            )

    def test_synthetic_imbalance_prices_end_to_end(self):
        idx = pd.date_range("2025-07-01", periods=96 * 5, freq="15min")
        load = pd.Series(90.0, index=idx)
        pv = pd.Series(20.0, index=idx)
        spot = pd.Series(80.0, index=idx)
        imb = synthetic_imbalance_prices(spot, seed=7)
        bat = Battery(200.0, 100.0)

        res = optimize_dispatch(
            load,
            pv,
            spot,
            bat,
            Tariff(),
            regime="single_imbalance_2026",
            imbalance_eur_mwh=imb,
        )
        _assert_physics(res, load, pv)
        assert res.savings()["annual_savings_eur"] > 0.0


class TestSwissTariffPresets:
    def test_preset_conversion_and_usage(self):
        for name, spec in SWISS_TARIFF_PRESETS.items():
            t = swiss_tariff_preset(name, chf_per_eur=0.93)
            assert isinstance(t, Tariff)
            assert t.grid_adder_eur_per_kwh == pytest.approx(
                float(spec["grid_adder_chf_per_kwh"]) / 0.93
            )
            assert t.demand_charge_eur_per_kw_month == pytest.approx(
                float(spec["demand_charge_chf_per_kw_month"]) / 0.93
            )
            assert t.export_factor == pytest.approx(float(spec["export_factor"]))

        idx = pd.date_range("2025-06-01", periods=96 * 2, freq="15min")
        load = pd.Series(100.0, index=idx)
        pv = pd.Series(20.0, index=idx)
        spot = pd.Series(80.0, index=idx)
        bat = Battery(200.0, 100.0)
        ch_tariff = swiss_tariff_preset("ch_ci_mv", chf_per_eur=0.95)
        res = optimize_dispatch(load, pv, spot, bat, ch_tariff, regime="da_only")
        _assert_physics(res, load, pv)

    def test_preset_validation_errors(self):
        with pytest.raises(ValueError, match="unknown Swiss tariff preset"):
            swiss_tariff_preset("unknown_dso")
        with pytest.raises(ValueError, match="chf_per_eur"):
            swiss_tariff_preset("ch_ci_lv", chf_per_eur=0.0)
        with pytest.raises(ValueError, match="chf_per_eur"):
            swiss_tariff_preset("ch_ci_lv", chf_per_eur=-0.9)
