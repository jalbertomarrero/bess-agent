import numpy as np
import pandas as pd
import pytest

from bess_agent import (
    load_profile_csv,
    make_index,
    plot_profiles,
    synthetic_imbalance_prices,
    synthetic_load,
    synthetic_prices,
    synthetic_pv,
    synthetic_reserve_prices,
    validate_profile,
)


def test_index_is_one_year_of_15min():
    idx = make_index(2025)
    assert len(idx) == 365 * 96
    assert idx[1] - idx[0] == pd.Timedelta(minutes=15)


def test_load_shape_and_reproducibility(site):
    load = site.load
    assert (load > 0).all()
    wd = load[load.index.day_of_week < 5]
    day = wd[(wd.index.hour >= 10) & (wd.index.hour < 14)].mean()
    night = wd[wd.index.hour < 4].mean()
    assert day > 2 * night
    again = synthetic_load(site.index, seed=0)
    pd.testing.assert_series_equal(load, again)
    assert not synthetic_load(site.index, seed=5).equals(load)


def test_pv_physics(site):
    pv = site.pv
    assert (pv >= 0).all() and pv.max() <= 150.0 + 1e-9
    assert pv[(pv.index.hour < 4) | (pv.index.hour >= 22)].max() == 0.0
    specific = pv.sum() * 0.25 / 150.0
    assert specific == pytest.approx(1050.0, rel=0.03)
    summer = pv[pv.index.month.isin([6, 7])].sum()
    winter = pv[pv.index.month.isin([12, 1])].sum()
    assert summer > 3 * winter


def test_prices_are_hourly_blocks_and_plausible(site):
    spot = site.spot
    assert (spot.to_numpy()[0::4] == spot.to_numpy()[3::4]).all()
    assert 50 < spot.mean() < 130
    daily = spot.groupby(site.index.normalize())
    assert 70 < (daily.max() - daily.min()).mean() < 160


def test_plot_profiles_shows_load_pv_and_spot(site):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    fig, (power_axis, price_axis) = plot_profiles(site.load, site.pv, site.spot)

    assert power_axis.get_ylabel() == "Power (kW)"
    assert price_axis.get_ylabel() == "Spot price (EUR/MWh)"
    assert [line.get_label() for line in power_axis.lines + price_axis.lines] == [
        "Load", "PV", "Spot",
    ]
    matplotlib.pyplot.close(fig)


def test_plot_profiles_with_imbalance_and_reserve(site):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")

    imb = synthetic_imbalance_prices(site.spot, seed=3)
    res = synthetic_reserve_prices(site.index, product="fcr", seed=4)

    # Imbalance only -> 2 axes, Imbalance added to price_axis (EUR/MWh)
    fig1, axes1 = plot_profiles(site.load, site.pv, site.spot, imbalance=imb)
    assert len(axes1) == 2
    power_axis, price_axis = axes1
    assert price_axis.get_ylabel() == "Price (EUR/MWh)"
    assert [line.get_label() for line in power_axis.lines + price_axis.lines] == [
        "Load", "PV", "Spot", "Imbalance",
    ]
    matplotlib.pyplot.close(fig1)

    # Imbalance + reserve -> 3 axes, Reserve on lower EUR/MW/h subplot
    fig2, axes2 = plot_profiles(
        site.load, site.pv, site.spot, imbalance=imb, reserve=res
    )
    assert len(axes2) == 3
    power_axis2, price_axis2, reserve_axis2 = axes2
    assert price_axis2.get_ylabel() == "Price (EUR/MWh)"
    assert reserve_axis2.get_ylabel() == "Reserve price (EUR/MW/h)"
    assert [line.get_label() for line in reserve_axis2.lines] == ["Reserve"]
    matplotlib.pyplot.close(fig2)


def test_plot_profiles_rejects_misaligned_indexes(site):
    with pytest.raises(ValueError, match="identical indexes"):
        plot_profiles(site.load, site.pv, site.spot.iloc[:-1])
    imb = synthetic_imbalance_prices(site.spot, seed=3)
    res = synthetic_reserve_prices(site.index, product="fcr", seed=4)
    with pytest.raises(ValueError, match="imbalance"):
        plot_profiles(site.load, site.pv, site.spot, imbalance=imb.iloc[:-1])
    with pytest.raises(ValueError, match="reserve"):
        plot_profiles(site.load, site.pv, site.spot, reserve=res.iloc[:-1])


def test_generators_reject_bad_index():
    bad = pd.date_range("2025-01-01", periods=1000, freq="h")
    with pytest.raises(ValueError):
        synthetic_load(bad)


def test_validate_clean_profile_ok(site):
    rep = validate_profile(site.load)
    assert rep.ok and rep.step_minutes == 15.0


def test_validate_detects_problems(site):
    s = site.load.copy()
    s = s.drop(s.index[1000:1100])  # gap
    s.iloc[5] = -3.0  # negative
    s.iloc[10] = np.nan  # missing
    s = pd.concat([s, s.iloc[:2]])  # duplicates
    rep = validate_profile(s)
    text = " | ".join(rep.issues)
    assert not rep.ok
    assert "gap" in text and "negative" in text and "missing" in text and "duplicate" in text


def test_validate_flags_wrong_step_short_span_and_units():
    idx = pd.date_range("2025-01-01", periods=24 * 30, freq="h")
    s = pd.Series(150_000.0, index=idx)  # watts, hourly, one month
    text = " | ".join(validate_profile(s).issues)
    assert "expected 15" in text and "only" in text and "W instead of kW" in text


def test_load_profile_csv_roundtrip_and_bad_rows(tmp_path, site):
    path = tmp_path / "load.csv"
    df = pd.DataFrame({"time": site.index.astype(str), "kw": site.load.to_numpy()})
    df.loc[3, "time"] = "not-a-date"
    df.to_csv(path, index=False)
    s, rep = load_profile_csv(path)
    assert len(s) == len(site.index) - 1
    assert not rep.ok and any("unparseable" in i for i in rep.issues)


def test_synthetic_imbalance_prices_reproducible_and_plausible(site):
    imb = synthetic_imbalance_prices(site.spot, seed=3)
    assert imb.name == "imbalance_eur_mwh"
    assert imb.index.equals(site.spot.index)
    assert not imb.isna().any()
    assert imb.min() >= -500.0 and imb.max() <= 1500.0
    # Anchored near spot but more volatile at 15-min resolution
    assert abs(imb.mean() - site.spot.mean()) < 15.0
    assert imb.std() > site.spot.std()
    pd.testing.assert_series_equal(imb, synthetic_imbalance_prices(site.spot, seed=3))
    assert not synthetic_imbalance_prices(site.spot, seed=9).equals(imb)

    bad_spot = site.spot.copy()
    bad_spot.iloc[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        synthetic_imbalance_prices(bad_spot)
    with pytest.raises(ValueError, match="spread_std_eur_mwh"):
        synthetic_imbalance_prices(site.spot, spread_std_eur_mwh=-1.0)
    with pytest.raises(ValueError, match="spike_prob"):
        synthetic_imbalance_prices(site.spot, spike_prob=1.5)


def test_synthetic_reserve_prices_blocks_and_calibration(site):
    fcr = synthetic_reserve_prices(site.index, product="fcr", seed=4)
    assert fcr.name == "reserve_eur_per_mw_h"
    assert fcr.index.equals(site.index)
    assert (fcr > 0).all()
    # Constant across each 4-hour block (16 x 15-min steps)
    vals = fcr.to_numpy()
    assert (vals[0::16] == vals[15::16]).all()
    # Gross annualized mean calibrated to ~142 EUR/kW-yr (142,000 EUR/MW-yr)
    assert fcr.mean() == pytest.approx(142_000.0 / 8760.0, rel=1e-6)
    pd.testing.assert_series_equal(fcr, synthetic_reserve_prices(site.index, product="fcr", seed=4))
    assert not synthetic_reserve_prices(site.index, product="fcr", seed=9).equals(fcr)

    afrr = synthetic_reserve_prices(site.index, product="afrr_capacity", mean_gross_eur_per_mw_h=25.0)
    assert afrr.mean() == pytest.approx(25.0, rel=1e-6)

    with pytest.raises(ValueError, match="unknown reserve product"):
        synthetic_reserve_prices(site.index, product="mfrr")
    with pytest.raises(ValueError, match="mean_gross_eur_per_mw_h"):
        synthetic_reserve_prices(site.index, mean_gross_eur_per_mw_h=0.0)


def test_collapse_single_imbalance_verifies_long_equals_short():
    from scripts.fetch_imbalance_prices import collapse_single_imbalance

    idx = pd.date_range("2026-01-01", periods=8, freq="15min")
    single_df = pd.DataFrame(
        {"Long": [80.0, 95.0, -10.0, 120.0, 60.0, 70.0, 85.0, 90.0],
         "Short": [80.0, 95.0, -10.0, 120.0, 60.0, 70.0, 85.0, 90.0]},
        index=idx,
    )
    s = collapse_single_imbalance(single_df)
    assert s.name == "imbalance_eur_mwh"
    np.testing.assert_allclose(s.to_numpy(), single_df["Long"].to_numpy())

    dual_df = single_df.copy()
    dual_df.loc[idx[2], "Short"] = 140.0
    with pytest.raises(ValueError, match="dual-priced"):
        collapse_single_imbalance(dual_df)
