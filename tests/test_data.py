import numpy as np
import pandas as pd
import pytest

from bess_agent import (
    load_profile_csv,
    make_index,
    plot_profiles,
    synthetic_load,
    synthetic_prices,
    synthetic_pv,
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


def test_plot_profiles_rejects_misaligned_indexes(site):
    with pytest.raises(ValueError, match="identical indexes"):
        plot_profiles(site.load, site.pv, site.spot.iloc[:-1])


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
