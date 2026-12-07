"""Synthetic site data generators and input validation.

Everything produced by the ``synthetic_*`` functions is SYNTHETIC. It is
shaped to look plausible (commercial load with demand spikes, Swiss-latitude
PV, day-ahead-style prices with a midday solar dip) but it is not measured
data. Use it to develop and test; replace it with real profiles for real
conclusions.

Conventions: power in kW, prices in EUR/MWh, 15-minute resolution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

STEP_MINUTES = 15
STEPS_PER_DAY = 96


def plot_profiles(
    load: pd.Series,
    pv: pd.Series,
    spot: pd.Series,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Plot load and PV power with spot price on a secondary y-axis.

    Install the optional plotting dependency with ``pip install bess-agent[plotting]``.
    """
    if not load.index.equals(pv.index) or not load.index.equals(spot.index):
        raise ValueError("load, pv, and spot must have identical indexes")

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plot_profiles requires matplotlib; install bess-agent[plotting]"
        ) from exc

    fig, power_axis = plt.subplots()
    price_axis = power_axis.twinx()

    power_axis.plot(load.index, load, label="Load", color="tab:blue")
    power_axis.plot(pv.index, pv, label="PV", color="tab:orange")
    price_axis.plot(spot.index, spot, label="Spot", color="tab:green")

    power_axis.set_xlabel("Time")
    power_axis.set_ylabel("Power (kW)")
    price_axis.set_ylabel("Spot price (EUR/MWh)")
    power_axis.set_title("Load, PV, and spot price")

    lines = power_axis.lines + price_axis.lines
    power_axis.legend(lines, [line.get_label() for line in lines])

    return fig, (power_axis, price_axis)


def make_index(year: int = 2025) -> pd.DatetimeIndex:
    """Regular 15-minute index covering one calendar year (naive local time)."""
    start = pd.Timestamp(year=year, month=1, day=1)
    end = pd.Timestamp(year=year + 1, month=1, day=1)
    return pd.date_range(start, end, freq=f"{STEP_MINUTES}min", inclusive="left")


def _require_regular_days(index: pd.DatetimeIndex) -> None:
    if (
        len(index) < STEPS_PER_DAY
        or (index[1] - index[0]) != pd.Timedelta(minutes=STEP_MINUTES)
        or len(index) % STEPS_PER_DAY
    ):
        raise ValueError("index must be a regular 15-minute index covering whole days")


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    # Generate an AR(1) series where each value depends on the previous value
    # and an independent normally distributed shock.
    eps = rng.normal(0.0, sigma, n)
    out = np.empty(n)
    x = 0.0
    for i in range(n):
        x = phi * x + eps[i]
        out[i] = x
    return out


def synthetic_load(
    index: pd.DatetimeIndex,
    base_kw: float = 40.0,
    typical_daytime_kw: float = 140.0,
    spikes_per_month: float = 6.0,
    seed: int = 0,
) -> pd.Series:
    """Commercial/industrial load: night base, workday daytime plateau, demand spikes.

    ``typical_daytime_kw`` is roughly the midday level on a normal workday.
    Spikes (30-60 min, e.g. machine start-ups) land on ~``spikes_per_month``
    workdays per month and are what makes peak shaving valuable.
    """
    _require_regular_days(index)
    rng = np.random.default_rng(seed)
    n = len(index)
    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    dow = index.day_of_week.to_numpy()
    doy = index.day_of_year.to_numpy().astype(float)

    workday = (dow < 5).astype(float)
    day_shape = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)  # 06-18h hump
    season = 1.0 + 0.08 * np.cos(2 * np.pi * (doy - 20.0) / 365.0)
    activity = 0.30 + 0.70 * workday

    load = base_kw + (typical_daytime_kw - base_kw) * day_shape * activity
    load = load * season * (1.0 + _ar1(rng, n, 0.9, 0.03))

    p_spike = min(spikes_per_month / 21.0, 1.0)
    for d in range(n // STEPS_PER_DAY):
        if dow[d * STEPS_PER_DAY] < 5 and rng.random() < p_spike:
            start = d * STEPS_PER_DAY + int(rng.integers(32, 64))  # 08:00-16:00
            length = int(rng.integers(2, 5))
            load[start : start + length] += rng.uniform(0.25, 0.45) * typical_daytime_kw

    load = np.maximum(load, 0.5 * base_kw)
    return pd.Series(load, index=index, name="load_kw")


def synthetic_pv(
    index: pd.DatetimeIndex,
    kwp: float = 150.0,
    specific_yield_kwh_per_kwp: float = 1050.0,
    latitude_deg: float = 47.0,
    seed: int = 1,
) -> pd.Series:
    """Rough PV profile: clear-sky geometry x daily cloudiness, scaled to a target yield.

    The shape comes from solar geometry at ``latitude_deg``; the annual energy is
    then normalised to ``specific_yield_kwh_per_kwp`` (about what PVGIS gives for
    Swiss sites). Swap in PVGIS output for anything beyond a demo.
    """
    _require_regular_days(index)
    rng = np.random.default_rng(seed)
    n = len(index)
    doy = index.day_of_year.to_numpy().astype(float)
    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60.0 + 0.125  # mid-step
    solar_hour = hour - 0.5  # solar noon ~12:30 local standard time

    decl = np.radians(23.44) * np.sin(2 * np.pi * (doy - 81.0) / 365.0)
    lat = np.radians(latitude_deg)
    ha = np.radians(15.0 * (solar_hour - 12.0))
    sin_el = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    clear = np.clip(sin_el, 0.0, None) ** 1.15

    kt_day = rng.beta(2.0, 1.5, size=n // STEPS_PER_DAY)
    kt = np.repeat(kt_day, STEPS_PER_DAY)
    cloud = (0.2 + 0.8 * kt) * np.clip(1.0 + _ar1(rng, n, 0.8, 0.05), 0.3, 1.3)
    shape = clear * cloud

    dt_h = STEP_MINUTES / 60.0
    years = n * dt_h / 8760.0
    target_kwh = kwp * specific_yield_kwh_per_kwp * years
    scale = target_kwh / (shape.sum() * dt_h)
    pv = np.minimum(shape * scale, kwp)
    return pd.Series(pv, index=index, name="pv_kw")


def synthetic_prices(index: pd.DatetimeIndex, seed: int = 2) -> pd.Series:
    """Day-ahead-style spot price in EUR/MWh: hourly blocks held for four 15-min steps.

    Winter-high / summer-low level, morning and evening peaks, a midday solar dip
    that deepens in summer (occasionally negative), cheaper weekends, and a
    day-level offset standing in for weather/gas regimes.
    """
    _require_regular_days(index)
    rng = np.random.default_rng(seed)
    hidx = index[::4]
    n_h = len(hidx)
    h = hidx.hour.to_numpy().astype(float)
    doy = hidx.day_of_year.to_numpy().astype(float)
    dow = hidx.day_of_week.to_numpy()

    winter = np.cos(2 * np.pi * (doy - 15.0) / 365.0)  # +1 mid-Jan, -1 mid-Jul
    summer = (1.0 - winter) / 2.0
    base = 85.0 + 25.0 * winter
    # Amplitudes chosen so the average daily max-min spread is ~100 EUR/MWh,
    # in line with recent Central European day-ahead markets.
    morning = 30.0 * np.exp(-(((h - 8.0) / 1.8) ** 2))
    evening = 75.0 * np.exp(-(((h - 19.0) / 2.0) ** 2)) * (0.6 + 0.4 * (1.0 - summer))
    dip = -90.0 * summer * np.exp(-(((h - 13.0) / 2.6) ** 2))
    weekend = -12.0 * (dow >= 5)

    day_offset = rng.normal(0.0, 18.0, n_h // 24 + 1)[np.arange(n_h) // 24]
    noise = _ar1(rng, n_h, 0.6, 4.0)

    price_h = base + morning + evening + dip + weekend + day_offset + noise
    price_h = np.maximum(price_h, -80.0)
    return pd.Series(np.repeat(price_h, 4)[: len(index)], index=index, name="spot_eur_mwh")


# --------------------------------------------------------------------------- #
# Validation of user-supplied profiles
# --------------------------------------------------------------------------- #


@dataclass
class ProfileReport:
    ok: bool
    n_rows: int
    step_minutes: float | None
    start: str | None
    end: str | None
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def validate_profile(
    s: pd.Series,
    expected_step_minutes: float = STEP_MINUTES,
    allow_negative: bool = False,
) -> ProfileReport:
    """Check a load/price/PV series and return human-readable issues.

    Designed so an LLM can read the issues and decide whether to ask the user
    for clarification instead of silently computing on bad data.
    """
    issues: list[str] = []
    n = len(s)
    if not isinstance(s.index, pd.DatetimeIndex):
        return ProfileReport(False, n, None, None, None, ["index is not a DatetimeIndex"])
    if n < 2:
        return ProfileReport(False, n, None, None, None, ["fewer than 2 rows"])

    if not s.index.is_monotonic_increasing:
        issues.append("timestamps are not sorted")
    dups = int(s.index.duplicated().sum())
    if dups:
        issues.append(f"{dups} duplicate timestamps")
    n_nan = int(s.isna().sum())
    if n_nan:
        issues.append(f"{n_nan} missing/non-numeric values")

    idx = s.index.sort_values().unique()
    minutes = ((idx[1:] - idx[:-1]) / pd.Timedelta(minutes=1)).to_numpy(dtype=float)
    step = float(np.median(minutes)) if len(minutes) else None
    if step is not None and abs(step - expected_step_minutes) > 1e-6:
        issues.append(
            f"time step is {step:g} min, expected {expected_step_minutes:g} min (resampling needed)"
        )
    if step:
        gap_mask = minutes > 1.5 * step
        if gap_mask.any():
            missing = int(np.round(minutes[gap_mask] / step - 1).sum())
            issues.append(f"{int(gap_mask.sum())} gaps (~{missing} missing steps)")
    span_days = (idx[-1] - idx[0]).days
    if span_days < 360:
        issues.append(f"covers only {span_days} days; annual economics need ~1 full year")

    vals = s.dropna()
    if len(vals):
        if not allow_negative:
            neg = int((vals < 0).sum())
            if neg:
                issues.append(f"{neg} negative values")
        med, mx = float(vals.median()), float(vals.max())
        if med > 0 and mx / med > 25:
            issues.append(f"max/median ratio is {mx / med:.0f}: outliers or a unit problem?")
        if med > 5000:
            issues.append(f"median is {med:.0f}: are these W instead of kW (or kWh per step)?")

    return ProfileReport(
        ok=not issues,
        n_rows=n,
        step_minutes=step,
        start=str(idx[0]),
        end=str(idx[-1]),
        issues=issues,
    )


def load_profile_csv(
    path: str | Path,
    time_col: str | None = None,
    value_col: str | None = None,
    **validate_kwargs,
) -> tuple[pd.Series, ProfileReport]:
    """Read a two-column CSV (timestamp, value) and validate it."""
    df = pd.read_csv(path)
    tcol = time_col or df.columns[0]
    vcol = value_col or df.columns[1]
    ts = pd.to_datetime(df[tcol], errors="coerce")
    s = pd.Series(
        pd.to_numeric(df[vcol], errors="coerce").to_numpy(dtype=float),
        index=pd.DatetimeIndex(ts),
        name=str(vcol),
    )
    bad_ts = int(s.index.isna().sum())
    s = s[~s.index.isna()]
    report = validate_profile(s, **validate_kwargs)
    if bad_ts:
        report.issues.append(f"{bad_ts} rows with unparseable timestamps were dropped")
        report.ok = False
    return s, report


def load_price_csv(
    path: str | Path,
    time_col: str | None = None,
    value_col: str | None = None,
) -> tuple[pd.Series, ProfileReport]:
    """Read a spot-price CSV (timestamp, EUR/MWh) and validate it.

    Prices may be negative, so validation uses ``allow_negative=True``.
    The returned series is named ``spot_eur_mwh``.
    """
    s, report = load_profile_csv(
        path, time_col=time_col, value_col=value_col, allow_negative=True
    )
    s = s.rename("spot_eur_mwh")
    return s, report
