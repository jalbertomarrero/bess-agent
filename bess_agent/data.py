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
    imbalance: pd.Series | None = None,
    reserve: pd.Series | None = None,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Plot load and PV power with spot (and optional imbalance / reserve) prices.

    Install the optional plotting dependency with ``pip install bess-agent[plotting]``.

    When ``imbalance`` (EUR/MWh) is provided, it is plotted on the secondary
    price axis alongside ``spot``. When ``reserve`` (EUR/MW/h) is provided, a
    shared-x lower subplot is added so reserve capacity prices keep their own
    unit and scale.
    """
    if not load.index.equals(pv.index) or not load.index.equals(spot.index):
        raise ValueError("load, pv, and spot must have identical indexes")
    if imbalance is not None and not load.index.equals(imbalance.index):
        raise ValueError("imbalance must have identical index to load, pv, and spot")
    if reserve is not None and not load.index.equals(reserve.index):
        raise ValueError("reserve must have identical index to load, pv, and spot")

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "plot_profiles requires matplotlib; install bess-agent[plotting]"
        ) from exc

    if reserve is not None:
        fig, (power_axis, reserve_axis) = plt.subplots(
            2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]}
        )
    else:
        fig, power_axis = plt.subplots()
        reserve_axis = None

    price_axis = power_axis.twinx()

    power_axis.plot(load.index, load, label="Load", color="tab:blue")
    power_axis.plot(pv.index, pv, label="PV", color="tab:orange")
    price_axis.plot(spot.index, spot, label="Spot", color="tab:green")
    if imbalance is not None:
        price_axis.plot(
            imbalance.index,
            imbalance,
            label="Imbalance",
            color="tab:red",
            alpha=0.75,
            linewidth=1.0,
        )

    power_axis.set_ylabel("Power (kW)")
    price_axis.set_ylabel(
        "Price (EUR/MWh)" if imbalance is not None else "Spot price (EUR/MWh)"
    )

    if imbalance is not None and reserve is not None:
        title = "Load, PV, spot, imbalance, and reserve prices"
    elif imbalance is not None:
        title = "Load, PV, spot, and imbalance prices"
    elif reserve is not None:
        title = "Load, PV, spot, and reserve prices"
    else:
        title = "Load, PV, and spot price"
    power_axis.set_title(title)

    lines = power_axis.lines + price_axis.lines
    power_axis.legend(lines, [line.get_label() for line in lines])

    if reserve_axis is not None:
        reserve_axis.step(
            reserve.index,
            reserve,
            where="post",
            label="Reserve",
            color="tab:purple",
        )
        reserve_axis.set_xlabel("Time")
        reserve_axis.set_ylabel("Reserve price (EUR/MW/h)")
        reserve_axis.legend()
        return fig, (power_axis, price_axis, reserve_axis)

    power_axis.set_xlabel("Time")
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


def synthetic_imbalance_prices(
    spot_eur_mwh: pd.Series,
    spread_std_eur_mwh: float = 35.0,
    spike_prob: float = 0.03,
    spike_scale_eur_mwh: float = 120.0,
    scarcity_adder_eur_mwh: float = 10.0,
    seed: int = 3,
) -> pd.Series:
    """Synthetic 15-min Swiss Single Imbalance Pricing series (EUR/MWh).

    SYNTHETIC DATA FOR DEV/TESTING ONLY — never present as real Swissgrid
    settlement prices. Anchored to ``spot_eur_mwh`` with AR(1) 15-minute
    system-balance persistence, elevated summer midday PV-forecast volatility,
    fat-tailed short/long spikes, and a ±``scarcity_adder_eur_mwh`` add-on
    (mimicking Swissgrid's ±10 EUR/MWh Knappheitskomponente on extreme steps).
    """
    if not isinstance(spot_eur_mwh, pd.Series) or not isinstance(
        spot_eur_mwh.index, pd.DatetimeIndex
    ):
        raise ValueError("spot_eur_mwh must be a pd.Series with a DatetimeIndex")
    _require_regular_days(spot_eur_mwh.index)
    if spot_eur_mwh.isna().any():
        raise ValueError("spot_eur_mwh contains NaN values")
    if spread_std_eur_mwh < 0:
        raise ValueError("spread_std_eur_mwh must be >= 0")
    if not 0.0 <= spike_prob <= 1.0:
        raise ValueError("spike_prob must be in [0, 1]")
    if spike_scale_eur_mwh < 0:
        raise ValueError("spike_scale_eur_mwh must be >= 0")
    if scarcity_adder_eur_mwh < 0:
        raise ValueError("scarcity_adder_eur_mwh must be >= 0")

    idx = spot_eur_mwh.index
    n = len(idx)
    rng = np.random.default_rng(seed)

    hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    doy = idx.day_of_year.to_numpy().astype(float)
    summer = 0.5 * (1.0 - np.cos(2 * np.pi * (doy - 15.0) / 365.0))
    midday = np.exp(-(((hour - 13.0) / 3.0) ** 2))
    vol_mult = 1.0 + 0.35 * summer * midday

    # AR(1) innovations scaled so stationary std ≈ spread_std_eur_mwh * vol_mult
    phi = 0.65
    innov_std = spread_std_eur_mwh * float(np.sqrt(1.0 - phi * phi))
    spread = _ar1(rng, n, phi, innov_std) * vol_mult

    # Fat-tailed short (+) and long (-) imbalance excursions
    if spike_prob > 0.0 and spike_scale_eur_mwh > 0.0:
        is_spike = rng.random(n) < spike_prob
        signs = rng.choice(np.array([-1.0, 1.0]), size=n)
        mags = rng.exponential(spike_scale_eur_mwh, size=n)
        spread = spread + np.where(is_spike, signs * mags, 0.0)

    # Scarcity component (Knappheitskomponente) on extreme system excursions
    if scarcity_adder_eur_mwh > 0.0 and spread_std_eur_mwh > 0.0:
        thresh = 2.5 * spread_std_eur_mwh
        scarcity = np.where(
            np.abs(spread) > thresh, np.sign(spread) * scarcity_adder_eur_mwh, 0.0
        )
        spread = spread + scarcity

    imb = np.clip(spot_eur_mwh.to_numpy(dtype=float) + spread, -500.0, 1500.0)
    return pd.Series(imb, index=idx, name="imbalance_eur_mwh")


_RESERVE_PRODUCTS: dict[str, float] = {
    # Indicative gross clearing averages (EUR/MW/h) calibrated to 2024-2025 FCR
    # Cooperation (~142 EUR/kW-yr) and indicative aFRR capacity (~180 EUR/kW-yr).
    "fcr": 142_000.0 / 8760.0,
    "afrr_capacity": 180_000.0 / 8760.0,
}


def synthetic_reserve_prices(
    index: pd.DatetimeIndex,
    product: str = "fcr",
    mean_gross_eur_per_mw_h: float | None = None,
    seed: int = 4,
) -> pd.Series:
    """Synthetic gross ancillary service capacity prices in EUR/MW/h (4-h blocks).

    SYNTHETIC DATA FOR DEV/TESTING ONLY — never present as real Swissgrid /
    FCR Cooperation auction clearing prices. Returns gross wholesale clearing
    prices in ``EUR/MW/h`` held constant across each 4-hour auction block (6
    blocks/day, 16 × 15-min steps per block), without any VPP aggregator fee
    baked in (apply ``vpp_fee_share`` in ``PolicyRegime``).
    """
    _require_regular_days(index)
    if product not in _RESERVE_PRODUCTS:
        raise ValueError(
            f"unknown reserve product {product!r}; choose from {tuple(_RESERVE_PRODUCTS)}"
        )
    target_mean = (
        _RESERVE_PRODUCTS[product]
        if mean_gross_eur_per_mw_h is None
        else float(mean_gross_eur_per_mw_h)
    )
    if target_mean <= 0:
        raise ValueError("mean_gross_eur_per_mw_h must be > 0")

    steps_per_block = 16  # 4 hours at 15-min resolution
    bidx = index[::steps_per_block]
    n_b = len(bidx)
    rng = np.random.default_rng(seed)

    doy = bidx.day_of_year.to_numpy().astype(float)
    block_hour = bidx.hour.to_numpy().astype(float)

    # Seasonal + diurnal block structure: FCR peaks slightly in summer PV ramps
    # and evening/morning blocks; aFRR capacity leans more toward winter peaks.
    if product == "fcr":
        season = 1.0 - 0.12 * np.cos(2 * np.pi * (doy - 15.0) / 365.0)
        diurnal = 1.0 + 0.15 * np.sin(np.pi * (block_hour - 4.0) / 16.0)
        sigma = 0.25
    else:
        season = 1.0 + 0.20 * np.cos(2 * np.pi * (doy - 15.0) / 365.0)
        diurnal = 1.0 + 0.20 * np.sin(np.pi * (block_hour - 4.0) / 16.0)
        sigma = 0.35

    log_noise = _ar1(rng, n_b, 0.70, sigma * float(np.sqrt(1.0 - 0.70**2)))
    raw = np.maximum(season * np.maximum(diurnal, 0.5) * np.exp(log_noise), 0.05)
    block_prices = raw * (target_mean / float(raw.mean()))

    series_vals = np.repeat(block_prices, steps_per_block)[: len(index)]
    return pd.Series(series_vals, index=index, name="reserve_eur_per_mw_h")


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
    time_format: str | None = None,
    **validate_kwargs,
) -> tuple[pd.Series, ProfileReport]:
    """Read a two-column CSV (timestamp, value) and validate it."""
    df = pd.read_csv(path)
    tcol = time_col or df.columns[0]
    vcol = value_col or df.columns[1]
    ts = pd.to_datetime(df[tcol], format=time_format or "mixed", errors="coerce")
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
    time_format: str | None = None,
) -> tuple[pd.Series, ProfileReport]:
    """Read a spot-price CSV (timestamp, EUR/MWh) and validate it.

    Prices may be negative, so validation uses ``allow_negative=True``.
    The returned series is named ``spot_eur_mwh``.
    """
    s, report = load_profile_csv(
        path,
        time_col=time_col,
        value_col=value_col,
        time_format=time_format,
        allow_negative=True,
    )
    s = s.rename("spot_eur_mwh")
    return s, report
