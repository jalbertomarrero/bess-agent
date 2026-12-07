#!/usr/bin/env python3
"""Fetch Swiss (CH) day-ahead spot prices from ENTSO-E and write a bess-agent-compatible CSV.

Usage::

    ENTSOE_API_KEY=your-token python scripts/fetch_entsoe_prices.py 2025
    ENTSOE_API_KEY=your-token python scripts/fetch_entsoe_prices.py 2025 -o data/ch_spot_2025.csv

The script:

1. Queries the full calendar year of day-ahead prices for CH.
2. Converts to Europe/Zurich naive-local timestamps.
3. If hourly data (CH before Nov 2026), forward-fills to 15-min resolution.
4. Handles DST: drops duplicate hours (fall-back), forward-fills missing
   hours (spring-forward).
5. Writes a two-column CSV: ``timestamp, spot_eur_mwh``.

Requires: ``pip install bess-agent[entsoe]``

API key: set ``ENTSOE_API_KEY`` environment variable (get a free token at
https://transparency.entsoe.eu/ → register → request API access).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd


def fetch_entsoe_prices(year: int, api_key: str) -> pd.Series:
    """Fetch CH day-ahead prices for a full calendar year from ENTSO-E.

    Returns a gap-free, 15-minute-resolution :class:`pd.Series` with naive
    local (Europe/Zurich) timestamps, suitable for ``bess-agent`` simulation.

    Parameters
    ----------
    year:
        Calendar year to fetch (e.g. ``2025``).
    api_key:
        ENTSO-E Transparency Platform API token.

    Returns
    -------
    pd.Series
        Series named ``spot_eur_mwh`` with a regular 15-minute
        :class:`pd.DatetimeIndex` covering the full year.
    """
    try:
        from entsoe import EntsoePandasClient
    except ImportError as exc:
        raise ImportError(
            "fetch_entsoe_prices requires entsoe-py; install with: "
            "pip install bess-agent[entsoe]"
        ) from exc

    client = EntsoePandasClient(api_key=api_key)

    # ENTSO-E requires timezone-aware boundaries
    tz = "Europe/Zurich"
    start = pd.Timestamp(year=year, month=1, day=1, tz=tz)
    end = pd.Timestamp(year=year + 1, month=1, day=1, tz=tz)

    print(f"Fetching CH day-ahead prices for {year} from ENTSO-E...")
    prices = client.query_day_ahead_prices("CH", start=start, end=end)

    # Convert to Europe/Zurich and strip timezone → naive local time
    # (matches the existing bess-agent convention of tz-naive timestamps)
    prices.index = prices.index.tz_convert(tz).tz_localize(None)
    prices.name = "spot_eur_mwh"

    # Detect resolution from median step
    diffs = prices.index.to_series().diff().dropna()
    median_step_min = diffs.median().total_seconds() / 60
    print(
        f"  Received {len(prices)} data points, "
        f"median step: {median_step_min:.0f} min"
    )

    # Build the target gap-free 15-minute index for the full year
    target_index = pd.date_range(
        start=pd.Timestamp(year=year, month=1, day=1),
        end=pd.Timestamp(year=year + 1, month=1, day=1),
        freq="15min",
        inclusive="left",
    )

    if median_step_min >= 55:
        print("  Hourly data detected → forward-filling to 15-minute resolution")

    # Handle DST artefacts:
    #   Fall-back (Oct): duplicated timestamps → keep first
    #   Spring-forward (Mar): missing timestamps → forward-fill
    # Then reindex onto the clean 15-min grid (also upsamples hourly → 15-min).
    prices = prices[~prices.index.duplicated(keep="first")]
    prices = prices.reindex(target_index).ffill().bfill()

    assert len(prices) == len(target_index), (
        f"Length mismatch after reindex: {len(prices)} vs {len(target_index)}"
    )

    prices.index.name = "timestamp"
    return prices


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Swiss (CH) day-ahead spot prices from ENTSO-E "
        "and write a bess-agent-compatible CSV.",
    )
    parser.add_argument(
        "year",
        type=int,
        help="Calendar year to fetch (e.g. 2025)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output CSV path (default: data/ch_spot_<year>.csv)",
    )
    args = parser.parse_args()

    api_key = os.environ.get("ENTSOE_API_KEY")
    if not api_key:
        print(
            "ERROR: Set the ENTSOE_API_KEY environment variable.",
            file=sys.stderr,
        )
        print(
            "  Get a free token at https://transparency.entsoe.eu/",
            file=sys.stderr,
        )
        sys.exit(1)

    prices = fetch_entsoe_prices(args.year, api_key)

    output = args.output or f"data/ch_spot_{args.year}.csv"
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out_path, header=True)
    print(f"  Wrote {len(prices)} rows to {out_path}")

    # Quick self-validation using bess-agent's own loader
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bess_agent import load_price_csv

    _, report = load_price_csv(out_path)
    if report.ok:
        print(
            f"  ✓ Validation passed: {report.n_rows} rows, "
            f"{report.start} → {report.end}"
        )
    else:
        print(f"  ⚠ Validation issues: {report.issues}")


if __name__ == "__main__":
    main()
