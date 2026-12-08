#!/usr/bin/env python3
"""Fetch Swiss (CH) 15-min single imbalance prices from ENTSO-E and write a CSV.

Usage::

    ENTSOE_API_KEY=your-token python scripts/fetch_imbalance_prices.py 2026
    ENTSOE_API_KEY=your-token python scripts/fetch_imbalance_prices.py 2026 -o data/ch_imbalance_2026.csv

The script:

1. Queries the full calendar year of imbalance prices for CH via
   ``EntsoePandasClient.query_imbalance_prices("CH", ...)``.
2. Explicitly verifies that ``Long`` and ``Short`` imbalance price columns
   match (Switzerland's Single Imbalance Pricing / Ein-Preis-Mechanismus,
   effective Jan 1, 2026) before collapsing to a single ``imbalance_eur_mwh``
   column. Raises ``ValueError`` if dual-priced (pre-2026) data is detected.
3. Converts to Europe/Zurich naive-local timestamps and reindexes onto a
   gap-free 15-minute annual grid (handling DST fall-back / spring-forward).
4. Writes a two-column CSV: ``timestamp,imbalance_eur_mwh`` and self-validates
   with ``load_price_csv()``.

Requires: ``pip install bess-agent[entsoe]``
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def collapse_single_imbalance(
    data: pd.DataFrame | pd.Series,
    tol_eur_mwh: float = 1e-2,
) -> pd.Series:
    """Verify Long == Short single-imbalance pricing and collapse to one Series.

    ENTSO-E's ``query_imbalance_prices("CH", ...)`` returns a DataFrame with
    ``Long`` and ``Short`` columns. Under Switzerland's Jan 2026 Single
    Imbalance Pricing reform, both columns carry the same uniform settlement
    price. If they diverge beyond ``tol_eur_mwh`` (e.g. dual-priced pre-2026
    data), this function raises ``ValueError`` instead of silently averaging.
    """
    if isinstance(data, pd.Series):
        return data.rename("imbalance_eur_mwh")

    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("imbalance price response is empty")

    if data.shape[1] == 1:
        return data.iloc[:, 0].rename("imbalance_eur_mwh")

    cols_lower = {str(c).strip().lower(): c for c in data.columns}
    long_col = cols_lower.get("long")
    short_col = cols_lower.get("short")
    if long_col is None or short_col is None:
        raise ValueError(
            f"expected 'Long' and 'Short' columns in ENTSO-E imbalance response, "
            f"got {list(data.columns)}"
        )

    long_s = pd.to_numeric(data[long_col], errors="coerce")
    short_s = pd.to_numeric(data[short_col], errors="coerce")
    both_valid = long_s.notna() & short_s.notna()
    if not both_valid.any():
        raise ValueError("no valid Long/Short imbalance price pairs found")

    diff = (long_s[both_valid] - short_s[both_valid]).abs()
    mismatched = diff > tol_eur_mwh
    if mismatched.any():
        n_bad = int(mismatched.sum())
        n_tot = int(both_valid.sum())
        max_spread = float(diff.max())
        raise ValueError(
            f"dual-priced imbalance data detected: Long != Short in {n_bad}/{n_tot} "
            f"intervals ({100.0 * n_bad / n_tot:.1f}%, max spread {max_spread:.2f} EUR/MWh). "
            f"Switzerland transitioned to Single Imbalance Pricing on 2026-01-01; "
            f"refusing to silently collapse dual-priced pre-2026 data."
        )

    collapsed = long_s.combine_first(short_s)
    return collapsed.rename("imbalance_eur_mwh")


def fetch_imbalance_prices(year: int, api_key: str) -> pd.Series:
    """Fetch CH single imbalance prices for a full calendar year from ENTSO-E."""
    try:
        from entsoe import EntsoePandasClient
    except ImportError as exc:
        raise ImportError(
            "fetch_imbalance_prices requires entsoe-py; install with: "
            "pip install bess-agent[entsoe]"
        ) from exc

    if year < 2026:
        print(
            f"WARNING: {year} precedes Switzerland's Jan 1, 2026 Single Imbalance Pricing "
            f"reform; dual-priced Long/Short data will raise a ValueError.",
            file=sys.stderr,
        )

    client = EntsoePandasClient(api_key=api_key)
    tz = "Europe/Zurich"
    start = pd.Timestamp(year=year, month=1, day=1, tz=tz)
    end = pd.Timestamp(year=year + 1, month=1, day=1, tz=tz)

    print(f"Fetching CH imbalance prices for {year} from ENTSO-E...")
    raw = client.query_imbalance_prices("CH", start=start, end=end)
    prices = collapse_single_imbalance(raw)

    prices.index = prices.index.tz_convert(tz).tz_localize(None)
    prices.name = "imbalance_eur_mwh"

    target_index = pd.date_range(
        start=pd.Timestamp(year=year, month=1, day=1),
        end=pd.Timestamp(year=year + 1, month=1, day=1),
        freq="15min",
        inclusive="left",
    )

    prices = prices[~prices.index.duplicated(keep="first")]
    prices = prices.reindex(target_index).ffill().bfill()
    if not np.isfinite(prices.to_numpy(dtype=float)).all():
        raise ValueError("imbalance price series still contains NaN/inf after reindexing")

    prices.index.name = "timestamp"
    return prices


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Swiss (CH) 15-min single imbalance prices from ENTSO-E "
        "and write a bess-agent-compatible CSV.",
    )
    parser.add_argument(
        "year",
        type=int,
        help="Calendar year to fetch (2026+ for Swiss Single Imbalance Pricing)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output CSV path (default: data/ch_imbalance_<year>.csv)",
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

    prices = fetch_imbalance_prices(args.year, api_key)

    output = args.output or f"data/ch_imbalance_{args.year}.csv"
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out_path, header=True)
    print(f"  Wrote {len(prices)} rows to {out_path}")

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
