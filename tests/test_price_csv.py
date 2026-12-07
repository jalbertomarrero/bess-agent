"""Tests for load_price_csv and the price CSV format contract."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bess_agent import load_price_csv
from bess_agent.data import STEP_MINUTES, make_index


class TestLoadPriceCsv:
    """Round-trip and validation tests for load_price_csv."""

    def test_roundtrip_clean_prices(self, tmp_path):
        """Write synthetic prices to CSV, read back, verify report.ok."""
        idx = make_index(2025)
        rng = np.random.default_rng(42)
        prices = pd.Series(
            rng.uniform(20.0, 150.0, len(idx)), index=idx, name="spot_eur_mwh"
        )
        path = tmp_path / "spot.csv"
        df = pd.DataFrame(
            {"timestamp": idx.astype(str), "spot_eur_mwh": prices.values}
        )
        df.to_csv(path, index=False)

        s, report = load_price_csv(path)
        assert report.ok
        assert report.n_rows == len(idx)
        assert report.step_minutes == STEP_MINUTES
        assert s.name == "spot_eur_mwh"

    def test_negative_prices_accepted(self, tmp_path):
        """Prices can be negative (solar surplus / wind surplus)."""
        idx = make_index(2025)
        prices = pd.Series(-10.0, index=idx, name="spot_eur_mwh")
        path = tmp_path / "neg_spot.csv"
        pd.DataFrame(
            {"timestamp": idx.astype(str), "spot_eur_mwh": prices.values}
        ).to_csv(path, index=False)

        s, report = load_price_csv(path)
        assert report.ok
        assert (s < 0).all()

    def test_negative_prices_would_fail_load_profile(self, tmp_path):
        """Contrast: load_profile_csv (default allow_negative=False) flags negatives."""
        from bess_agent import load_profile_csv

        idx = make_index(2025)
        prices = pd.Series(-10.0, index=idx)
        path = tmp_path / "neg.csv"
        pd.DataFrame(
            {"timestamp": idx.astype(str), "value": prices.values}
        ).to_csv(path, index=False)

        _, report = load_profile_csv(path)
        assert not report.ok
        assert any("negative" in i for i in report.issues)

    def test_custom_column_names(self, tmp_path):
        """Column names can be overridden."""
        idx = make_index(2025)
        prices = pd.Series(50.0, index=idx)
        path = tmp_path / "custom.csv"
        pd.DataFrame({"ts": idx.astype(str), "price": prices.values}).to_csv(
            path, index=False
        )

        s, report = load_price_csv(path, time_col="ts", value_col="price")
        assert report.ok
        assert s.name == "spot_eur_mwh"

    def test_bad_timestamps_flagged(self, tmp_path):
        """Unparseable timestamps are dropped and flagged."""
        idx = make_index(2025)
        path = tmp_path / "bad.csv"
        df = pd.DataFrame(
            {"timestamp": idx.astype(str), "spot_eur_mwh": 50.0}
        )
        df.loc[0, "timestamp"] = "not-a-date"
        df.loc[1, "timestamp"] = "also-bad"
        df.to_csv(path, index=False)

        s, report = load_price_csv(path)
        assert not report.ok
        assert any("unparseable" in i for i in report.issues)
        assert len(s) == len(idx) - 2

    def test_hourly_csv_flagged_as_wrong_step(self, tmp_path):
        """An hourly price CSV is flagged (needs resampling to 15 min)."""
        idx = pd.date_range("2025-01-01", periods=8760, freq="h")
        path = tmp_path / "hourly.csv"
        pd.DataFrame(
            {"timestamp": idx.astype(str), "spot_eur_mwh": 80.0}
        ).to_csv(path, index=False)

        _, report = load_price_csv(path)
        assert not report.ok
        assert any("expected 15" in i for i in report.issues)
