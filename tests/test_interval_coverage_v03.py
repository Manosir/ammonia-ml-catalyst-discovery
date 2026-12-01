#!/usr/bin/env python3
"""Tests for interval_coverage_v03.py - loaded via importlib."""

import importlib.util
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

from ammonia_ai import schema as S
from ammonia_ai.uncertainty import (
    compute_conformal_quantiles,
    compute_prediction_intervals_conformal,
    HistGradientBoostingRegressor,
)


# Load interval_coverage_v03.py via importlib
_spec = importlib.util.spec_from_file_location(
    "interval_coverage_v03", Path(__file__).parent.parent / "scripts" / "interval_coverage_v03.py"
)
_ic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ic)

run_interval_coverage = _ic.run_interval_coverage
assign_folds = _ic.assign_folds
group_bootstrap = _ic.group_bootstrap


# --- Synthetic data generation ---

def make_synthetic_table(n_rows=500, n_systems=50, seed=42):
    """Create a synthetic feature table matching the screening-v4 contract."""
    rng = np.random.default_rng(seed)

    # Create chemical systems
    systems = [f"sys_{i}" for i in range(n_systems)]
    system_per_row = rng.choice(systems, size=n_rows)

    # Adsorbates (6 including H)
    adsorbates = ["N", "N2", "NH", "NH2", "NH3", "H"]
    ads_per_row = rng.choice(adsorbates, size=n_rows)

    # Classes (0-3)
    classes = rng.integers(0, 4, size=n_rows)

    # Generate 64 screening features
    feature_data = rng.normal(size=(n_rows, len(S.SCREENING_FEATURES)))

    # Target: adsorption energy (some correlation with first few features)
    target = (
        0.5 * feature_data[:, 0]
        - 0.3 * feature_data[:, 1]
        + 0.2 * feature_data[:, 2]
        + rng.normal(0, 0.5, size=n_rows)
    )

    # Clean rows (anomaly == 0) - 90% clean
    is_clean = rng.random(n_rows) < 0.9
    anomaly = np.where(is_clean, 0, rng.integers(1, 4, size=n_rows))

    # Split
    splits = rng.choice(["train", "val_is", "val_oos_bulk"], size=n_rows, p=[0.7, 0.15, 0.15])

    # Bulk symbols (for group key)
    elements = ["Fe", "Co", "Ni", "Cu", "Ru", "Rh", "Pd", "Ag", "Os", "Ir", "Pt", "Au"]
    bulk_symbols = [rng.choice(elements) + str(rng.integers(1, 4)) for _ in range(n_rows)]

    df = pd.DataFrame({
        "system_id": [f"id_{i}" for i in range(n_rows)],
        "bulk_chemsys": system_per_row,
        "bulk_symbols": bulk_symbols,
        "adsorbate": ads_per_row,
        "class": classes,
        "anomaly": anomaly,
        "split": splits,
        "is_clean_primary_regression_row": is_clean,
        "adsorption_energy_eV": target,
    })

    # Add screening features
    for i, feat in enumerate(S.SCREENING_FEATURES):
        df[feat] = feature_data[:, i]

    return df


def test_assign_folds_balances_groups():
    """Test that assign_folds puts whole groups in one fold."""
    groups = np.array(["A"] * 10 + ["B"] * 10 + ["C"] * 10 + ["D"] * 10 + ["E"] * 10)
    folds = assign_folds(groups, k=5, seed=42)

    # Each group should be entirely in one fold
    for g in ["A", "B", "C", "D", "E"]:
        mask = groups == g
        fold_vals = folds[mask]
        assert len(set(fold_vals)) == 1, f"Group {g} split across folds: {set(fold_vals)}"


def test_group_bootstrap_resamples_groups():
    """Test that group_bootstrap resamples whole groups."""
    groups = np.array(["A"] * 10 + ["B"] * 10 + ["C"] * 10)

    def stat(idx):
        return float(np.mean(idx))

    pt, lo, hi = group_bootstrap(groups, stat, B=100, seed=42)

    # Should return point estimate and CI
    assert len(pt) == 1
    assert len(lo) == 1
    assert len(hi) == 1
    assert lo[0] <= pt[0] <= hi[0]


def test_interval_coverage_output_structure():
    """Test that the output JSON has the expected structure with all_rows and clean_rows."""
    df = make_synthetic_table(n_rows=200, n_systems=20, seed=42)

    # Run with minimal bootstrap for speed
    results = run_interval_coverage(df, bootstrap=10, seed=42, folds=3, repeats=1)

    # Check structure
    assert "schema_version" in results
    assert results["schema_version"] == S.SCHEMA_VERSION
    assert "protocol" in results
    assert results["protocol"] == "v0.3_R3"
    assert "settings" in results
    assert "per_adsorbate" in results
    assert "primary_coverage_note" in results

    for ad in ["N", "N2", "NH", "NH2", "NH3", "H"]:
        assert ad in results["per_adsorbate"]
        ad_result = results["per_adsorbate"][ad]
        # Should have both all_rows and clean_rows
        assert "all_rows" in ad_result
        assert "clean_rows" in ad_result

        for key in ["all_rows", "clean_rows"]:
            block = ad_result[key]
            assert "coverage" in block
            assert "coverage_ci" in block
            assert "mean_width" in block
            assert "n_distinct_rows" in block

            if block["coverage"] is not None:
                assert 0 <= block["coverage"] <= 1
                assert len(block["coverage_ci"]) == 2
                assert block["coverage_ci"][0] <= block["coverage"] <= block["coverage_ci"][1]


# --- Monkeypatch tests for compute_conformal_quantiles ---

def _make_minimal_df():
    """Create a minimal synthetic table for monkeypatch tests."""
    return make_synthetic_table(n_rows=100, n_systems=10, seed=999)


def _train_median_model(df):
    """Train a median HGB model on clean rows."""
    train_df = df[df["is_clean_primary_regression_row"]].copy()
    model = HistGradientBoostingRegressor(max_iter=50, learning_rate=0.1, early_stopping=False, random_state=42)
    X = train_df[list(S.SCREENING_FEATURES)].to_numpy(dtype=float)
    y = train_df["adsorption_energy_eV"].to_numpy(dtype=float)
    model.fit(X, y)
    return model, train_df


def test_monkeypatch_quantile_100_yields_full_coverage():
    """If compute_conformal_quantiles returns 100.0, coverage should be 1.0."""
    df = _make_minimal_df()
    model, train_df = _train_median_model(df)

    # Patch where it's used in interval_coverage_v03 module
    with patch.object(_ic, "compute_conformal_quantiles") as mock_quantiles:
        # Return 100.0 for all adsorbates
        mock_quantiles.return_value = {ad: 100.0 for ad in ["N", "N2", "NH", "NH2", "NH3", "H"]}

        results = run_interval_coverage(df, bootstrap=10, seed=42, folds=3, repeats=1)

    for ad in ["N", "N2", "NH", "NH2", "NH3", "H"]:
        cov = results["per_adsorbate"][ad]["all_rows"]["coverage"]
        assert cov is not None, f"Coverage is None for {ad}"
        assert cov == 1.0, f"Expected coverage 1.0 for {ad}, got {cov}"


def test_monkeypatch_quantile_tiny_yields_near_zero_coverage():
    """If compute_conformal_quantiles returns 1e-9, coverage should be < 0.05."""
    df = _make_minimal_df()
    model, train_df = _train_median_model(df)

    # Patch where it's used in interval_coverage_v03 module
    with patch.object(_ic, "compute_conformal_quantiles") as mock_quantiles:
        # Return 1e-9 for all adsorbates (effectively zero width)
        mock_quantiles.return_value = {ad: 1e-9 for ad in ["N", "N2", "NH", "NH2", "NH3", "H"]}

        results = run_interval_coverage(df, bootstrap=10, seed=42, folds=3, repeats=1)

    for ad in ["N", "N2", "NH", "NH2", "NH3", "H"]:
        cov = results["per_adsorbate"][ad]["all_rows"]["coverage"]
        assert cov is not None, f"Coverage is None for {ad}"
        assert cov < 0.05, f"Expected coverage < 0.05 for {ad}, got {cov}"


def test_monkeypatch_missing_H_raises_ValueError():
    """If compute_conformal_quantiles returns dict without 'H', should raise ValueError."""
    df = _make_minimal_df()
    model, train_df = _train_median_model(df)

    # Patch where it's used in interval_coverage_v03 module
    with patch.object(_ic, "compute_conformal_quantiles") as mock_quantiles:
        # Return dict WITHOUT H
        mock_quantiles.return_value = {ad: 0.5 for ad in ["N", "N2", "NH", "NH2", "NH3"]}

        with pytest.raises(ValueError, match="Missing quantile for adsorbate H"):
            run_interval_coverage(df, bootstrap=10, seed=42, folds=3, repeats=1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])