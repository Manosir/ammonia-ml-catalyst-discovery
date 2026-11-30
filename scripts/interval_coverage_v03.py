#!/usr/bin/env python3
"""Interval coverage evaluation per R3 of v0.3 protocol.

Measures coverage of the DEPLOYED interval using src/ammonia_ai/uncertainty.py:
- Outer chemical-system grouped CV (same assign_folds as evaluate_screening.py)
- Per outer fold: train median HGB on outer-train clean rows
- Get per-adsorbate quantiles via compute_conformal_quantiles on outer-train only
- Apply fixed width pred +/- q via compute_prediction_intervals_conformal logic
- Assert every adsorbate including H has its own quantile (no 0.6 fallback)
- Report per adsorbate: coverage, mean width, n, and group-bootstrap CI of coverage
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ammonia_ai import schema as S
from ammonia_ai.uncertainty import (
    compute_conformal_quantiles,
    compute_prediction_intervals_conformal,
)

warnings.filterwarnings("ignore")

ADSORBATES = ["N", "N2", "NH", "NH2", "NH3", "H"]
TARGET = "adsorption_energy_eV"
CONFORMAL_ALPHA = 0.10  # 90% intervals
N_SPLITS = 5
REPEATS = 3
BOOTSTRAP = 1000
SEED = 0
MAX_ITER = 200


# Load evaluate_screening.py to reuse its assign_folds, group_bootstrap, and make_regressor
_eval_spec = importlib.util.spec_from_file_location("evaluate_screening", Path(__file__).parent / "evaluate_screening.py")
_eval = importlib.util.module_from_spec(_eval_spec)
_eval_spec.loader.exec_module(_eval)

assign_folds = _eval.assign_folds
group_bootstrap = _eval.group_bootstrap
make_regressor = _eval.make_regressor


def load_table(path, registry):
    df = pd.read_parquet(path).reset_index(drop=True)
    required = ["adsorbate", "class", "anomaly", "split", "bulk_chemsys", "bulk_symbols",
                TARGET, "is_clean_primary_regression_row"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(f"table lacks columns {missing}")
    S.validate_feature_frame(df, registry_path=registry)
    if not (df["is_clean_primary_regression_row"].to_numpy() == (df["anomaly"].to_numpy() == 0)).all():
        raise SystemExit("is_clean_primary_regression_row disagrees with anomaly == 0")
    return df


def run_interval_coverage(df, bootstrap=BOOTSTRAP, seed=SEED, folds=N_SPLITS, repeats=REPEATS, max_iter=MAX_ITER):
    """Run interval coverage evaluation per R3 protocol."""
    # Prepare data arrays
    X = df[list(S.SCREENING_FEATURES)].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)
    groups = df["bulk_chemsys"].astype(str).to_numpy()
    adsorbates = df["adsorbate"].astype(str).to_numpy()
    clean = df["is_clean_primary_regression_row"].to_numpy()

    # Storage for per-row indicators across repeats
    # For each adsorbate: list of (row_idx, repeat, indicator_all, indicator_clean, width)
    indicators_all = {ad: [] for ad in ADSORBATES}
    indicators_clean = {ad: [] for ad in ADSORBATES}
    widths = {ad: [] for ad in ADSORBATES}

    for r in range(repeats):
        fold = assign_folds(groups, folds, seed + 100 + r)
        for f in range(folds):
            te = np.where(fold == f)[0]
            tr = np.where((fold != f) & clean)[0]

            # Train median HGB on outer-train clean rows (copied from run_grouped line 148)
            model_median = make_regressor(max_iter=max_iter).fit(X[tr], y[tr])

            # Create train_df for compute_conformal_quantiles (outer-train clean only)
            train_df = df.iloc[tr].copy()

            # Get per-adsorbate quantiles via DEPLOYED function
            quantiles = compute_conformal_quantiles(
                train_df, model_median,
                n_splits=folds,
                alpha=CONFORMAL_ALPHA,
                random_state=seed + r * folds + f,
            )

            # Assert every adsorbate in test set has its own quantile
            test_adsorbates = np.unique(adsorbates[te])
            for ad in test_adsorbates:
                if ad not in quantiles:
                    raise ValueError(f"Missing quantile for adsorbate {ad} in fold {f} repeat {r}")

            # Build ad_model dict with just the quantiles
            ad_model = {"conformal_quantiles": quantiles}

            # Test dataframe
            test_df = df.iloc[te].copy()

            # Compute intervals using DEPLOYED function logic
            pred_median, pred_low, pred_high = compute_prediction_intervals_conformal(
                test_df, model_median, ad_model
            )

            # Evaluate coverage per held-out row
            for i, row_idx in enumerate(te):
                ad = adsorbates[row_idx]
                y_true = y[row_idx]
                p_low = pred_low[i]
                p_high = pred_high[i]
                w = p_high - p_low

                in_interval = (y_true >= p_low) and (y_true <= p_high)

                indicators_all[ad].append((row_idx, r, in_interval))
                if clean[row_idx]:
                    indicators_clean[ad].append((row_idx, r, in_interval))
                widths[ad].append((row_idx, w))

            print(f"  repeat {r+1}/{repeats}, fold {f+1}/{folds} done", flush=True)

    # Aggregate per adsorbate
    summary = {}

    for ad in ADSORBATES:
        if not indicators_all[ad]:
            summary[ad] = {
                "all_rows": {"coverage": None, "coverage_ci": [None, None], "mean_width": None, "n_distinct_rows": 0},
                "clean_rows": {"coverage": None, "coverage_ci": [None, None], "mean_width": None, "n_distinct_rows": 0},
            }
            continue

        # --- ALL ROWS ---
        # Average indicator over repeats per row, then mean over distinct rows
        row_to_indicators = {}
        for row_idx, r, ind in indicators_all[ad]:
            row_to_indicators.setdefault(row_idx, []).append(ind)
        row_coverage = np.array([np.mean(v) for v in row_to_indicators.values()])
        distinct_rows = np.array(list(row_to_indicators.keys()))

        cov_point_all = float(row_coverage.mean())
        n_distinct_all = len(row_coverage)

        # Mean width pooled over all row-repeat pairs
        all_widths = np.array([w for _, w in widths[ad]])
        width_point_all = float(all_widths.mean()) if len(all_widths) > 0 else None

        # Group-bootstrap CI: resample bulk_chemsys groups
        # Stat function: average the row_coverage values for the sampled groups
        row_groups = groups[distinct_rows]

        def cov_stat_all(idx):
            return float(row_coverage[idx].mean())

        pt_all, lo_all, hi_all = group_bootstrap(row_groups, cov_stat_all, bootstrap, seed + 1000 + ADSORBATES.index(ad))

        # --- CLEAN ROWS ---
        row_to_indicators_clean = {}
        for row_idx, r, ind in indicators_clean[ad]:
            row_to_indicators_clean.setdefault(row_idx, []).append(ind)
        row_coverage_clean = np.array([np.mean(v) for v in row_to_indicators_clean.values()])
        distinct_rows_clean = np.array(list(row_to_indicators_clean.keys()))

        if len(row_coverage_clean) > 0:
            cov_point_clean = float(row_coverage_clean.mean())
            n_distinct_clean = len(row_coverage_clean)

            row_groups_clean = groups[distinct_rows_clean]

            def cov_stat_clean(idx):
                return float(row_coverage_clean[idx].mean())

            pt_clean, lo_clean, hi_clean = group_bootstrap(row_groups_clean, cov_stat_clean, bootstrap, seed + 2000 + ADSORBATES.index(ad))
        else:
            cov_point_clean = None
            n_distinct_clean = 0
            pt_clean = lo_clean = hi_clean = np.array([None])

        # Mean width for clean rows
        clean_widths = np.array([w for row_idx, w in widths[ad] if clean[row_idx]])
        width_point_clean = float(clean_widths.mean()) if len(clean_widths) > 0 else None

        # Store both
        summary[ad] = {
            "all_rows": {
                "coverage": float(pt_all[0]) if pt_all[0] is not None else None,
                "coverage_ci": [float(lo_all[0]), float(hi_all[0])] if lo_all[0] is not None else [None, None],
                "mean_width": width_point_all,
                "n_distinct_rows": n_distinct_all,
            },
            "clean_rows": {
                "coverage": float(pt_clean[0]) if pt_clean[0] is not None else None,
                "coverage_ci": [float(lo_clean[0]), float(hi_clean[0])] if lo_clean[0] is not None else [None, None],
                "mean_width": width_point_clean,
                "n_distinct_rows": n_distinct_clean,
            },
        }

        # Check threshold (0.88 to 0.92 per protocol R3)
        if pt_all[0] is not None:
            in_threshold = 0.88 <= pt_all[0] <= 0.92
            status = "PASS" if in_threshold else "FAIL"
            print(f"  {ad} (all): coverage={pt_all[0]:.4f} [{lo_all[0]:.4f}, {hi_all[0]:.4f}] width={width_point_all:.4f} n={n_distinct_all} {status}")
        if pt_clean[0] is not None:
            in_threshold = 0.88 <= pt_clean[0] <= 0.92
            status = "PASS" if in_threshold else "FAIL"
            print(f"  {ad} (clean): coverage={pt_clean[0]:.4f} [{lo_clean[0]:.4f}, {hi_clean[0]:.4f}] width={width_point_clean:.4f} n={n_distinct_clean} {status}")

    primary_note = ("primary row set = all held-out rows, secondary = clean rows, "
                    "per reports/v0.3_protocol.md Amendment 2")

    results = {
        "schema_version": S.SCHEMA_VERSION,
        "protocol": "v0.3_R3",
        "primary_coverage_note": primary_note,
        "primary": "all_rows",
        "settings": {
            "conformal_alpha": CONFORMAL_ALPHA,
            "n_splits": folds,
            "repeats": repeats,
            "bootstrap": bootstrap,
            "seed": seed,
            "max_iter": max_iter,
        },
        "per_adsorbate": summary,
    }

    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", default="results/v03/oc20_adsorbates_features.parquet")
    ap.add_argument("--out", default="results/v03/interval_coverage.json")
    ap.add_argument("--registry", default=str(S.DEFAULT_REGISTRY))
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--folds", type=int, default=N_SPLITS)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--max-iter", type=int, default=MAX_ITER)
    a = ap.parse_args(argv)

    df = load_table(a.table, None if str(a.registry).lower() == "none" else a.registry)
    print(f"{len(df):,} rows | {int(df['is_clean_primary_regression_row'].sum()):,} clean | {df['bulk_chemsys'].nunique():,} chemical systems", flush=True)

    results = run_interval_coverage(df, bootstrap=a.bootstrap, seed=a.seed, folds=a.folds, repeats=a.repeats, max_iter=a.max_iter)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())