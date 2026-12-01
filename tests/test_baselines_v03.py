"""Synthetic tests for scripts/baselines_v03.py (loaded via importlib; no real data)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ammonia_ai import schema as S

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load("ev_for_baselines_test", "scripts/evaluate_screening.py")
bl = _load("bl", "scripts/baselines_v03.py")


def make_table(n_groups=45, rep=4, seed=0, exact=True):
    """Each group holds `rep` rows per adsorbate. The target is an EXACT linear law in
    (site_group_mean, site_period_mean) whose coefficients differ per adsorbate, so a
    per-adsorbate OLS is exact only if it trains on that adsorbate's rows."""
    rng = np.random.default_rng(seed)
    rows = [{"bulk_chemsys": f"G{g}", "adsorbate": ad} for g in range(n_groups)
            for ad in bl.ADSORBATES for _ in range(rep)]
    df = pd.DataFrame(rows)
    n = len(df)
    df["class"] = rng.integers(0, 4, size=n)
    df["anomaly"] = rng.choice([0] * 9 + [1], size=n)
    df["is_clean_primary_regression_row"] = df["anomaly"] == 0
    for feat in S.SCREENING_FEATURES:
        df[feat] = rng.normal(size=n)
    df["site_group_mean"] = rng.normal(8, 2, size=n)
    df["site_period_mean"] = rng.normal(4, 1, size=n)
    g, p = df["site_group_mean"].to_numpy(), df["site_period_mean"].to_numpy()
    i = df["adsorbate"].map({a: k for k, a in enumerate(bl.ADSORBATES)}).to_numpy()
    y = (1 + i) + (2 - 0.5 * i) * g + (3 + 0.2 * i) * p + (0.5 - 0.1 * i) * g * p
    df["adsorption_energy_eV"] = y if exact else y + rng.normal(0, 1, size=n)
    return df


ARGS = ["--registry", "none", "--folds", "3", "--repeats", "1", "--bootstrap", "10",
        "--max-iter", "10", "--eval-json", "none"]


def run_main(df, tmp_path, extra=()):
    table, out = tmp_path / "t.parquet", tmp_path / "o.json"
    df.to_parquet(table, index=False)
    bl.main(["--table", str(table), "--out", str(out), *ARGS, *extra])
    return json.loads(out.read_text())


def test_B_is_exact_when_target_is_adsorbate_specific_linear(tmp_path):
    res = run_main(make_table(), tmp_path)
    for ad in bl.ADSORBATES:
        blk = res["per_adsorbate"][ad]["clean_rows"]
        assert blk["B_ols_mae"][0] < 1e-6, f"{ad}: B trained on wrong rows? {blk['B_ols_mae']}"
        assert blk["A_floor_mae"][0] > 1.0
        assert blk["B_minus_A"][0] < 0


def test_B_wrong_row_selection_would_be_caught():
    """Guard for the index-vs-mask bug: with noise, B must beat nothing trivially and
    its errors must equal an independent per-adsorbate fit."""
    df = make_table(n_groups=30, seed=3, exact=False)
    cv = bl.run_cv(df, ev, folds=3, repeats=1, seed=0, max_iter=5)
    y = df["adsorption_energy_eV"].to_numpy()
    ads = df["adsorbate"].to_numpy()
    clean = df["is_clean_primary_regression_row"].to_numpy()
    fold = ev.assign_folds(df["bulk_chemsys"].astype(str).to_numpy(), 3, 100)
    X = bl.ols_features(df)
    ref = np.zeros(len(df))
    for f in range(3):
        for ad in bl.ADSORBATES:
            tr = (fold != f) & clean & (ads == ad)
            te = (fold == f) & (ads == ad)
            A = np.column_stack([np.ones(tr.sum()), X[tr]])
            coef = np.linalg.lstsq(A, y[tr], rcond=None)[0]
            ref[te] = np.abs(y[te] - np.column_stack([np.ones(te.sum()), X[te]]) @ coef)
    assert np.allclose(cv["err"]["B"], ref, atol=1e-10)


def test_pooled_equals_row_weighted_mean_of_per_adsorbate(tmp_path):
    res = run_main(make_table(seed=1, exact=False), tmp_path)
    for label in ("clean_rows", "all_rows"):
        for nm in ("A_floor_mae", "B_ols_mae", "D_full_mae"):
            num = sum(res["per_adsorbate"][a][label][nm][0] * res["per_adsorbate"][a][label]["n_rows"]
                      for a in bl.ADSORBATES if a in ("N", "N2", "NH", "NH2", "NH3"))
            den = sum(res["per_adsorbate"][a][label]["n_rows"] for a in ("N", "N2", "NH", "NH2", "NH3"))
            pooled = res["pooled_N_N2_NH_NH2_NH3"][label]
            assert den == pooled["n_rows"]
            assert abs(pooled[nm][0] - num / den) < 1e-9


def test_missing_training_rows_for_an_adsorbate_raises():
    df = make_table(n_groups=6, rep=3, seed=5)
    keep = (df["adsorbate"] != "N") | (df["bulk_chemsys"] == "G0")  # N lives in one system only
    df = df[keep].reset_index(drop=True)
    with pytest.raises(ValueError, match="training rows for adsorbate N"):
        bl.run_cv(df, ev, folds=3, repeats=1, seed=0, max_iter=5)


def test_A_and_D_match_a_manual_run_grouped_style_loop():
    df = make_table(n_groups=24, seed=7, exact=False)
    cv = bl.run_cv(df, ev, folds=3, repeats=2, seed=0, max_iter=8)
    y = df["adsorption_energy_eV"].to_numpy()
    groups = df["bulk_chemsys"].astype(str).to_numpy()
    clean = df["is_clean_primary_regression_row"].to_numpy()
    key = (df["adsorbate"].astype(str) + "_" + df["class"].astype(str)).to_numpy()
    X = df[list(S.SCREENING_FEATURES)].to_numpy(float)
    eA, eD = np.zeros(len(df)), np.zeros(len(df))
    for r in range(2):
        fold = ev.assign_folds(groups, 3, 0 + 100 + r)
        for f in range(3):
            te, tr = np.where(fold == f)[0], np.where((fold != f) & clean)[0]
            eA[te] += np.abs(y[te] - ev.floor_predict(y, key, tr, te)) / 2
            eD[te] += np.abs(y[te] - ev.make_regressor(8).fit(X[tr], y[tr]).predict(X[te])) / 2
    assert np.allclose(cv["err"]["A"], eA, atol=1e-12)
    assert np.allclose(cv["err"]["D"], eD, atol=1e-12)


def test_check_against_eval_json_passes_and_aborts(tmp_path):
    df = make_table(n_groups=24, seed=9, exact=False)
    cv = bl.run_cv(df, ev, folds=3, repeats=1, seed=0, max_iter=6)
    ads, clean = df["adsorbate"].to_numpy(), df["is_clean_primary_regression_row"].to_numpy()

    def ref(shift):
        return {"grouped_clean_by_adsorbate": {
            a: {"floor": float(cv["err"]["A"][(ads == a) & clean].mean()) + shift,
                "full": [float(cv["err"]["D"][(ads == a) & clean].mean())]} for a in bl.ADSORBATES}}
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(ref(0.0)))
    bad.write_text(json.dumps(ref(0.01)))
    assert bl.check_against_eval(cv, good)[1] is True
    assert bl.check_against_eval(cv, bad)[1] is False
    table = tmp_path / "t.parquet"
    df.to_parquet(table, index=False)
    base = ["--table", str(table), "--out", str(tmp_path / "o.json"), "--registry", "none",
            "--folds", "3", "--repeats", "1", "--bootstrap", "5", "--max-iter", "6"]
    bl.main([*base, "--eval-json", str(good)])
    assert (tmp_path / "o.json").exists()
    (tmp_path / "o.json").unlink()
    with pytest.raises(SystemExit, match="ABORT"):
        bl.main([*base, "--eval-json", str(bad)])
    assert not (tmp_path / "o.json").exists()


def test_output_declares_baseline_C_unavailable_and_primary_rows(tmp_path):
    res = run_main(make_table(n_groups=20, seed=2, exact=False), tmp_path)
    assert res["baseline_C"].startswith("not available")
    assert res["primary_row_set"] == "clean_rows"
    for blk in res["per_adsorbate"].values():
        assert len(blk["B_spearman_clean"]) == 3


def test_missing_column_and_missing_table(tmp_path):
    df = make_table(n_groups=8).drop(columns=["site_group_mean"])
    table = tmp_path / "t.parquet"
    df.to_parquet(table, index=False)
    with pytest.raises(SystemExit):
        bl.main(["--table", str(table), "--out", str(tmp_path / "o.json"), *ARGS])
    with pytest.raises((SystemExit, FileNotFoundError)):
        bl.main(["--table", str(tmp_path / "none.parquet"), "--out", str(tmp_path / "o.json"), *ARGS])
