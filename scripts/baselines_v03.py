#!/usr/bin/env python3
"""Baselines for the frozen v0.3 protocol (reports/v0.3_protocol.md, R2).

A  floor       training mean per (adsorbate, class), via evaluate_screening.floor_predict
B  periodic    per-adsorbate OLS on site_group_mean, site_period_mean and their product
C  d-band      NOT AVAILABLE: d-band features are not screening-time features (Amendment 1)
D  full model  HistGradientBoosting on all screening features, all adsorbates pooled,
               built like run_grouped in evaluate_screening.py

Folds, training rows and test rows follow run_grouped: one fold vector over ALL rows per
repeat (seed + 100 + r), train on clean rows outside the fold, test on every row of the
held-out chemical systems, errors averaged over repeats. Primary row set: clean rows;
secondary: all rows. Paired differences come from ONE group bootstrap per row set.

Before any bootstrap the clean-row MAE of A and D is compared with eval_six.json. If they
differ by more than CHECK_TOL the run aborts without writing results (a guard against a
fold/key mismatch with the main evaluation).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ammonia_ai import schema as S

ADSORBATES = ["N", "N2", "NH", "NH2", "NH3", "H"]
POOL = ["N", "N2", "NH", "NH2", "NH3"]
LABEL = "adsorption_energy_eV"
N_OLS_COEF = 4  # intercept, group mean, period mean, product
CHECK_TOL = 1e-3  # eV
NAMES = ["A_floor_mae", "B_ols_mae", "D_full_mae", "B_minus_A", "D_minus_A", "D_minus_B"]
REQUIRED = ["adsorbate", "class", "anomaly", "bulk_chemsys", LABEL,
            "is_clean_primary_regression_row", "site_group_mean", "site_period_mean"]


def load_evaluate_screening():
    spec = importlib.util.spec_from_file_location(
        "ev", Path(__file__).resolve().parents[1] / "scripts" / "evaluate_screening.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def ols_features(df):
    g = df["site_group_mean"].to_numpy(float)
    p = df["site_period_mean"].to_numpy(float)
    return np.column_stack([g, p, g * p])


def ols_fit_predict(X_tr, y_tr, X_te):
    """OLS with intercept (numpy lstsq). Refuses to fit with fewer rows than coefficients."""
    if len(X_tr) < N_OLS_COEF:
        raise ValueError(f"OLS needs at least {N_OLS_COEF} training rows, got {len(X_tr)}")
    A = np.column_stack([np.ones(len(X_tr)), X_tr])
    coef, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
    return np.column_stack([np.ones(len(X_te)), X_te]) @ coef


def run_cv(df, ev, folds=5, repeats=3, seed=0, max_iter=200):
    """Per-row out-of-fold errors of A, B, D (averaged over repeats) and B predictions."""
    y = df[LABEL].to_numpy(float)
    groups = df["bulk_chemsys"].astype(str).to_numpy()
    ads = df["adsorbate"].astype(str).to_numpy()
    clean = df["is_clean_primary_regression_row"].to_numpy(bool)
    if not np.isin(ads, ADSORBATES).all():
        raise ValueError("unknown adsorbate label in table")
    key = (pd.Series(ads) + "_" + pd.Series(df["class"].to_numpy()).astype(str)).to_numpy()
    X_ols = ols_features(df)
    X_full = df[list(S.SCREENING_FEATURES)].to_numpy(float)

    n = len(df)
    err = {k: np.zeros(n) for k in ("A", "B", "D")}
    pred_B = np.zeros(n)
    for r in range(repeats):
        fold = ev.assign_folds(groups, folds, seed + 100 + r)  # as run_grouped
        for f in range(folds):
            te = np.where(fold == f)[0]
            tr = np.where((fold != f) & clean)[0]
            # check OLS training data BEFORE fitting anything (no silent skips)
            per_ads = {}
            for ad in ADSORBATES:
                te_a = te[ads[te] == ad]
                if te_a.size == 0:
                    continue
                tr_a = tr[ads[tr] == ad]
                if tr_a.size < N_OLS_COEF:
                    raise ValueError(f"repeat {r} fold {f}: only {tr_a.size} training rows "
                                     f"for adsorbate {ad}, need {N_OLS_COEF}")
                per_ads[ad] = (tr_a, te_a)
            # A: floor
            err["A"][te] += np.abs(y[te] - ev.floor_predict(y, key, tr, te)) / repeats
            # D: full model, all adsorbates together
            p_D = ev.make_regressor(max_iter).fit(X_full[tr], y[tr]).predict(X_full[te])
            err["D"][te] += np.abs(y[te] - p_D) / repeats
            # B: OLS per adsorbate
            for ad, (tr_a, te_a) in per_ads.items():
                p_B = ols_fit_predict(X_ols[tr_a], y[tr_a], X_ols[te_a])
                pred_B[te_a] += p_B / repeats
                err["B"][te_a] += np.abs(y[te_a] - p_B) / repeats
            print(f"  repeat {r + 1}/{repeats}, fold {f + 1}/{folds} done", flush=True)
    return {"err": err, "pred_B": pred_B, "y": y, "groups": groups, "ads": ads, "clean": clean}


def paired_block(cv, idx, bootstrap, seed, ev):
    eA, eB, eD = (cv["err"][k][idx] for k in ("A", "B", "D"))

    def stat(i):
        return np.array([eA[i].mean(), eB[i].mean(), eD[i].mean(),
                         (eB - eA)[i].mean(), (eD - eA)[i].mean(), (eD - eB)[i].mean()])

    pt, lo, hi = ev.group_bootstrap(cv["groups"][idx], stat, bootstrap, seed)
    block = {nm: [float(pt[j]), float(lo[j]), float(hi[j])] for j, nm in enumerate(NAMES)}
    block["n_rows"] = int(idx.size)
    return block


def _point(v):
    if isinstance(v, (list, tuple)):
        v = v[0]
    return None if v is None else float(v)


def check_against_eval(cv, eval_path):
    """Compare clean-row MAE of A and D per adsorbate with eval_six.json. Returns (dict, ok)."""
    if str(eval_path).lower() == "none" or not Path(eval_path).exists():
        return {"status": "skipped (no eval json)"}, True
    ref = json.loads(Path(eval_path).read_text())["grouped_clean_by_adsorbate"]
    out, ok = {}, True
    for ad in ADSORBATES:
        sel = (cv["ads"] == ad) & cv["clean"]
        ours = {"floor": float(cv["err"]["A"][sel].mean()), "full": float(cv["err"]["D"][sel].mean())}
        entry = {}
        for k in ("floor", "full"):
            theirs = _point(ref.get(ad, {}).get(k))
            diff = None if theirs is None else abs(ours[k] - theirs)
            entry[k] = {"our": ours[k], "theirs": theirs, "abs_diff": diff}
            if diff is None or diff > CHECK_TOL:
                ok = False
        out[ad] = entry
    return out, ok


def summarize(cv, bootstrap, seed, ev):
    ads, clean, y, groups = cv["ads"], cv["clean"], cv["y"], cv["groups"]
    res = {"per_adsorbate": {}, "pooled_N_N2_NH_NH2_NH3": {}}
    for name in ADSORBATES + ["pooled"]:
        sel = np.isin(ads, POOL) if name == "pooled" else ads == name
        block = {"clean_rows": paired_block(cv, np.where(sel & clean)[0], bootstrap, seed, ev),
                 "all_rows": paired_block(cv, np.where(sel)[0], bootstrap, seed, ev)}
        if name != "pooled":  # Spearman only within an adsorbate, like run_grouped
            idx = np.where(sel & clean)[0]
            pb, yy = cv["pred_B"][idx], y[idx]
            B_s = min(bootstrap, 300)
            pt, lo, hi = ev.group_bootstrap(
                groups[idx], lambda i: ev.spearman_safe(pb[i], yy[i]), B_s, seed + 7)
            block["B_spearman_clean"] = [float(pt[0]), float(lo[0]), float(hi[0])]
            res["per_adsorbate"][name] = block
        else:
            res["pooled_N_N2_NH_NH2_NH3"] = block
    return res


def print_summary(res):
    def line(tag, b):
        f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
        print(f"  {tag:10s} n={b['n_rows']:6d}  A {f(b['A_floor_mae'])}  B {f(b['B_ols_mae'])}  "
              f"D {f(b['D_full_mae'])}")
        print(f"  {'':10s} {'':8s}  B-A {f(b['B_minus_A'])}  D-A {f(b['D_minus_A'])}  D-B {f(b['D_minus_B'])}")
    for name, b in list(res["per_adsorbate"].items()) + [("pooled", res["pooled_N_N2_NH_NH2_NH3"])]:
        print(f"\n{name}")
        line("clean", b["clean_rows"])
        line("all rows", b["all_rows"])
        if "B_spearman_clean" in b:
            s = b["B_spearman_clean"]
            print(f"  B Spearman (clean) {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}]")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="results/v03/oc20_adsorbates_features.parquet")
    ap.add_argument("--out", default="results/v03/baselines.json")
    ap.add_argument("--eval-json", default="results/v03/eval_six.json", help="'none' to skip the check")
    ap.add_argument("--registry", default=str(S.DEFAULT_REGISTRY), help="registry CSV, or 'none' (tests only)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    ev = load_evaluate_screening()
    df = pd.read_parquet(a.table).reset_index(drop=True)
    if str(a.registry).lower() != "none":
        S.validate_feature_frame(df, registry_path=a.registry)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"table lacks {missing}")
    if not (df["is_clean_primary_regression_row"].to_numpy(bool) == (df["anomaly"].to_numpy() == 0)).all():
        raise SystemExit("is_clean_primary_regression_row disagrees with anomaly == 0")

    clean_n = int(df["is_clean_primary_regression_row"].sum())
    print(f"{len(df):,} rows | {clean_n:,} clean | {df['bulk_chemsys'].nunique():,} chemical systems", flush=True)
    print("Baseline C: not available, d-band features are not screening-time features", flush=True)

    cv = run_cv(df, ev, a.folds, a.repeats, a.seed, a.max_iter)
    check, ok = check_against_eval(cv, a.eval_json)
    if not ok:
        raise SystemExit("ABORT: clean-row MAE of A/D differs from eval json by more than "
                         f"{CHECK_TOL} eV (or is missing); nothing written.\n"
                         + json.dumps(check, indent=1))
    print("check vs eval json: OK" if "status" not in check else f"check vs eval json: {check['status']}", flush=True)

    res = summarize(cv, a.bootstrap, a.seed, ev)
    results = {
        "schema_version": S.SCHEMA_VERSION,
        "table": str(a.table), "rows": int(len(df)), "clean_rows": clean_n,
        "settings": {k: v for k, v in vars(a).items() if k not in ("table", "out", "registry")},
        "primary_row_set": "clean_rows",
        "baseline_C": "not available, d-band features are not screening-time features",
        "check_vs_eval_six": check,
        **res,
    }
    print_summary(res)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
