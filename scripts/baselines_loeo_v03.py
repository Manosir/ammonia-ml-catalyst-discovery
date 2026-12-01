#!/usr/bin/env python3
"""Leave-element-out baselines for the frozen v0.3 protocol (reports/v0.3_protocol.md, rule 1).

Late completion of R2: rule 1 requires the model D to beat baseline B in grouped CV AND in
leave-element-out. baselines_v03.py ran the grouped CV only. This script runs the second half
and is disclosed as such in the protocol.

Mirrors run_leave_element_out in evaluate_screening.py:
- elements: exactly those in the eval json (leave_element_out.per_element), same order;
- for each element e: test = CLEAN rows whose bulk contains e; train = CLEAN rows without e;
- A floor = evaluate_screening.floor_predict; D = one pooled HistGradientBoosting on all
  screening features (same make_regressor); B = per-adsorbate OLS on site_group_mean,
  site_period_mean and their product (same as baselines_v03.py);
- summary = mean over elements, 95% CI by bootstrap over ELEMENTS (test sets overlap, so rows are not
  resampled); paired differences are bootstrapped on the per-element difference vectors.

Before anything is written, the per-element row counts and the A and D MAEs are compared with the
eval json. A mismatch beyond CHECK_TOL aborts the run (guard against a split/key mismatch).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ammonia_ai import schema as S

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bl", HERE / "baselines_v03.py")
bl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bl)

ELEMENT = re.compile(r"[A-Z][a-z]?")  # same pattern as evaluate_screening
ADSORBATES = bl.ADSORBATES
LABEL = bl.LABEL
CHECK_TOL = 1e-3
REQUIRED = bl.REQUIRED + ["bulk_symbols"]
NAMES = ["A_floor", "B_ols", "D_full", "B_minus_A", "D_minus_A", "D_minus_B"]


def element_sets(symbols):
    return [frozenset(ELEMENT.findall(s)) for s in symbols]


def element_split(els, clean, element):
    """Clean rows containing the element (test) and clean rows without it (train)."""
    has = np.array([element in s for s in els])
    clean_idx = np.where(clean)[0]
    return clean_idx[~has[clean_idx]], clean_idx[has[clean_idx]]


def run_loeo(df, ev, elements, max_iter=200):
    y = df[LABEL].to_numpy(float)
    ads = df["adsorbate"].astype(str).to_numpy()
    cls = df["class"].to_numpy()
    clean = df["is_clean_primary_regression_row"].to_numpy(bool)
    if not np.isin(ads, ADSORBATES).all():
        raise ValueError("unknown adsorbate label in table")
    key = (pd.Series(ads) + "_" + pd.Series(cls).astype(str)).to_numpy()
    X_ols = bl.ols_features(df)
    X_full = df[list(S.SCREENING_FEATURES)].to_numpy(float)
    els = element_sets(df["bulk_symbols"].astype(str))
    recs = []
    for k, e in enumerate(elements):
        tr, te = element_split(els, clean, e)
        if te.size == 0:
            raise ValueError(f"no clean test rows for element {e}")
        pA = ev.floor_predict(y, key, tr, te)
        pD = ev.make_regressor(max_iter).fit(X_full[tr], y[tr]).predict(X_full[te])
        pB = np.full(te.size, np.nan)
        for ad in np.unique(ads[te]):
            m = ads[te] == ad
            tr_a = tr[ads[tr] == ad]
            if tr_a.size < bl.N_OLS_COEF:
                raise ValueError(f"element {e}: only {tr_a.size} training rows for {ad}")
            pB[m] = bl.ols_fit_predict(X_ols[tr_a], y[tr_a], X_ols[te[m]])
        if np.isnan(pB).any():
            raise ValueError(f"element {e}: unfilled B predictions")
        c0 = cls[te] == 0
        rec = {"element": e, "rows": int(te.size), "rows_class0": int(c0.sum())}
        for nm, p in (("A_floor", pA), ("B_ols", pB), ("D_full", pD)):
            ae = np.abs(y[te] - p)
            rec[nm] = float(ae.mean())
            rec[nm + "_c0"] = float(ae[c0].mean()) if c0.any() else float("nan")
        recs.append(rec)
        print(f"  {e}: {te.size} test rows ({k + 1}/{len(elements)})", flush=True)
    return pd.DataFrame(recs)


def boot_mean(v, B, rng):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    draws = np.array([rng.choice(v, size=len(v)).mean() for _ in range(max(B, 1))])
    return [float(v.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def summarize(R, bootstrap, seed):
    out = {}
    for label, suf in (("all_clean_rows", ""), ("class0", "_c0")):
        A, Bm, D = R["A_floor" + suf], R["B_ols" + suf], R["D_full" + suf]
        rng = np.random.default_rng(seed)
        out[label] = {
            "n_elements": int(A.notna().sum()),
            "A_floor": float(A.mean()), "B_ols": boot_mean(Bm, bootstrap, rng),
            "D_full": boot_mean(D, bootstrap, rng),
            "B_minus_A": boot_mean(Bm - A, bootstrap, rng),
            "D_minus_A": boot_mean(D - A, bootstrap, rng),
            "D_minus_B": boot_mean(D - Bm, bootstrap, rng),
            "elements_D_beats_B": int((D < Bm).sum()),
        }
    return out


def check_against_eval(R, ref_records, tol=CHECK_TOL):
    """Per-element rows, A and D MAE vs eval json. Returns (details, ok)."""
    ref = {r["element"]: r for r in ref_records}
    ok, det = True, {}
    for _, row in R.iterrows():
        r = ref.get(row["element"])
        if r is None:
            ok = False
            det[row["element"]] = "missing in eval json"
            continue
        d = {"rows": (int(row["rows"]), int(r["rows"])),
             "floor": (float(row["A_floor"]), float(r["floor"])),
             "full": (float(row["D_full"]), float(r["full"]))}
        if d["rows"][0] != d["rows"][1] or abs(d["floor"][0] - d["floor"][1]) > tol \
                or abs(d["full"][0] - d["full"][1]) > tol:
            ok = False
        det[row["element"]] = d
    return det, ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="results/v03/oc20_adsorbates_features.parquet")
    ap.add_argument("--out", default="results/v03/baselines_loeo.json")
    ap.add_argument("--eval-json", default="results/v03/eval_six.json")
    ap.add_argument("--registry", default=str(S.DEFAULT_REGISTRY), help="registry CSV, or 'none' (tests only)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--max-elements", type=int, default=0, help="smoke test: first N elements only")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    ev = bl.load_evaluate_screening()
    df = pd.read_parquet(a.table).reset_index(drop=True)
    if str(a.registry).lower() != "none":
        S.validate_feature_frame(df, registry_path=a.registry)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"table lacks {missing}")
    if not (df["is_clean_primary_regression_row"].to_numpy(bool) == (df["anomaly"].to_numpy() == 0)).all():
        raise SystemExit("is_clean_primary_regression_row disagrees with anomaly == 0")
    ref_records = json.loads(Path(a.eval_json).read_text())["leave_element_out"]["per_element"]
    elements = [r["element"] for r in ref_records]
    if a.max_elements:
        elements = elements[: a.max_elements]
    print(f"{len(df):,} rows | leave-element-out on {len(elements)} elements (list from {a.eval_json})", flush=True)

    R = run_loeo(df, ev, elements, a.max_iter)
    det, ok = check_against_eval(R, ref_records)
    if not ok:
        bad = {k: v for k, v in det.items() if isinstance(v, str) or any(
            abs(v[n][0] - v[n][1]) > CHECK_TOL for n in ("rows", "floor", "full"))}
        raise SystemExit("ABORT: per-element rows/floor/full differ from eval json; nothing written.\n"
                         + json.dumps(bad, indent=1))
    print("check vs eval json: OK", flush=True)

    res = summarize(R, a.bootstrap, a.seed)
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    for label, b in res.items():
        print(f"\n{label} ({b['n_elements']} elements)  A {b['A_floor']:.3f} | B {f(b['B_ols'])} | D {f(b['D_full'])}")
        print(f"  B-A {f(b['B_minus_A'])} | D-A {f(b['D_minus_A'])} | D-B {f(b['D_minus_B'])} | "
              f"D beats B on {b['elements_D_beats_B']} of {b['n_elements']} elements")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema_version": S.SCHEMA_VERSION, "table": str(a.table),
                               "settings": {k: v for k, v in vars(a).items() if k not in ("table", "out", "registry")},
                               "check_vs_eval_six": det, "summary": res,
                               "per_element": R.to_dict("records")}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
