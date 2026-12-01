import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ammonia_ai import schema as S

_p = Path(__file__).resolve().parents[1] / "scripts" / "baselines_loeo_v03.py"
_spec = importlib.util.spec_from_file_location("loeo", _p)
loeo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loeo)


def test_element_split_removes_element_and_uses_clean_rows_only():
    els = loeo.element_sets(["AlPt", "Pt", "Cu", "AlCu", "Al"])
    clean = np.array([True, True, True, False, True])
    tr, te = loeo.element_split(els, clean, "Al")
    assert te.tolist() == [0, 4]          # contain Al and are clean (row 3 is not clean)
    assert tr.tolist() == [1, 2]          # clean and Al-free
    assert not set(tr) & set(te)


def test_element_split_does_not_confuse_P_with_Pt():
    els = loeo.element_sets(["Pt", "P", "PtP"])
    tr, te = loeo.element_split(els, np.ones(3, bool), "P")
    assert te.tolist() == [1, 2] and tr.tolist() == [0]


def test_boot_mean_drops_nan_and_ci_excludes_zero_for_consistent_gain():
    v = np.array([-1.0, -0.9, -1.1, np.nan, -1.0, -0.95])
    m, lo, hi = loeo.boot_mean(v, 200, np.random.default_rng(0))
    assert m < 0 and hi < 0 and lo <= m <= hi


def test_check_against_eval_detects_mismatch():
    R = pd.DataFrame([{"element": "Al", "rows": 10, "A_floor": 1.0, "D_full": 0.5}])
    good = [{"element": "Al", "rows": 10, "floor": 1.0, "full": 0.5}]
    assert loeo.check_against_eval(R, good)[1]
    assert not loeo.check_against_eval(R, [dict(good[0], full=0.6)])[1]
    assert not loeo.check_against_eval(R, [dict(good[0], rows=11)])[1]
    assert not loeo.check_against_eval(R, [])[1]


def test_run_loeo_smoke_on_synthetic_table():
    rng = np.random.default_rng(0)
    n = 240
    sym = rng.choice(["AlPt", "Pt", "CuAl", "Cu", "Pd"], n)
    df = pd.DataFrame(rng.normal(size=(n, len(S.SCREENING_FEATURES))), columns=list(S.SCREENING_FEATURES))
    df["adsorbate"] = rng.choice(["N", "NH"], n)
    df["class"] = rng.integers(0, 3, n)
    df["bulk_symbols"] = sym
    df["site_group_mean"] = rng.uniform(4, 11, n)
    df["site_period_mean"] = rng.uniform(4, 6, n)
    df[loeo.LABEL] = 0.3 * df["site_group_mean"] + rng.normal(0, 0.1, n)
    df["is_clean_primary_regression_row"] = True
    ev = loeo.bl.load_evaluate_screening()
    R = loeo.run_loeo(df, ev, ["Al", "Pd"], max_iter=5)
    assert R["rows"].tolist() == [int(pd.Series(sym).str.contains("Al").sum()), int((sym == "Pd").sum())]
    assert np.isfinite(R[["A_floor", "B_ols", "D_full"]].to_numpy()).all()
    # the linear signal is recoverable by OLS: B must beat the floor here
    assert (R["B_ols"] < R["A_floor"]).all()
