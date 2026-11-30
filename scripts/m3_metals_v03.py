#!/usr/bin/env python3
"""Per-metal N* comparison for v0.3 and m3: most-stable-site label vs min prediction."""
from pathlib import Path
import pandas as pd
import argparse

TARGET_METALS = ["Fe", "Co", "Mo", "Rh", "Ru", "Os", "Ni", "Pt"]
LO, HI = -4.0, 5.0
L, P = "adsorption_energy_eV", "predicted_E_ads_eV"


def per_metal(d):
    """Compute most-stable-site label (min over clean N rows in [-4,5] eV)
    and minimum prediction over same metal's rows."""
    rows = []
    for m, g in d.groupby("bulk_chemsys"):
        # Filter to label window for the label calculation
        g_window = g[(g[L] >= LO) & (g[L] <= HI)]
        if len(g_window) == 0:
            continue
        il = g_window[L].idxmin()
        ip = g[P].idxmin()
        rows.append(dict(
            metal=m,
            n=len(g),
            label=g.loc[il, L],
            label_facet=g.loc[il, "miller_index"],
            pred=g.loc[ip, P],
            pred_facet=g.loc[ip, "miller_index"]
        ))
    return pd.DataFrame(rows).sort_values("label").reset_index(drop=True)


def load_and_compute(folder):
    """Load pure_metal_oof.csv from folder and compute per-metal table."""
    path = Path(folder) / "pure_metal_oof.csv"
    df = pd.read_csv(path)
    df = df[(df["adsorbate"] == "N") & (df["is_clean_primary_regression_row"] == True)]
    return per_metal(df)


def get_metal_rows(table, metals):
    """Extract rows for specific metals with label, pred, diff."""
    result = {}
    for m in metals:
        row = table[table["metal"] == m]
        if len(row) == 0:
            result[m] = {"label": None, "pred": None, "diff": None}
        else:
            label = row["label"].values[0]
            pred = row["pred"].values[0]
            result[m] = {"label": label, "pred": pred, "diff": pred - label}
    return result


def main():
    ap = argparse.ArgumentParser(description="Per-metal N* comparison")
    ap.add_argument("--v03-folder", default="results/v03/m3")
    ap.add_argument("--m3-folder", default="results/m3")
    args = ap.parse_args()

    # Compute for both folders
    v03_table = load_and_compute(args.v03_folder)
    m3_table = load_and_compute(args.m3_folder)

    v03_rows = get_metal_rows(v03_table, TARGET_METALS)
    m3_rows = get_metal_rows(m3_table, TARGET_METALS)

    # Print side-by-side table
    print(f"{'Metal':<6} | {'v03_label':>9} {'v03_pred':>9} {'v03_diff':>9} | {'m3_label':>9} {'m3_pred':>9} {'m3_diff':>9}")
    print("-" * 80)
    for m in TARGET_METALS:
        v = v03_rows[m]
        m3 = m3_rows[m]

        v_label = f"{v['label']:.3f}" if v['label'] is not None else "  NA"
        v_pred = f"{v['pred']:.3f}" if v['pred'] is not None else "  NA"
        v_diff = f"{v['diff']:.3f}" if v['diff'] is not None else "  NA"

        m3_label = f"{m3['label']:.3f}" if m3['label'] is not None else "  NA"
        m3_pred = f"{m3['pred']:.3f}" if m3['pred'] is not None else "  NA"
        m3_diff = f"{m3['diff']:.3f}" if m3['diff'] is not None else "  NA"

        print(f"{m:<6} | {v_label:>9} {v_pred:>9} {v_diff:>9} | {m3_label:>9} {m3_pred:>9} {m3_diff:>9}")


if __name__ == "__main__":
    main()