#!/usr/bin/env python3
"""Compute pure-metal leave-one-pure-bulk-out statistics for N* (Spearman and MAE) for three metal sets.

Copied exactly from scripts/generate_h4_figure.py, but with input folder as argument
and no figure output.
"""
from pathlib import Path
import argparse
import pandas as pd
from scipy.stats import spearmanr

LO, HI = -4.0, 5.0          # label-outlier window (policy: flag, report with and without)
L, P = "adsorption_energy_eV", "predicted_E_ads_eV"

# d-block metals groups 3-11
TM = {"Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag",
      "Hf","Ta","W","Re","Os","Ir","Pt","Au"}

# d-block metals groups 6-10
G610 = {"Cr","Mo","W","Mn","Tc","Re","Fe","Ru","Os","Co","Rh","Ir","Ni","Pd","Pt"}


def per_metal(d):
    """For each bulk_chemsys, find the most-stable-site label and minimum prediction."""
    rows = []
    for m, g in d.groupby("bulk_chemsys"):
        il, ip = g[L].idxmin(), g[P].idxmin()
        rows.append(dict(metal=m, n=len(g), label=g.loc[il, L], label_facet=g.loc[il, "miller_index"],
                         pred=g.loc[ip, P], pred_facet=g.loc[ip, "miller_index"]))
    return pd.DataFrame(rows).sort_values("label").reset_index(drop=True)


def compute_stats(folder: Path):
    """Compute statistics for a given results folder."""
    df = pd.read_csv(folder / "pure_metal_oof.csv")
    df = df[(df["adsorbate"] == "N") & (df["is_clean_primary_regression_row"] == True)]
    raw = per_metal(df)
    T = per_metal(df[(df[L] >= LO) & (df[L] <= HI)])
    ALL = T.copy()

    # Filter to d-block groups 3-11
    T = T[T.metal.isin(TM)].reset_index(drop=True)

    # Filter to d-block groups 6-10
    H = T[T.metal.isin(G610)]

    # Compute statistics
    rho_all = spearmanr(ALL.label, ALL.pred)[0]
    mae_all = (ALL.pred - ALL.label).abs().mean()
    n_all = len(ALL)

    rho_tm = spearmanr(T["label"], T["pred"])[0]
    mae_tm = (T["pred"] - T["label"]).abs().mean()
    n_tm = len(T)

    rho_g610 = spearmanr(H["label"], H["pred"])[0]
    mae_g610 = (H["pred"] - H["label"]).abs().mean()
    n_g610 = len(H)

    return {
        "all_elements": {"n": n_all, "spearman": rho_all, "mae": mae_all},
        "groups_3_11": {"n": n_tm, "spearman": rho_tm, "mae": mae_tm},
        "groups_6_10": {"n": n_g610, "spearman": rho_g610, "mae": mae_g610},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", default="results/v03/m3", help="Input folder containing pure_metal_oof.csv")
    a = ap.parse_args()

    folder = Path(a.folder)
    stats = compute_stats(folder)

    print(f"Folder: {folder}")
    print(f"  All elements:        n={stats['all_elements']['n']:3d}, Spearman={stats['all_elements']['spearman']:.3f}, MAE={stats['all_elements']['mae']:.3f} eV")
    print(f"  Groups 3-11 (d-block): n={stats['groups_3_11']['n']:3d}, Spearman={stats['groups_3_11']['spearman']:.3f}, MAE={stats['groups_3_11']['mae']:.3f} eV")
    print(f"  Groups 6-10 (d-block): n={stats['groups_6_10']['n']:3d}, Spearman={stats['groups_6_10']['spearman']:.3f}, MAE={stats['groups_6_10']['mae']:.3f} eV")

    return stats


if __name__ == "__main__":
    main()