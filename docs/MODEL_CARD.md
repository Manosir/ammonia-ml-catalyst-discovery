# Model card: Ammonia-AI screening-v4 (release v0.3.0)

Status: research prototype. Not validated against experiment or against any DFT outside OC20.
Every number below is copied from a committed file under `results/v03/` (source named in each
section). Evaluation followed `reports/v0.3_protocol.md`, frozen before any v0.3 result was seen.

## 1. What it does
Predicts the OC20 adsorption energy (eV) of N*, N2*, NH*, NH2*, NH3* and H* on a metal or
intermetallic slab, from the **unrelaxed** slab + adsorbate geometry (64 initial-frame features,
element-free). Intended use: ranking/triage of candidate surfaces *before* a DFT relaxation.

Model: scikit-learn `HistGradientBoostingRegressor`, untuned (200 iterations, lr 0.1), one
regressor trained on all adsorbates, seed 0. "Light" arm (55 features) is a robustness variant.
A separate classifier flags likely dissociation / desorption / surface change.

## 2. What it is not
- Not a catalyst ranking: there are no barriers, no kinetics, no microkinetic layer, no Gibbs corrections.
- Labels are OC20 RPBE, non-spin-polarized, near-0 K electronic energies on a legacy dataset.
  Fe/Co/Ni magnetism is not treated. OC20 N coverage is about 0.1 ML or lower versus 1/4 ML in
  the literature. Ru(0001) N* is -0.88 eV in OC20 versus -0.29 eV in the literature; unresolved.
- Not tested on any structure outside OC20, any other functional, or any experiment.
- The "unrelaxed geometry" is the OC20 initial placement. Features that depend on the relaxed
  frame (the legacy d-band site feature) are excluded from the contract.

## 3. Data
58,387 OC20 IS2RE rows (N, N2, NH, NH2, NH3, H); 52,557 "clean" rows (anomaly code 0), 4,419
chemical systems. Label = `energy_final - reference_energy`. Anomaly codes: dissociated,
desorbed, surface changed (post-DFT labels, unavailable at screening time). Models are trained
on clean rows; held-out evaluation uses all rows or clean rows as stated.
H rows: 12,829 (12,349 clean). H is reported separately and never pooled into the five-adsorbate figure.

## 4. Headline results (chemical-system grouped CV, 5 folds x 3 repeats, 1,000 group bootstraps)
Source: `results/v03/eval_six.log`, `results/v03/baselines.json`. MAE in eV, clean rows.

| adsorbate | floor A | periodic-position B | model D (95% CI) | skill 1 - D/A | Spearman (D) |
|---|---|---|---|---|---|
| N | 1.388 | 1.232 | 0.696 [0.677, 0.718] | 50% | 0.861 |
| N2 | 0.799 | 0.755 | 0.630 [0.607, 0.654] | 21% | 0.617 |
| NH | 1.111 | 0.940 | 0.594 [0.578, 0.613] | 47% | 0.839 |
| NH2 | 0.783 | 0.674 | 0.533 [0.515, 0.551] | 32% | 0.731 |
| NH3 | 0.388 | 0.380 | 0.349 [0.335, 0.365] | 10% | 0.493 |
| H | 0.526 | 0.480 | 0.409 [0.395, 0.426] | 22% | 0.608 |

A = per-adsorbate training mean. B = per-adsorbate OLS on mean group, mean period and their product
of the site atoms (a 3-feature baseline). Paired D - B (eV): N -0.536, N2 -0.125, NH -0.345,
NH2 -0.141, NH3 -0.031, H -0.070; every 95% CI excludes 0 (`baselines.json`).

Class-0 (intermetallic) surfaces are easier: e.g. N 0.593, NH 0.470, H 0.270 eV.
By OC20 class, pooled six-adsorbate clean MAE: class 0 0.422, class 1 0.531, class 2 0.751, class 3 1.037 (n = 814, CI [0.950, 1.125]).

### What this supports, and what it does not
- Supported (rule 1, met in both required settings): the model beats the 3-feature periodic-position baseline in grouped CV for all six adsorbates and in leave-element-out (section 6).
- The leave-element-out half of rule 1 was run late (protocol Amendment 3) and is reported in section 6.
- B is a weak baseline. A stronger one (ridge/OLS on all 64 features, composition kNN) was not run.
  Baseline C (d-band descriptor) is not available at screening time (protocol Amendment 1), so no comparison to a classic d-band model exists.
- NH3 is barely above a constant: 10% skill, Spearman 0.49. Treat NH3 predictions as nearly uninformative for ranking.
- N2 (21%, Spearman 0.62) and H (22%, 0.61) are moderate.

## 5. Official OC20 splits (train on split == train, clean rows)
Source: `eval_six.log`. MAE [95% CI] versus floor.

| adsorbate | val_is model / floor | val_oos_bulk model / floor |
|---|---|---|
| N | 0.717 / 1.408 | 0.712 / 1.370 |
| N2 | 0.606 / 0.798 | 0.612 / 0.794 |
| NH | 0.638 / 1.176 | 0.583 / 1.140 |
| NH3 | 0.355 / 0.402 | 0.318 / 0.365 |
| H | 0.397 / 0.537 | 0.378 / 0.498 |

val_oos_bulk (bulks not in training) is not worse than val_is, but CIs are wide (e.g. N [0.624, 0.833]).
NH2 does not appear in the official train split.

## 6. Unseen elements (true leave-element-out, 54 elements)
Mean over elements, clean rows (anomalous rows are never in the test set, so this is optimistic against a deployed mixture): model 0.594 [0.552, 0.647] versus floor 0.923; class 0: 0.454 versus 0.819.
Control (five adsorbates, no H): 0.636 versus 1.041. The two are not directly comparable: the H rows
change each element's test set and floor.
Elements where the model does **not** beat the floor (clean rows): Sr (0.721 vs 0.680), Na (0.977 vs 0.929).
Weak within-N ranking (Spearman on N*): C 0.291, Cl 0.312, N 0.349, Sr 0.400, Na 0.423, H 0.477.
Elements with no class-0 rows (S, Si, Se, Ge, P, As, Te, Sb, N, Cl, H, C) have no clean class-0 rows, so they appear only in the all-class figure.

Against baseline B (`results/v03/baselines_loeo.json`, same rows, 54 elements): B 0.819 [0.754, 0.895], model 0.594 [0.551, 0.646], paired D - B -0.225 [-0.273, -0.184]; the model beats B on 53 of 54 elements (the exception is Sr: B 0.685 vs model 0.721 eV). Class 0: D - B -0.275 [-0.358, -0.201] over 42 elements. CIs bootstrap over elements; test sets overlap. B is a 3-feature baseline; no stronger one was run.

## 7. Unseen adsorbate (NH2 held out, H excluded from training)
val_oos_ads: MAE 0.783 [0.756, 0.812] versus a constant of 0.835 (difference -0.052 [-0.089, -0.016]);
Spearman 0.734; slope of truth on prediction 0.659. Identical in the five- and six-adsorbate runs,
as expected. Interpretation: a small gain over a constant, with compressed predictions.

## 8. Did adding H help or hurt the other five? (rule 2)
Five-adsorbate pooled clean MAE: 0.578 [0.564, 0.593] without H (`eval_control_five.log`) versus 0.580 with
H in training (`baselines.json`). Per adsorbate, differences are 0.000 to 0.005 eV (N 0.694/0.696, N2 0.630/0.630,
NH 0.589/0.594, NH2 0.532/0.533, NH3 0.351/0.349) against CI half-widths of 0.015 to 0.025.
Verdict by the pre-declared rule: **no detectable change.** We make no claim that H helps or hurts.
Caveat: the two runs use different fold assignments and independent bootstraps.

## 9. Anomalous outcomes
The model is trained on clean rows and does badly on rows where DFT produced dissociation, desorption or
surface change (six-adsorbate run, point estimates): dissociated 1.067 eV (n = 1,429), surface changed 1.146
(n = 1,982), desorbed 0.445 (n = 2,419), versus 0.540 on clean rows. Pooled over all rows the MAE is about
0.570 (computed from the logged rounded values); a headline restricted to clean rows is optimistic for
anything that screens real candidates, because anomaly status is only known after DFT.
Anomaly classifier (all rows, AUC within adsorbate): desorbed N2 0.909, NH3 0.855; dissociated NH 0.921,
NH2 0.909, NH3 0.906 (N2 0.742, 33 positives); surface changed 0.84 to 0.89 (H 0.883). Average precision is
low for rare classes (0.02 to 0.28), so it is a triage signal, not a filter.

## 10. Uncertainty intervals
Deployed intervals are per-adsorbate split-conformal, fixed width (pred +/- q), nominal 90%. Coverage was
measured with the deployed code (`results/v03/interval_coverage.json`, `.log`; protocol rule 4: pass if
0.88 to 0.92 per adsorbate, all held-out rows).

Source: `results/v03/interval_coverage.log` (script commit fee80d2; group-bootstrap 95% CI).

| adsorbate | all rows (primary) | verdict | clean rows | mean width (eV) |
|---|---|---|---|---|
| N | 0.893 [0.884, 0.902] | pass | 0.903 | 3.10 |
| N2 | 0.906 [0.897, 0.914] | pass | 0.903 | 2.75 |
| NH | 0.893 [0.885, 0.902] | pass | 0.902 | 2.59 |
| NH2 | 0.886 [0.876, 0.896] | pass (near the 0.88 edge) | 0.901 | 2.29 |
| NH3 | 0.833 [0.822, 0.844] | **FAIL** | 0.901 | 1.48 |
| H | 0.889 [0.880, 0.898] | pass | 0.901 | 1.77 |

NH3 misses the threshold on all rows. On clean rows it covers 0.901, so the shortfall comes from the
dissociated, desorbed and surface-changed rows (24% of NH3 rows), where errors are larger than the
clean-trained calibration allows. Because anomaly status is unknown at screening time, all rows is the
relevant set (Amendment 2), and the NH3 interval should not be trusted at its nominal level.
The widths are large (1.5 to 3.1 eV for a 90% band) and fixed per adsorbate, so they do not narrow for easy cases.

Fixed-width intervals do not adapt to difficulty: wide intervals do not mean high error (v0.2 Spearman 0.23).

## 11. Pure-metal N* check (leave-one-pure-bulk-out)
Source: `results/v03/m3_stats.txt`, `results/v03/m3_metals.txt` (scripts `m3_stats_v03.py`, `m3_metals_v03.py`).
Each pure bulk is held out; alloys containing the metal stay in training, so this is not leave-one-metal-out.
Label = most stable N* site (minimum over clean rows within [-4, +5] eV); prediction = minimum predicted
value over the same bulk's rows (not window-filtered, a small asymmetry).

| set | n | Spearman | MAE (eV) |
|---|---|---|---|
| all elements | 48 | 0.922 | 0.695 |
| groups 3-11 (d-block) | 26 | 0.967 | 0.555 |
| groups 6-10 | 15 | 0.921 | 0.514 |

(v0.2 reported 0.956 and 0.595 for the 26 d-block metals; v0.3 is slightly better and is the figure to quote.)
Eight metals of interest (prediction minus label, eV): Fe +0.74, Co +0.90, Mo +0.41, Rh +0.42, Ru +0.48,
Ni +0.54, Pt +0.34, Os -0.30. Seven of eight are predicted too weakly bound, Fe and Co the most; Os is the
only over-bound one. The v0.2 claim of an Rh sign error does **not** hold in v0.3 (label -0.460, prediction
-0.046: correct sign, too weak). Labels are OC20's own, so agreement says nothing about the literature
(Ru(0001) in OC20 differs from the literature by about 0.6 eV). Several pure bulks have only 10 to 15 rows
(Mo 10, Os 11, Pt 12), and Fe and Ni MAEs are dominated by a few outlier labels (Fe 1.178 eV, 0.482 after trimming 5 rows).

## 12. Deviations and known defects in this repository
- Protocol Amendment 1 (baseline C unavailable) and Amendment 2 (primary coverage on all rows) were written before the results they govern.
- Baselines: an initial Claude-Code-written script had bugs (wrong folds, pooled model) and was replaced before any result was used.
- `results/v03/m3/n_only_metal_comparison.csv` is corrupt (Os atomic-N reference -6.02 eV, Rh NaN) and is not used anywhere.
- The applicability-domain code exists (`build_ad_model`, `save_ad_model`, `load_ad_model` in `uncertainty.py`), but no script or artifact reproduces the shipped AD model; its outputs are not part of this release.
- Mapping files list more adsorption entries than the archives contain (e.g. N 16,826 vs 12,123); the cause is not established.
- Tests were run locally in a clean clone of the release branch: 153 passed, 3 skipped (the skips need OC20 data that is not in the repository).

## 13. Reproduction
Pinned in the model manifest: schema `screening-v4-hb-unrelaxed-2026-11`, table MD5
`cbf25529f32c7f01cc60c4f6f196d125`, 58,387 rows, scikit-learn 1.9.0. Trained model files are attached to
the GitHub release, not stored in git.

A rerun on 2026-12-01 with `scripts/run_v03.sh` reproduced `eval_control_five.log`, `eval_six.log` and `baselines.log` exactly (apart from timings and the output path), and `interval_coverage.log` to four decimals. Not covered by the script: the data-building chain and the pure-metal check.
