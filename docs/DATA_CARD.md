# Ammonia Catalyst Discovery — Data Card (v0.3)

**Dataset:** OC20 IS2RE per-adsorbate trajectories (six adsorbates: N, N₂, NH, NH₂, NH₃, H)  
**Schema:** `screening-v4-hb-unrelaxed-2026-11`  
**Prepared:** 2026-11-30  

---

## 1. Sources

| Adsorbate | Archive ID | Size as listed in OC20 docs (unit unverified) | Actual H archive size (bytes) | MD5 |
|-----------|------------|-----------------------------------|-------------------------------|-----|
| N₂ | 69 | 1.5 | | cc668fecf679b6edaac8fd8fb9cdd404 |
| NH₂ | 71 | 1.6 | | c7f383b50faa6244e265c9611466cb8f |
| NH₃ | 72 | 1.9 | | 2b355741f9300445703270e0e4b8c01c |
| NH | 74 | 1.4 | | 7979b9e7ab557d6979b33e352486f0ef |
| N | 77 | 1.1 | | bfb6e03d4a687987ff68976f0793cc46 |
| H | 1 | 0.85 | 890,265,852 | 3697f04faf04251a23da8b88a78209f7 |

**Mapping file:** `data/oc20_metadata/oc20_data_mapping.pkl`  
**Mapping MD5:** `6b5d485019861f6e7efca38338375b61` (matches official)

All archives downloaded from: `https://dl.fbaipublicfiles.com/opencatalystproject/data/per_adsorbate_is2res/{archive_id}.tar`

---

## 2. Label Definition

**Target:** `official_adsorption_energy_eV`

**Formula:** `official_adsorption_energy_eV = energy_final_eV − reference_energy`

- `energy_final_eV`: Final total energy of the relaxed slab+adsorbate system (from trajectory)
- `reference_energy`: Reference energy from the corresponding `system.txt` file in each archive; the file provides `system_id,reference_energy` pairs (observed file format)
- The label is available only when `official_adsorption_energy_available == True` (58,387 / 58,387 rows in the joined table)

---

## 3. Splits and Counts per Adsorbate

| Adsorbate | train | val_is | val_oos_ads | val_oos_ads_bulk | val_oos_bulk | **Total** |
|-----------|-------|--------|-------------|------------------|--------------|-----------|
| H | 11,590 | 609 | 0 | 0 | 630 | **12,829** |
| N | 10,950 | 574 | 0 | 0 | 599 | **12,123** |
| N₂ | 5,592 | 302 | 0 | 0 | 317 | **6,211** |
| NH | 9,485 | 469 | 0 | 0 | 484 | **10,438** |
| NH₂ | 0 | 0 | 4,149 | 4,693 | 0 | **8,842** |
| NH₃ | 7,166 | 399 | 0 | 0 | 379 | **7,944** |
| **Total** | **44,783** | **2,353** | **4,149** | **4,693** | **2,409** | **58,387** |

**Split semantics (OC20 official): UNVERIFIED**
- `train` / `val_is` / `val_oos_bulk`: standard in-distribution / out-of-distribution bulk splits (unverified; `schema.OC20_UNVERIFIED` lists `split`)
- `val_oos_ads` / `val_oos_ads_bulk`: leave-adsorbate-out splits (NH₂ held out) (unverified)

---

## 4. Clean vs Non-Clean Rows per Adsorbate

| Adsorbate | Clean (anomaly=0) | Non-Clean (anomaly>0) | Total |
|-----------|-------------------|------------------------|-------|
| H | 12,349 | 480 | 12,829 |
| N | 11,561 | 562 | 12,123 |
| N₂ | 4,595 | 1,616 | 6,211 |
| NH | 10,101 | 337 | 10,438 |
| NH₂ | 8,226 | 616 | 8,842 |
| NH₃ | 5,725 | 2,219 | 7,944 |
| **Total** | **52,557** | **5,830** | **58,387** |

---

## 5. Anomaly Codes and Counts per Adsorbate

| Code | Meaning | H | N | N₂ | NH | NH₂ | NH₃ | Total |
|------|---------|---|---|----|----|-----|-----|-------|
| 0 | none | 12,349 | 11,561 | 4,595 | 10,101 | 8,226 | 5,725 | **52,557** |
| 1 | dissociated | 0 | 0 | 33 | 47 | 423 | 926 | **1,429** |
| 2 | desorbed | 3 | 0 | 1,428 | 0 | 5 | 983 | **2,419** |
| 3 | surface_reconstructed | 477 | 562 | 155 | 290 | 188 | 310 | **1,982** |
| 4 | incorrect_CHCOH_placement | 0 | 0 | 0 | 0 | 0 | 0 | **0** |

**Anomaly overlap counts (from audit):**
- `negative_height`: 598 rows
- `positive_relaxation`: 7 rows
- `large_relaxation`: 8 rows

---

## 6. Label Ranges per Adsorbate (official_adsorption_energy_eV)

Ranges below are over **all rows including anomalous ones**.

| Adsorbate | Min (eV) | P01 (eV) | Median (eV) | P99 (eV) | Max (eV) | Outside [−15, 10] |
|-----------|----------|----------|-------------|----------|----------|-------------------|
| H | −9.969 | −2.378 | −0.132 | 1.970 | 4.712 | 0 |
| N | −8.196 | −3.407 | 0.481 | 5.149 | 8.310 | 0 |
| N₂ | −9.578 | −3.744 | −0.273 | 2.402 | 9.779 | 0 |
| NH | −9.869 | −3.353 | −0.285 | 3.148 | 5.782 | 0 |
| NH₂ | −9.828 | −3.450 | −0.997 | 1.833 | 7.164 | 0 |
| NH₃ | −9.258 | −4.060 | −1.441 | 0.711 | 5.999 | 0 |

All values lie within the [−15, 10] eV reference window.

**H clean rows only (anomaly=0):** min −9.681 eV, median −0.131 eV, max 4.076 eV, 12,349 rows; 41 rows below −4 eV, 18 rows above +3 eV.

---

## 7. H* Specifics

- **Archive 1** (H) contains **12,829 trajectories** — this matches the row count in the joined table for H.
- **Mapping entries vs. archive trajectories (observed counts; cause not established):**
  - H: 17,631 mapping entries vs 12,829 trajectories
  - N: 16,826 vs 12,123
  - N₂: 13,746 vs 6,211
  - NH: 15,503 vs 10,438
  - NH₃: 14,631 vs 7,944
  - NH₂: 25,229 vs 8,842

---

## 8. Join Provenance

- **Joined parquet:** `results/v03/oc20_adsorbates_official_join.parquet` (58,387 rows, 47 columns)
- **Joined CSV:** `results/v03/oc20_adsorbates_official_join.csv`
- **Join key:** `system_id` (the audit normalizes the `system_id` column; see `norm_id` in `scripts/audit_oc20_assets.py`)
- **Join integrity (from `results/v03/oc20_asset_audit.json`):** 58,387 raw rows → 58,387 joined rows; 0 mapping-missing, 0 reference duplicate rows, 0 reference conflict keys

---

## 9. TODO / Cannot Source from Current Files

- [ ] Per-adsorbate trajectory counts in each archive vs. global mapping list (quantify the "fewer trajectories" gap)
- [ ] Reference energy computation details (OC20 `system.txt` format and gas-phase reference states)
- [ ] Split assignment algorithm (how OC20 assigned train/val_is/val_oos_bulk/val_oos_ads/val_oos_ads_bulk)
- [ ] Anomaly detection heuristics (how codes 1–4 were derived from trajectory data)
- [ ] Millers indices distribution per adsorbate
- [ ] Bulk chemical system diversity (number of unique `bulk_chemsys` per adsorbate)

---

**Provenance note:** `results/adsorbates/H.csv` has 12,829 rows, matched one-to-one by `system_id` to the members of `data/oc20_h/1.tar` (MD5 `3697f04faf04251a23da8b88a78209f7`), and H `system.txt` was extracted to `data/oc20_is2res/trajectories/H/1/` for the audit join.

*Generated from `results/v03/oc20_asset_audit.json`, `results/v03/oc20_adsorbates_official_join.parquet`, and `src/ammonia_ai/adsorbates.py` on 2026-11-30.*