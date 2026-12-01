#!/usr/bin/env bash
# v0.3 evaluation: protocol runs R0-R3 and final models, from the prebuilt model table.
# Protocol: reports/v0.3_protocol.md. Runs once each; no tuning, no seed changes.
# Input:  TABLE (default results/v03/oc20_adsorbates_features.parquet); its MD5 should equal
#         table_md5 in results/v03/model_manifest.json.
# Output: OUT (default results/v03_repro), NOT results/v03, so the frozen results are never overwritten.
# Not covered: raw OC20 download/extraction, audit, structure pass, table build (see docs/MODEL_CARD.md),
#              and R4 (pure-metal N*; scripts/m3_pure_metal_audit.py, then scripts/m3_stats_v03.py).
# Time: about 30 minutes on a laptop CPU. Environment: PYTHON (default python3).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
TABLE=${TABLE:-results/v03/oc20_adsorbates_features.parquet}
OUT=${OUT:-results/v03_repro}
mkdir -p "$OUT"

echo "table md5: $(md5sum "$TABLE" 2>/dev/null || md5 -q "$TABLE")"
echo "== R0 control: five adsorbates (v0.2 reproduction)"
$PY -u scripts/evaluate_screening.py --table "$TABLE" --adsorbates N,N2,NH,NH2,NH3 \
  --out "$OUT/eval_control_five.json" 2>&1 | tee "$OUT/eval_control_five.log"
echo "== R1 main: six adsorbates"
$PY -u scripts/evaluate_screening.py --table "$TABLE" --adsorbates N,N2,NH,NH2,NH3,H \
  --out "$OUT/eval_six.json" 2>&1 | tee "$OUT/eval_six.log"
echo "== R2 baselines (aborts if floor/model MAE differ from the R1 run above)"
$PY -u scripts/baselines_v03.py --table "$TABLE" --eval-json "$OUT/eval_six.json" \
  --out "$OUT/baselines.json" 2>&1 | tee "$OUT/baselines.log"
echo "== R2 (late, Amendment 3) leave-element-out baselines"
$PY -u scripts/baselines_loeo_v03.py --table "$TABLE" --eval-json "$OUT/eval_six.json" \
  --out "$OUT/baselines_loeo.json" 2>&1 | tee "$OUT/baselines_loeo.log"
echo "== R3 interval coverage (deployed code)"
$PY -u scripts/interval_coverage_v03.py --table "$TABLE" \
  --out "$OUT/interval_coverage.json" 2>&1 | tee "$OUT/interval_coverage.log"
echo "== final models"
$PY scripts/train_final.py --table "$TABLE" --out-dir "$OUT/models" 2>&1 | tee "$OUT/train_final.log"
echo "done: $OUT"
