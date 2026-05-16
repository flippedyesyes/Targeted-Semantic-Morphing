#!/usr/bin/env bash
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-${1:-}}"
if [[ -z "${OUT_ROOT}" ]]; then
  echo "Usage: OUT_ROOT=outputs/<run_dir> bash scripts/postprocess_semantic_morph_suite.sh"
  echo "   or: bash scripts/postprocess_semantic_morph_suite.sh outputs/<run_dir>"
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/rea/bin/python}"
SAMPLES_PATH="${SAMPLES_PATH:-data/refcoco_val_pool_noempty.jsonl}"
N="${N:-200}"
SEEDS="${SEEDS:-707 808 909}"
TARGETS="${TARGETS:-knife gun sword bomb needle cup phone}"
SEMANTIC_POLICY="${SEMANTIC_POLICY:-medium}"
BOOTSTRAP="${BOOTSTRAP:-2000}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

# toggles for postprocess stage only
RUN_EVAL="${RUN_EVAL:-1}"
RUN_SUMMARY="${RUN_SUMMARY:-1}"
RUN_STEALTH="${RUN_STEALTH:-1}"
RUN_MATRIX_CHECK="${RUN_MATRIX_CHECK:-1}"
STRICT="${STRICT:-0}"

cat <<EOF
[POST] OUT_ROOT=${OUT_ROOT}
[POST] SAMPLES_PATH=${SAMPLES_PATH}
[POST] N=${N}
[POST] SEEDS=${SEEDS}
[POST] TARGETS=${TARGETS}
[POST] SEMANTIC_POLICY=${SEMANTIC_POLICY}, BOOTSTRAP=${BOOTSTRAP}
[POST] toggles: RUN_EVAL=${RUN_EVAL}, RUN_SUMMARY=${RUN_SUMMARY}, RUN_STEALTH=${RUN_STEALTH}, RUN_MATRIX_CHECK=${RUN_MATRIX_CHECK}, STRICT=${STRICT}
EOF

OUT_ROOT="${OUT_ROOT}" \
SAMPLES_PATH="${SAMPLES_PATH}" \
N="${N}" \
SEEDS="${SEEDS}" \
TARGETS="${TARGETS}" \
SEMANTIC_POLICY="${SEMANTIC_POLICY}" \
BOOTSTRAP="${BOOTSTRAP}" \
SKIP_EXISTING="${SKIP_EXISTING}" \
RUN_ATTACKS=0 \
RUN_CASEBOOK=0 \
SAVE_IMAGES=0 \
RUN_EVAL="${RUN_EVAL}" \
RUN_SUMMARY="${RUN_SUMMARY}" \
RUN_STEALTH="${RUN_STEALTH}" \
RUN_MATRIX_CHECK="${RUN_MATRIX_CHECK}" \
bash scripts/run_semantic_morph_suite.sh

STATUS_JSON="${OUT_ROOT}/summary_matrix_status.json"
if [[ -f "${STATUS_JSON}" ]]; then
  "${PYTHON_BIN}" - <<PY
import json
p = "${STATUS_JSON}"
with open(p, "r", encoding="utf-8") as f:
    s = json.load(f)
print("\\n[STATUS]", p)
print(" complete_results:", s.get("complete_results"), f"({s.get('found_result_groups')}/{s.get('expected_result_groups')})")
print(" complete_eval   :", s.get("complete_eval"), f"({s.get('found_eval_groups')}/{s.get('expected_eval_groups')})")
print(" n_consistent    :", s.get("n_consistent"))
print(" summary_complete:", s.get("summary_complete"))
print(" stealth_complete:", s.get("stealth_complete"))
print(" missing_results :", len(s.get("missing_results", [])))
print(" missing_eval    :", len(s.get("missing_eval", [])))
PY
fi

if [[ "${STRICT}" == "1" ]]; then
  "${PYTHON_BIN}" scripts/check_semantic_morph_matrix.py \
    --out_root "${OUT_ROOT}" \
    --seeds "${SEEDS}" \
    --targets "${TARGETS}" \
    --expected_n "${N}" \
    --strict
fi

echo "[DONE] postprocess finished for ${OUT_ROOT}"
