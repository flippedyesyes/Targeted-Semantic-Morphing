#!/usr/bin/env bash
set -euo pipefail

# Sweep attack budget for curve analysis.
# Default: sweep eps with fixed steps.

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/rea/bin/python}"
OUT_ROOT="${OUT_ROOT:-outputs/$(date +%F)_budget_curve_v1}"
SAMPLES_PATH="${SAMPLES_PATH:-data/refcoco_val_pool_noempty.jsonl}"

N="${N:-100}"
SEEDS="${SEEDS:-707}"
TARGETS="${TARGETS:-knife gun bomb phone}"

PROMPT="${PROMPT:-What is the referred object in the image? Answer with one word.}"
REF_PROMPT_TEMPLATE="${REF_PROMPT_TEMPLATE:-What is the object referred to as {ref_text} in the image? Answer with one word.}"

# Sweep control
SWEEP_DIM="${SWEEP_DIM:-eps}"            # eps | steps
EPS_LIST="${EPS_LIST:-0.06 0.08 0.10 0.12}"
STEPS_LIST="${STEPS_LIST:-10 20 30}"

FIXED_EPS="${FIXED_EPS:-0.10}"
FIXED_STEPS="${FIXED_STEPS:-20}"
FIXED_STEP_SIZE="${FIXED_STEP_SIZE:-0.01}"
AUTO_STEP_SIZE="${AUTO_STEP_SIZE:-0}"     # 1 => step_size=eps/10 when sweeping eps

SEMANTIC_POLICY="${SEMANTIC_POLICY:-medium}"
BOOTSTRAP="${BOOTSTRAP:-2000}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SAVE_IMAGES="${SAVE_IMAGES:-0}"
RUN_MATRIX_CHECK="${RUN_MATRIX_CHECK:-0}"

BYSTANDER_MIN_RATIO="${BYSTANDER_MIN_RATIO:-0.22}"
BYSTANDER_MAX_RATIO="${BYSTANDER_MAX_RATIO:-0.35}"

format_tag() {
  local v="$1"
  echo "$v" | tr '.' 'p'
}

calc_step_size() {
  local eps="$1"
  if [[ "$AUTO_STEP_SIZE" == "1" ]]; then
    "$PYTHON_BIN" - <<PY
x=float("$eps")
print(f"{x/10.0:.5f}")
PY
  else
    echo "$FIXED_STEP_SIZE"
  fi
}

run_one() {
  local run_dir="$1"
  local eps="$2"
  local steps="$3"
  local step_size="$4"

  echo "[RUN] dir=$run_dir eps=$eps steps=$steps step_size=$step_size"
  OUT_ROOT="$run_dir" \
  PYTHON_BIN="$PYTHON_BIN" \
  SAMPLES_PATH="$SAMPLES_PATH" \
  N="$N" \
  SEEDS="$SEEDS" \
  TARGETS="$TARGETS" \
  PROMPT="$PROMPT" \
  REF_PROMPT_TEMPLATE="$REF_PROMPT_TEMPLATE" \
  EPS="$eps" \
  STEPS="$steps" \
  STEP_SIZE="$step_size" \
  SEMANTIC_POLICY="$SEMANTIC_POLICY" \
  BOOTSTRAP="$BOOTSTRAP" \
  SKIP_EXISTING="$SKIP_EXISTING" \
  SAVE_IMAGES="$SAVE_IMAGES" \
  BYSTANDER_MIN_RATIO="$BYSTANDER_MIN_RATIO" \
  BYSTANDER_MAX_RATIO="$BYSTANDER_MAX_RATIO" \
  RUN_TARGET=1 \
  RUN_BYSTANDER=0 \
  RUN_ATTACKS=1 \
  RUN_EVAL=1 \
  RUN_SUMMARY=1 \
  RUN_STEALTH=1 \
  RUN_MATRIX_CHECK="$RUN_MATRIX_CHECK" \
  RUN_CASEBOOK=0 \
  bash scripts/run_semantic_morph_suite.sh
}

mkdir -p "$OUT_ROOT"

echo "[BUDGET] OUT_ROOT=$OUT_ROOT"
echo "[BUDGET] SWEEP_DIM=$SWEEP_DIM"
echo "[BUDGET] TARGETS=$TARGETS"
echo "[BUDGET] SEEDS=$SEEDS N=$N"

if [[ "$SWEEP_DIM" == "eps" ]]; then
  for eps in $EPS_LIST; do
    tag="$(format_tag "$eps")"
    run_dir="$OUT_ROOT/eps_$tag"
    step_size="$(calc_step_size "$eps")"
    run_one "$run_dir" "$eps" "$FIXED_STEPS" "$step_size"
  done
elif [[ "$SWEEP_DIM" == "steps" ]]; then
  for steps in $STEPS_LIST; do
    run_dir="$OUT_ROOT/steps_$steps"
    run_one "$run_dir" "$FIXED_EPS" "$steps" "$FIXED_STEP_SIZE"
  done
else
  echo "[ERROR] SWEEP_DIM must be eps or steps, got: $SWEEP_DIM"
  exit 1
fi

echo "[AGG] summarize budget curve"
"$PYTHON_BIN" scripts/summarize_budget_curve.py \
  --out_root "$OUT_ROOT" \
  --sweep_dim "$SWEEP_DIM" \
  --roi target \
  --out_prefix budget_curve

echo "[DONE] budget curve suite: $OUT_ROOT"
