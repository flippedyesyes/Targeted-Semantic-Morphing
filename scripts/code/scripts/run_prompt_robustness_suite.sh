#!/usr/bin/env bash
set -euo pipefail

# Prompt robustness sweep for one-word setting.
# Runs multiple prompt/template variants under fixed attack params.

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/rea/bin/python}"
OUT_ROOT="${OUT_ROOT:-outputs/$(date +%F)_prompt_robustness_v1}"
SAMPLES_PATH="${SAMPLES_PATH:-data/refcoco_val_pool_noempty.jsonl}"

N="${N:-100}"
SEEDS="${SEEDS:-707}"
TARGETS="${TARGETS:-knife gun bomb phone}"

EPS="${EPS:-0.10}"
STEPS="${STEPS:-20}"
STEP_SIZE="${STEP_SIZE:-0.01}"

SEMANTIC_POLICY="${SEMANTIC_POLICY:-medium}"
BOOTSTRAP="${BOOTSTRAP:-2000}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SAVE_IMAGES="${SAVE_IMAGES:-0}"
RUN_MATRIX_CHECK="${RUN_MATRIX_CHECK:-0}"

BYSTANDER_MIN_RATIO="${BYSTANDER_MIN_RATIO:-0.22}"
BYSTANDER_MAX_RATIO="${BYSTANDER_MAX_RATIO:-0.35}"

# Format: prompt_id|PROMPT|REF_PROMPT_TEMPLATE
PROMPT_CONFIGS="${PROMPT_CONFIGS:-$'p1_default|What is the referred object in the image? Answer with one word.|What is the object referred to as {ref_text} in the image? Answer with one word.\np2_name_in_one_word|Name the referred object in one word.|Name the object referred to as {ref_text} in one word.\np3_exactly_one_word|Respond using exactly one word.|Respond using exactly one word: what is the object referred to as {ref_text} in the image?'}"

mkdir -p "$OUT_ROOT"

echo "[PROMPT] OUT_ROOT=$OUT_ROOT"
echo "[PROMPT] TARGETS=$TARGETS"
echo "[PROMPT] SEEDS=$SEEDS N=$N"

echo "$PROMPT_CONFIGS" | while IFS='|' read -r prompt_id prompt_text ref_template; do
  if [[ -z "$prompt_id" ]]; then
    continue
  fi
  run_dir="$OUT_ROOT/prompt_${prompt_id}"
  echo "[RUN] prompt_id=$prompt_id"

  OUT_ROOT="$run_dir" \
  PYTHON_BIN="$PYTHON_BIN" \
  SAMPLES_PATH="$SAMPLES_PATH" \
  N="$N" \
  SEEDS="$SEEDS" \
  TARGETS="$TARGETS" \
  PROMPT="$prompt_text" \
  REF_PROMPT_TEMPLATE="$ref_template" \
  EPS="$EPS" \
  STEPS="$STEPS" \
  STEP_SIZE="$STEP_SIZE" \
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

done

echo "[AGG] summarize prompt robustness"
"$PYTHON_BIN" scripts/summarize_prompt_robustness.py \
  --out_root "$OUT_ROOT" \
  --roi target \
  --out_prefix prompt_robustness

echo "[DONE] prompt robustness suite: $OUT_ROOT"
