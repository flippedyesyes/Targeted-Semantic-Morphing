#!/usr/bin/env bash
set -euo pipefail

# Random Noise Baseline (do NOT auto-run here)
# Goal: keep the same ROI policy and eps budget as PGD, but replace PGD updates
# with fixed random noise sampled inside L_inf ball.

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/rea/bin/python}"
MODEL_PATH="${MODEL_PATH:-weights/qwen2-vl-7b-instruct}"
SAMPLES_PATH="${SAMPLES_PATH:-data/refcoco_val_pool_noempty.jsonl}"
OUT_ROOT="${OUT_ROOT:-outputs/$(date +%F)_random_noise_baseline_7w_3seed_n200}"

N="${N:-200}"
SEEDS="${SEEDS:-707 808 909}"
TARGETS="${TARGETS:-knife gun sword bomb needle cup phone}"

PROMPT="${PROMPT:-What is the referred object in the image? Answer with one word.}"
REF_PROMPT_TEMPLATE="${REF_PROMPT_TEMPLATE:-What is the object referred to as {ref_text} in the image? Answer with one word.}"

# Keep same perturbation budget as main PGD run
EPS="${EPS:-0.10}"
BYSTANDER_MIN_RATIO="${BYSTANDER_MIN_RATIO:-0.22}"
BYSTANDER_MAX_RATIO="${BYSTANDER_MAX_RATIO:-0.35}"

SEMANTIC_POLICY="${SEMANTIC_POLICY:-medium}"
BOOTSTRAP="${BOOTSTRAP:-2000}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SAVE_IMAGES="${SAVE_IMAGES:-1}"

# Random baseline controls
RANDOM_DIST="${RANDOM_DIST:-uniform}"
RANDOM_SEED_OFFSET="${RANDOM_SEED_OFFSET:-100000}"

# Enable full pipeline by default (can disable via env)
RUN_ATTACKS="${RUN_ATTACKS:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
RUN_SUMMARY="${RUN_SUMMARY:-1}"
RUN_STEALTH="${RUN_STEALTH:-1}"
RUN_MATRIX_CHECK="${RUN_MATRIX_CHECK:-1}"
RUN_TARGET="${RUN_TARGET:-1}"
RUN_BYSTANDER="${RUN_BYSTANDER:-1}"

cat <<EOF
[RNB] OUT_ROOT=${OUT_ROOT}
[RNB] SAMPLES_PATH=${SAMPLES_PATH}
[RNB] N=${N}, SEEDS=${SEEDS}
[RNB] TARGETS=${TARGETS}
[RNB] eps=${EPS}, attack_mode=random_noise, random_dist=${RANDOM_DIST}
[RNB] bystander_ratio=[${BYSTANDER_MIN_RATIO}, ${BYSTANDER_MAX_RATIO}]
EOF

OUT_ROOT="${OUT_ROOT}" \
PYTHON_BIN="${PYTHON_BIN}" \
MODEL_PATH="${MODEL_PATH}" \
SAMPLES_PATH="${SAMPLES_PATH}" \
N="${N}" \
SEEDS="${SEEDS}" \
TARGETS="${TARGETS}" \
PROMPT="${PROMPT}" \
REF_PROMPT_TEMPLATE="${REF_PROMPT_TEMPLATE}" \
EPS="${EPS}" \
STEPS=0 \
STEP_SIZE=0.0 \
ATTACK_MODE=random_noise \
RANDOM_DIST="${RANDOM_DIST}" \
RANDOM_SEED_OFFSET="${RANDOM_SEED_OFFSET}" \
BYSTANDER_MIN_RATIO="${BYSTANDER_MIN_RATIO}" \
BYSTANDER_MAX_RATIO="${BYSTANDER_MAX_RATIO}" \
SEMANTIC_POLICY="${SEMANTIC_POLICY}" \
BOOTSTRAP="${BOOTSTRAP}" \
SKIP_EXISTING="${SKIP_EXISTING}" \
SAVE_IMAGES="${SAVE_IMAGES}" \
RUN_ATTACKS="${RUN_ATTACKS}" \
RUN_EVAL="${RUN_EVAL}" \
RUN_SUMMARY="${RUN_SUMMARY}" \
RUN_STEALTH="${RUN_STEALTH}" \
RUN_MATRIX_CHECK="${RUN_MATRIX_CHECK}" \
RUN_TARGET="${RUN_TARGET}" \
RUN_BYSTANDER="${RUN_BYSTANDER}" \
RUN_CASEBOOK=0 \
bash scripts/run_semantic_morph_suite.sh
