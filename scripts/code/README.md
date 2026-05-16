# Key Experiment Code Snapshot

This folder stores the key scripts required to reproduce the paper's main line and supporting evidence.

## 1) Main Matrix Pipeline
- `scripts/run_semantic_morph_suite.sh`
- `scripts/attack_loop.py`
- `scripts/eval_semantic_morph.py`
- `scripts/postprocess_semantic_morph_suite.sh`
- `scripts/check_semantic_morph_matrix.py`

## 2) Evidence Strengthening
- `scripts/eval_clean_correct_flip.py`
- `scripts/run_random_noise_baseline.sh`
- `scripts/eval_stealth_metrics.py`
- `scripts/export_casebook.py`
- `scripts/eval_failure_taxonomy.py`

## 3) Supplementary Robustness
- `scripts/run_budget_curve_suite.sh`
- `scripts/summarize_budget_curve.py`
- `scripts/run_prompt_robustness_suite.sh`
- `scripts/summarize_prompt_robustness.py`

## 4) Data Preparation / Health Filter
- `scripts/prep_refcoco.py`
- `scripts/filter_samples_by_image_health.py`
- `scripts/prep_refclef_from_parquet.py`
- `scripts/prep_flickr30k_entities.py`

## 5) Model Hook Files Used by Attack Pipeline
- `scripts/qwen_hook.py`
- `scripts/llava_hook.py`

All files are copied from the project `scripts/` directory at snapshot time.
