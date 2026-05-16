# Results CSV Index

This folder consolidates effective experiment CSV files for writing and reporting.

## Writing Docs

- `full_paper_blueprint_zh.md`: whole-paper writing blueprint across `Abstract / Introduction / Related Work / Method / Experiments / Analysis & Discussion / Conclusion / Appendix`.
- `full_paper_draft_zh.md`: main Chinese manuscript draft for actual prose writing before LaTeX conversion.
- `paper_handoff.md`: source-of-truth memo for research positioning, evidence boundaries, and claim discipline.
- `results_section_draft_zh.md`: experiments/results-only draft scaffold bound to concrete CSV files.
- `strategy.md`: experiment execution log and decision freeze record, not the paper narrative itself.

- `main_matrix/`: 7-word x 3-seed x n=200 main results and flip metrics.
- `controls/`: random-noise baseline and rho-calibration outputs.
- `supplement/`: PGD supplement, budget-curve, prompt-robustness.
- `stealth_and_casebook/`: stealth metrics and paper-ready comparison/casebook table.
- `failure_taxonomy/`: failure mode breakdown tables.

- `flickr30k_main_matrix/`: Flickr30k Entities 7-word x 3-seed x n=200 external-validation main matrix CSVs.
- `flickr30k_controls/`: Flickr30k rho-control (knife+cup) CSVs.
