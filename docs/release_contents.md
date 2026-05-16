# Suggested Public Release Contents

This release folder currently targets three public asset groups:

1. `scripts/code/`
   - Source code from `results/code`

2. `figures/pictures/`
   - Paper figures and image assets from `pictures`

3. `manuscript/`
   - Compiled paper PDF such as `draft.pdf` or `main.pdf`

## Recommended checks before publishing

- Remove machine-specific absolute paths
- Remove temporary outputs and cached files
- Confirm no private data is included
- Confirm that the PDF is the intended final public version

## One-step collection

Run:

```powershell
powershell -ExecutionPolicy Bypass -File .\github_release\collect_release.ps1
```

from the paper root directory.
