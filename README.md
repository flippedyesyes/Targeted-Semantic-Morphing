# GitHub Release Folder

This folder is a clean staging area for the materials intended for GitHub.

Suggested structure:

- `docs/`: paper-facing documentation
- `figures/`: released figures
- `tables/`: released tables or CSV summaries
- `scripts/`: cleaned scripts for reproduction
- `data/`: small public metadata only; do not put large/private data here
- `manuscript/`: optional paper draft or supplementary text

Recommended workflow:

1. Copy only public and reproducible materials into this folder.
2. Remove absolute paths, local machine settings, and private notes.
3. Rewrite file names into short ASCII names when possible.
4. Add a top-level project README before publishing.

For this project, the first public collection target is:

- code
- manuscript PDF
- figures

A helper script is included:

```powershell
powershell -ExecutionPolicy Bypass -File .\github_release\collect_release.ps1
```
