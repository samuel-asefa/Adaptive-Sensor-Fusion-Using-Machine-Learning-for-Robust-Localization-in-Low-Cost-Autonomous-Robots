# Historical artifacts (superseded)

This folder preserves the outputs of the original implementation at commit
`fa2e656` (2026-07-30, Samuel Asefa) before the 2026-10-31 computational
correction. They were copied byte-for-byte from the committed files;
`SHA256SUMS` lists their hashes and `source_fa2e656.tar.gz` is a `git archive`
snapshot of the original source and entry points.

These numbers are **not valid results**. The original filters compared an
incremental encoder displacement with an absolute-position projection,
predicted ultrasonic range from the coordinate origin while the simulator
reported nearest-wall distance, and used inconsistent training and inference
features. See `RESEARCH_CORRECTIONS.md` at the repository root for the full
list of defects and the corrected results.

| Path | Content |
| --- | --- |
| `data/` | Original normalized feature matrix, targets, and normalization statistics |
| `models/` | Original checkpoint (final-epoch weights, not the best-validation weights) and test metrics |
| `results/` | Original batch, recovery, statistics, and single-trial JSON outputs |
| `figures/` | Original five figures (PNG and PDF) |
| `README_at_fa2e656.md` | README as committed at `fa2e656` |
