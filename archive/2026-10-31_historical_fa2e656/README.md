# Output from the first version

Please don't use these numbers. They come from commit `fa2e656` (July 30, 2026), which had bugs in the filters, the network's inputs and the statistics. [RESEARCH_CORRECTIONS.md](../../RESEARCH_CORRECTIONS.md) lists the bugs and has the corrected results.

I kept the files so the old and new versions can be compared. They are exact copies, and `SHA256SUMS` has their hashes.

| Path | Contents |
| --- | --- |
| `data/` | Network inputs, targets and scaling values |
| `models/` | The old network and its test scores |
| `results/` | Results of the batch, recovery and single runs, and the old statistics |
| `figures/` | The five original figures, as PNG and PDF |
| `source_fa2e656.tar.gz` | The code at that commit |
| `README_at_fa2e656.md` | The README at that commit |
