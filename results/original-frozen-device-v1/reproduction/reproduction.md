# Reproduction

Run these commands from the checkout root or the root of the unpacked results archive.

```bash
python3 -m research.original_frozen_preflight report
python3 -m research.original_frozen_verify
uv run --no-project --python 3.12 --with scipy python -m research.original_frozen_report
uv run --no-project --python 3.12 --with scipy python -m research.original_frozen_results
```

The first command recomputes the pinned 25M E and C replay. The verifier checks disjoint rendered configurations, tokenizer limits, ordered semantics, output references, intervention controls, the new worker source hashes, and the separate FP32 logit export for the secondary cohorts. The last two commands replay all three tables and their case and seed intervals. The assay archive contains both the original and modified-prompt logits for the primary cohort.

The archived earlier checkpoint weights remain in their pinned Modal volume. Use the original checkpoint SHA-256 and ancestor protocol in `pinned_sources.json` and `confirmation/protocol.json` to authenticate the weights. The worker resolves paths with the original checkpoint locator. The same original tokenizer and FP32 scorer determine the behavioral reference. The independent assay exports unnormalized digit logits and agrees with that scorer. The code commit and every file digest are in `manifest.json`. The original combined study remains pinned to commit `6ede652e7a7f30aeea06ddc1bf1101a2a6a45456`.

| Record | Location |
| --- | --- |
| Verbatim order | `COMPUTE-ORDER.md` |
| Author history, tokenizer contract and families | `authors/` |
| Exact graph, prompt and alignment manifests | `panels/` |
| Pinned replay and checkpoint hashes | `integrity/`, `pinned_sources.json` |
| Initial development assay, including its wider raw input baseline | `development-preliminary/` |
| Width-matched development assay and gate | `development/` |
| Joint author/repair lock and scores for 24 checkpoints | `confirmation/` |
| Independent raw digit logits for the secondary cohorts | `confirmation/logits/` |
| Statistical outputs, compute and failure ledgers | `metrics/` |
| Scorer diff | `reproduction/scorer-worker.diff` |

The preliminary assay used an input-only hash space wider than the residual. It was rerun on development at matched width with equivalent exemplar lookup and the final lock uses that rerun. An initial deployment reused a stale source snapshot for four jobs. Those jobs stopped at the hash check and performed no inference. The retry used a fresh deployment name. Both stages are represented in the saved receipts and compute ledger. No final case, family, or seed was excluded.

On the tested pair clusters, t intervals can exceed the algebraic outcome bounds for individual near-ceiling contrasts. The tables retain the registered intervals without clipping. Claims concern the eight fixed renderings and their four isolated AI authors.

Replay the supplemental diagnostic and its compute rows with `uv run --no-project --python 3.12 --with scipy python -m research.original_frozen_extraction_report`. Its separate lock records the triggered graph-extraction branch. A first supplemental image failed its source hash preflight. The retry handled a constant training field explicitly and produced all six receipts. Some optimization runs reached the preset iteration limit. The extraction report shows the number of exact graphs within the fit label support separately.
