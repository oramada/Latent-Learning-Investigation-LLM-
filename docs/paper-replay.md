# Reproduce the paper

The [paper](../paper/latent-transfer-under-rewording.pdf) links to the registered protocols, checkpoint receipts, and results on which it is based. This guide maps the main-text exhibits to their saved inputs. Run commands from the repository root or the root of the corresponding research ZIP.

| Paper exhibit | Saved records |
| --- | --- |
| Figure 1 and Table 5. Learned twin worlds and maze first moves | [Evidence and interface exhibit](../results/frozen-learner-neurips-v1/exhibits/02-evidence-and-interface.md), [per-case records](../results/frozen-learner-neurips-v1/confirmation-assay/predictions/), [twin-world replay](../results/frozen-learner-neurips-v1/reproduction/reproduction.md) |
| Figure 2 and Tables 1–2. Execution accuracy and responses to rewiring | [Historical crossed panel](../results/final-crossed-test-v1/results.json), [ordered-trace continuity results](../results/frozen-learner-neurips-v1/stage-0/run_summary.md), [independent-author metrics](../results/original-frozen-device-v1/metrics/independent_author_replication.csv), [per-item scores](../results/original-frozen-device-v1/confirmation/runs/) |
| Table 3. Execution using recovered rules | [Matched one-shot evaluation](../results/one-shot-device-rules-v1/README.md), [paired predictions](../results/one-shot-device-rules-v1/predictions.jsonl) |
| Figure 3. Learned rewrite effects by wording family | [Held-out repair metrics](../results/original-frozen-device-v1/metrics/heldout_repair.csv), [scoring and replay instructions](../results/original-frozen-device-v1/reproduction/reproduction.md) |
| Table 4. Late diagnosis with frozen device models | [Crossed diagnosis results](../results/latent-learning-program-v1/stage-2-final/run_summary.md), [readout replay](../results/latent-learning-program-v1/stage-2-final/reproduction/README.md) |
| Section 4.6. Explicit-map control for the first trajectory after goal reveal | [Maze results](../results/latent-learning-program-v1/stage-4/run_summary.md), [primary panel](../results/latent-learning-program-v1/stage-4/primary/run_summary.md), [program replay](../results/latent-learning-program-v1/stage-7/reproduction.md) |

## Replay saved predictions on CPU

```sh
uv run --no-project --python 3.12 --with scipy python -m research.original_frozen_report
uv run --no-project --python 3.12 --with scipy python -m research.original_frozen_results
uv run --no-project --python 3.12 --with scipy --with pyarrow==19.0.1 python -m research.frozen_twin_report
```

These commands regenerate the current device and twin-world tables from the saved outputs. See the linked study instructions for data validation, supplemental analyses, exact fit and inference settings, and artifact hashes. The [experiment reproduction guide](reproduction.md) documents earlier model-building workflows.

The [pinned original checkpoints](https://huggingface.co/SunsetOnCordoba/latent-understanding-investigation/tree/a3fbf6dd36dedf1a178b28101fc4b5e7d4a60e4f) and the [twin-world release](https://github.com/oramada/latent-transfer-under-rewording/releases/download/research-results-v2/frozen-learner-neurips-results.zip) supply weights for rescoring. For historical artifacts and remotely stored outputs, see the [data and checkpoint locations](study-index.md#data-and-checkpoint-locations).
