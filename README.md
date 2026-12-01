# Latent Transfer in Synthetic Devices Under Rewording

Omar Ramadan

[Paper (PDF)](paper/latent-transfer-under-rewording.pdf) · [Reproduce the results](docs/paper-replay.md) · [Data and weights](#data-and-weights) · [Citation](#citation)

**Can a model reuse what it learned before a task was specified when the same device or goal is described in new words?** We test this by changing a device connection to alter its output, then rewording the device description while preserving that output. Separate device and maze experiments vary what a learner observes before the goal is revealed and how the later query is phrased.

![Figure 1 from the paper. A learner explores a maze before seeing the goal. With the same learned state, first-move accuracy is 100% with familiar wording, 45.96% under rewording, and 100% with verified query fields.](paper/figures/maze-goal-reveal.png)

*Figure 1. Goal-free maze exposure and first-move accuracy under different query formats.*

## Results

| Test | Result |
| --- | --- |
| Original frozen devices, same 160 rewiring pairs | Six 25M faded-trace checkpoints solve every pair with familiar wording. Strict pair accuracy averages **1.68%** across eight rewordings from four independent AI authoring runs. |
| Recovering and reusing the original device graph | Verified graphs rendered in familiar wording restore **100%** strict pair accuracy. The hidden-state edit fails its development check, leaving the cause of the wording failure unresolved. |
| Learned device and maze twin worlds | Under informative exposure, accuracy falls from **100%** to **53.07%** for device outputs and **45.96%** for maze first moves when the queries are reworded. Verified query fields restore **100%** with the same frozen states. |

## Quick start

With [uv](https://docs.astral.sh/uv/) installed, clone the repository and recompute the independent-author comparison from the saved predictions. This replay runs on CPU.

```sh
git clone https://github.com/oramada/latent-transfer-under-rewording.git
cd latent-transfer-under-rewording
uv run --no-project --python 3.12 --with scipy python -m research.original_frozen_report
```

The replay writes [the replication report](results/original-frozen-device-v1/table_1_independent_author_replication.md) and [its metrics](results/original-frozen-device-v1/metrics/). The [paper replay guide](docs/paper-replay.md) maps the other main-text figures and tables to their records and commands.

## Data and weights

| Artifact | Access |
| --- | --- |
| Original frozen device study | [Report](results/original-frozen-device-v1/run_summary.md) · [Predictions and replay ZIP](https://github.com/oramada/latent-transfer-under-rewording/releases/download/research-results-v2/original-frozen-device-results.zip) |
| Learned device and maze twin worlds | [Report](results/frozen-learner-neurips-v1/run_summary.md) · [Predictions and 12 checkpoints ZIP](https://github.com/oramada/latent-transfer-under-rewording/releases/download/research-results-v2/frozen-learner-neurips-results.zip) |
| 24 original synthetic-device checkpoints | [Pinned Hugging Face revision](https://huggingface.co/SunsetOnCordoba/latent-understanding-investigation/tree/a3fbf6dd36dedf1a178b28101fc4b5e7d4a60e4f), including the fixed vocabulary and architecture settings |
| Earlier diagnosis and maze experiments | [Program report](results/latent-learning-program-v1/run_summary.md) · [Program ZIP](https://github.com/oramada/latent-transfer-under-rewording/releases/download/research-results-v2/latent-learning-program-results-final.zip) |

The [study index](docs/study-index.md) covers the earlier work, release checksums, and where to find data and checkpoints.

## Code

| Path | Contents |
| --- | --- |
| [`paper/`](paper/) | Paper PDF and the maze figure displayed above |
| [`research/`](research/) | Panel generators, model workers, evaluators, and replay scripts |
| [`results/`](results/) | Saved predictions, protocols, run receipts, and study reports |
| [`configs/`](configs/) | Experiment settings |
| [`tests/`](tests/) | Python test suite |

## License

The software and associated documentation are available under the [MIT License](LICENSE). Third-party material is subject to its applicable terms and notices.

## Citation

```bibtex
@misc{ramadan2026latenttransfer,
  title  = {Latent Transfer in Synthetic Devices Under Rewording},
  author = {Ramadan, Omar},
  year   = {2026},
  url    = {https://github.com/oramada/latent-transfer-under-rewording}
}
```
