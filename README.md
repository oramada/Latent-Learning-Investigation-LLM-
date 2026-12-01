# Latent Understanding Investigation

Research on what models learn during exposure, what they can reuse after a goal is revealed, and how wording affects that reuse. This repository preserves the study orders, reports, data manifests, saved predictions, and replay code. It also contains the earlier From Words to Worlds experiments and the Recursive Semantic Expansion manuscript and Lean proofs.

## Start here

| Study | Report and replay | Download |
| --- | --- | --- |
| Original frozen device models | [Summary and three results tables](results/original-frozen-device-v1/run_summary.md) · [Reproduce](results/original-frozen-device-v1/reproduction/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/original-frozen-device-results.zip) |
| Frozen learner twin-world study | [Summary and four exhibits](results/frozen-learner-neurips-v1/run_summary.md) · [Reproduce](results/frozen-learner-neurips-v1/reproduction/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/frozen-learner-neurips-results.zip) |
| Latent learning program | [Program summary](results/latent-learning-program-v1/run_summary.md) · [Reproduce](results/latent-learning-program-v1/stage-7/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/latent-learning-program-results-final.zip) |

The [complete study index and storage guide](ORDERS-AND-RESULTS.md) covers earlier experiments, formal proofs, release checksums, and where to find data and checkpoints. The [research results index](results/README.md) links directly to the underlying study records.

## Replaying the results

Start with the README inside the relevant ZIP and use its study-specific replay instructions. The [research results release](https://github.com/oramada/latent-understanding-investigation/releases/tag/research-results-v2) packages the completed reports and reproducibility files. The [original orders and results release](https://github.com/oramada/latent-understanding-investigation/releases/tag/orders-and-results-v1) packages the earlier manuscript and empirical work.

Replaying saved predictions and rerunning model inference have different requirements. The twin-world study includes 12 confirmation checkpoints. Rescoring the earlier original backbones requires access to the pinned Modal volume. Some working artifacts were kept locally or in the original source corpus. The [storage guide](ORDERS-AND-RESULTS.md#data-and-checkpoint-locations) records these boundaries.
