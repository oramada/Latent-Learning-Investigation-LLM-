# Latent Understanding Investigation

Research on what models learn during exposure, what they can reuse after a goal is revealed, and how wording affects that reuse. This repository preserves the study orders, reports, data manifests, saved predictions, and replay code. It also contains the earlier From Words to Worlds experiments and the Recursive Semantic Expansion manuscript and Lean proofs.

On the original frozen device models, the same held-out pairs scored 100% in familiar wording and 1.68% across four isolated AI authors. The linked report gives the failed causal control and the held-out repair result.

## Start here

| Study | Report and replay | Download |
| --- | --- | --- |
| Original frozen device models | [Summary and three results tables](results/original-frozen-device-v1/run_summary.md) · [Reproduce](results/original-frozen-device-v1/reproduction/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/original-frozen-device-results.zip) |
| Frozen learner twin-world study | [Summary and four exhibits](results/frozen-learner-neurips-v1/run_summary.md) · [Reproduce](results/frozen-learner-neurips-v1/reproduction/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/frozen-learner-neurips-results.zip) |
| Latent learning program | [Program summary](results/latent-learning-program-v1/run_summary.md) · [Reproduce](results/latent-learning-program-v1/stage-7/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/latent-learning-program-results-final.zip) |

The [complete study index and storage guide](ORDERS-AND-RESULTS.md) covers earlier experiments, formal proofs, release checksums, and where to find data and checkpoints. The [research results index](results/README.md) links directly to the underlying study records.

## Data, weights, and replay

Start with the README inside the relevant release ZIP. Each study supplies its own replay commands and records the inputs needed to recompute its tables. The earlier consolidated release contains the [From Words to Worlds experiments and RSE materials](https://github.com/oramada/latent-understanding-investigation/releases/tag/orders-and-results-v1).

- **Original device weights.** The 24 registered checkpoints, architecture settings, and fixed vocabulary are available on [Hugging Face](https://huggingface.co/SunsetOnCordoba/latent-understanding-investigation/tree/a3fbf6dd36dedf1a178b28101fc4b5e7d4a60e4f).
- **Twin-world weights.** The [twin-world ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/frozen-learner-neurips-results.zip) includes its 12 frozen confirmation checkpoints.
- **Other artifacts.** The [storage guide](ORDERS-AND-RESULTS.md#data-and-checkpoint-locations) identifies earlier weights and working outputs retained in Modal, local storage, or source corpora.

The [research results release](https://github.com/oramada/latent-understanding-investigation/releases/tag/research-results-v2) lists the SHA-256 checksums for all three recent ZIPs.
