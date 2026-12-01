# Latent Understanding Investigation

![A stack of paper cards, a small wired model, and a tabletop maze](docs/images/latent-understanding-banner.png)

Welcome! This repository brings together the paper *From Words to Worlds* and the experiments it motivated. If you’re new to the project, start with the research question below and pick the study that interests you.

## The paper’s objective

**Can changing how a model encounters information during pretraining help it use that information for a task revealed later?**

The paper tests whether making relationships implicit in text easier to encounter helps a frozen model with an unfamiliar diagnosis task. Its method, Recursive Semantic Expansion, appends related definitions in a controlled order. The follow-up studies use synthetic devices and mazes to ask how much the learner can infer from its observations and whether a change in wording affects what it can use.

[Read the manuscript source](main.tex) · [Explore the study index](ORDERS-AND-RESULTS.md) · [Download the results](https://github.com/oramada/latent-understanding-investigation/releases/tag/research-results-v2)

## Start here

| Study | Report and replay | Download |
| --- | --- | --- |
| Original frozen device models | [Summary and three results tables](results/original-frozen-device-v1/run_summary.md) · [Reproduce](results/original-frozen-device-v1/reproduction/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/original-frozen-device-results.zip) |
| Frozen learner twin-world study | [Summary and four exhibits](results/frozen-learner-neurips-v1/run_summary.md) · [Reproduce](results/frozen-learner-neurips-v1/reproduction/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/frozen-learner-neurips-results.zip) |
| Latent learning program | [Program summary](results/latent-learning-program-v1/run_summary.md) · [Reproduce](results/latent-learning-program-v1/stage-7/reproduction.md) | [Results ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/latent-learning-program-results-final.zip) |

The [complete study index and storage guide](ORDERS-AND-RESULTS.md) covers earlier experiments, formal proofs, release checksums, and where to find data and checkpoints. The [research results index](results/README.md) links directly to the underlying study records.

In the original frozen device study, strict execution accuracy fell from **100% to 1.68%** on the same held-out device pairs when they were reworded by four isolated AI authors. The report includes the failed causal control and the limits of the learned repair.

## Data, weights, and replay

Start with the README inside the relevant release ZIP. Each study supplies its own replay commands and records the inputs needed to recompute its tables. The earlier consolidated release contains the [From Words to Worlds experiments and RSE materials](https://github.com/oramada/latent-understanding-investigation/releases/tag/orders-and-results-v1).

- **Original device weights.** The 24 registered checkpoints, architecture settings, and fixed vocabulary are available on [Hugging Face](https://huggingface.co/SunsetOnCordoba/latent-understanding-investigation/tree/a3fbf6dd36dedf1a178b28101fc4b5e7d4a60e4f).
- **Twin-world weights.** The [twin-world ZIP](https://github.com/oramada/latent-understanding-investigation/releases/download/research-results-v2/frozen-learner-neurips-results.zip) includes its 12 frozen confirmation checkpoints.
- **Other artifacts.** The [storage guide](ORDERS-AND-RESULTS.md#data-and-checkpoint-locations) identifies earlier weights and working outputs retained in Modal, local storage, or source corpora.

The [research results release](https://github.com/oramada/latent-understanding-investigation/releases/tag/research-results-v2) lists the SHA-256 checksums for all three recent ZIPs.

## License

The project’s software and associated documentation are available under the [MIT License](LICENSE). Third-party material is subject to its applicable terms and notices.
