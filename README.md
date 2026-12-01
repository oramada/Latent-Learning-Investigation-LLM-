# Latent Learning Investigation

![A stack of paper cards, a small wired model, and a tabletop maze](docs/images/latent-understanding-banner.png)

Welcome! This is the research repository for *Latent Transfer in Synthetic Devices Under Rewording*. You can read the paper, explore the experiments behind its figures, or download the trained models and reproduce the reported results.

[Read the paper (PDF)](paper/latent-transfer-under-rewording.pdf) · [Browse the experiments](docs/study-index.md) · [Download the results](https://github.com/oramada/Latent-Learning-Investigation-LLM-/releases/tag/research-results-v2) · [Get the model weights](https://huggingface.co/SunsetOnCordoba/latent-understanding-investigation)

## What the paper asks

**Can a model reuse what it learned before a task was specified when the same device or goal is described in new words?**

We change a connection to alter a device’s true output, then reword the description while preserving that output. This lets us test whether the model still responds to the change in wiring. Separate device and maze experiments vary the observations available before a goal is revealed, then test the same frozen state with different ways of asking the query.

## Explore the results

| If you’re interested in… | Start here |
| --- | --- |
| How rewording changes device execution | [Original frozen device study](results/original-frozen-device-v1/run_summary.md) |
| What prior observations make possible in devices and mazes | [Twin-world study](results/frozen-learner-neurips-v1/run_summary.md) |
| How the experiments developed | [Latent learning program](results/latent-learning-program-v1/run_summary.md) |

In the original study, six frozen faded-trace models solved both members of every one of 160 held-out pairs with familiar wording. Strict pair accuracy averaged **1.68%** across eight rewordings authored by four separate AI runs. Re-rendering verified graphs in familiar wording restored 100% accuracy. The hidden-state intervention failed its development check, leaving the cause of the wording failure unresolved.

## Reproduce the work

- [Study index](docs/study-index.md) links to the study protocols, saved predictions, manifests, release ZIPs, and storage locations.
- [Experiment and replay guide](docs/reproduction.md) explains the repository’s code and how to run it. Each study’s summary links to its own replay instructions.
- [Hugging Face checkpoint revision](https://huggingface.co/SunsetOnCordoba/latent-understanding-investigation/tree/a3fbf6dd36dedf1a178b28101fc4b5e7d4a60e4f) contains the 24 original device checkpoints and their fixed vocabulary. The [twin-world results ZIP](https://github.com/oramada/Latent-Learning-Investigation-LLM-/releases/download/research-results-v2/frozen-learner-neurips-results.zip) includes the 12 twin-world confirmation checkpoints.

## License

The project’s software and associated documentation are available under the [MIT License](LICENSE). Third-party material is subject to its applicable terms and notices.
