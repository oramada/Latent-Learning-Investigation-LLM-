# Research orders and results

This bundle contains the project source, manuscript, proof orders, saved result files, and archived datasets used for the final studies. Start with the entries below. The full `results/` tree preserves the underlying records, including raw predictions, manifests, run ledgers, training logs, and paper-ready tables where available.

| Order or study | Start here | Supporting records |
| --- | --- | --- |
| Original frozen device models | [Report and three results tables](results/original-frozen-device-v1/run_summary.md) | [Verbatim order](results/original-frozen-device-v1/COMPUTE-ORDER.md), [Manifest](results/original-frozen-device-v1/manifest.json), [Replay](results/original-frozen-device-v1/reproduction/reproduction.md) |
| Frozen learner twin-world study | [Report and four exhibits](results/frozen-learner-neurips-v1/run_summary.md) | [Verbatim order](results/frozen-learner-neurips-v1/COMPUTE-ORDER.md), [Manifest](results/frozen-learner-neurips-v1/manifest.json), [Replay](results/frozen-learner-neurips-v1/reproduction/reproduction.md) |
| Latent learning program | [Program summary](results/latent-learning-program-v1/run_summary.md) | [Verbatim order](results/latent-learning-program-v1/COMPUTE-ORDER.md), [Release manifest](results/latent-learning-program-v1/release_manifest.json), [Replay](results/latent-learning-program-v1/stage-7/reproduction.md) |
| RSE formal proof orders | [Proof summary](RSE_Lean_Proof_Summary.md) | [Order I](RSE_Lean_Proof_Order.md), [Order II](RSE_Lean_Proof_Order_II_General_Theory.md), [Order III](RSE_Lean_Proof_Order_III_Predictive_Organization.md), [Lean source](lean/) |
| RSE empirical work | [Research record](RESEARCH.md) | [Results index](results/README.md), [Manuscript](main.tex) |
| Stage II-A | [Development](results/stage-ii-a-development-v1/README.md), [Held-out results](results/stage-ii-a-heldout-v1/README.md) | [Stage II-A held-out ledger](results/stage-ii-a-heldout-v1/run-ledger.json) |
| Stage II-B | [Development and companion evaluations](results/stage-ii-b-development-v1/README.md), [Upstream results](results/stage-ii-b-upstream-v1/README.md) | [Stage II-B result files](results/stage-ii-b-development-v1/), [Upstream records](results/stage-ii-b-upstream-v1/) |
| From Words to Worlds, first round | [Matched device-rule report](results/one-shot-device-rules-v1/README.md) | [Locked protocol](results/one-shot-device-rules-v1/protocol.json), [Predictions](results/one-shot-device-rules-v1/predictions.jsonl) |
| From Words to Worlds, second round | [Verbatim order and full results](results/second-round-v1/FROM-WORDS-TO-WORLDS-ORDER-AND-RESULTS.md) | [120-run ledger](results/second-round-v1/confirmation-120-v2/run-ledger.json), [Registered and exploratory scores](results/second-round-v1/confirmation-120-v2/), [Exact training and evaluation archives](artifacts/second-round-v1/candidate-confirmation/) |
| Final crossed wiring and wording order | [Four-cell results and locked contrasts](results/final-crossed-test-v1/README.md) | [Protocol](results/final-crossed-test-v1/protocol.json), [Per-seed results](results/final-crossed-test-v1/results.json), [Raw predictions](results/final-crossed-test-v1/runs/), [Run ledger](results/final-crossed-test-v1/run-ledger.json) |

For the final crossed test, use the archived [development inputs](artifacts/second-round-v1/wiring-revision-inputs/) and the locked confirmation archives to rebuild the panel. Replay the saved predictions with the command below.

```sh
uv run --no-project --with scipy python -m research.final_crossed_report results/final-crossed-test-v1
```

## Releases

The [research results release](https://github.com/oramada/Latent-Learning-Investigation-LLM-/releases/tag/research-results-v2) contains the three packaged studies above. Its release notes list their SHA-256 checksums. The [original orders and results release](https://github.com/oramada/Latent-Learning-Investigation-LLM-/releases/tag/orders-and-results-v1) contains the earlier consolidated bundle.

## Data and checkpoint locations

| Location | Contents |
| --- | --- |
| GitHub `results/` | Study reports, orders, protocols, manifests, saved cases and predictions, and run receipts where published. The two latest study directories include per-item outputs and replay entry points. |
| GitHub release ZIPs | Study handoffs with their replay inputs and code. The original frozen device ZIP includes per-item logits. The twin-world ZIP includes 12 frozen confirmation checkpoint files. |
| GitHub `artifacts/` | Tracked second-round [training and evaluation archives](artifacts/second-round-v1/candidate-confirmation/) and [development inputs](artifacts/second-round-v1/wiring-revision-inputs/). |
| Hugging Face | All 24 original frozen synthetic-device checkpoints used in the final original-model study, including architecture settings, exact SHA-256 receipts, and the original token vocabulary. Use the [pinned model revision](https://huggingface.co/SunsetOnCordoba/latent-understanding-investigation/tree/a3fbf6dd36dedf1a178b28101fc4b5e7d4a60e4f). |
| Modal | Other historical weights and training outputs, plus the original copies of the published device checkpoints. See the [checkpoint inventory](results/latent-learning-program-v1/checkpoint_access.json). |
| Local working storage and external source corpus | Additional generated corpora, intermediate outputs, and logs under the ignored local `artifacts/` directory. The rulemaking study records provenance IDs and source hashes for the original public corpus. See its [replay guide](results/latent-learning-program-v1/stage-7/reproduction.md). |

## Original device checkpoint downloads

The verified Hugging Face revision contains `25m/A`, `25m/C`, `25m/E`, and `100m/C`, each with six registered seeds. For example, download the original faded-trace checkpoint at seed 338151 with:

```sh
hf download SunsetOnCordoba/latent-understanding-investigation \
  checkpoints/25m/E/338151/model.pt \
  checkpoints/25m/E/338151/model-config.json \
  vocabulary.json checkpoint-manifest.json \
  --revision a3fbf6dd36dedf1a178b28101fc4b5e7d4a60e4f
```

The weights are PyTorch state dictionaries for the study's [custom decoder](research/model.py). The [original tokenizer](research/second_round_train.py) and the supplied vocabulary define the same token IDs. Saved-output replay uses the original [study instructions](results/original-frozen-device-v1/reproduction/reproduction.md). The registered Modal jobs documented there use the original volume layout.

The releases support replay of the reported tables from saved outputs. A full training rerun can also require the local working files, source corpora, or registered Modal assets identified by its study manifest.
