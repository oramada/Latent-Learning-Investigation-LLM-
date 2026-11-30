# Research orders and results

This bundle contains the project source, manuscript, proof orders, saved result files, and archived datasets used for the final studies. Start with the entries below. The full `results/` tree preserves the underlying records, including raw predictions, manifests, run ledgers, training logs, and paper-ready tables where available.

| Order or study | Start here | Supporting records |
| --- | --- | --- |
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

Model weights are stored separately from the results. The included ledgers preserve checkpoint identities and hashes.
