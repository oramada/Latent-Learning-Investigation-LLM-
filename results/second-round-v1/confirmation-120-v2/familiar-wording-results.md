# Familiar-wording replay

This exploratory analysis reused the frozen checkpoints, held-out wiring graphs and diagnosis cases. Only the scored prompts were rendered in the familiar bench or worksheet wording. The registered comparison used held-out wording.

| Environment and scale | Endpoint | Restatements | Faded traces | Paired gain and 95% seed interval |
| --- | --- | ---: | ---: | ---: |
| authored-text/25m | Composition | 38.80% | 49.43% | +10.62 [+2.10, +19.15] points |
| authored-text/25m | Diagnosis | 37.93% | 46.44% | +8.51 [-1.04, +18.05] points |
| authored-text/100m | Composition | 29.79% | 15.78% | -14.01 [-28.20, +0.18] points |
| authored-text/100m | Diagnosis | 20.66% | 8.94% | -11.72 [-26.42, +2.99] points |
| synthetic/25m | Composition | 63.18% | 100.00% | +36.82 [+16.38, +57.27] points |
| synthetic/25m | Diagnosis | 69.62% | 100.00% | +30.38 [+12.80, +47.96] points |
| synthetic/100m | Composition | 6.98% | 68.39% | +61.41 [+15.15, +107.66] points |
| synthetic/100m | Diagnosis | 5.30% | 68.14% | +62.85 [+15.45, +110.24] points |

[Exploratory results](familiar-wording-results.json) · [Evaluation ledger](familiar-wording-ledger.json)

## Exploratory intervention

Eligible 100M synthetic checkpoints used the same layer and site fixed on development. Each count is the number of transitions to the simulator’s predicted counterfactual output.

| Checkpoint | Eligible cases | Changed-value donor | Same-value donor | Irrelevant-node control |
| --- | ---: | ---: | ---: | ---: |
| E-439727 | 266 | 134 | 0 | 0 |
| E-806951 | 224 | 0 | 0 | 0 |
| E-945334 | 266 | 266 | 0 | 0 |
| E-943994 | 266 | 194 | 0 | 0 |

[Exploratory intervention ledger](familiar-intervention-ledger.json)
