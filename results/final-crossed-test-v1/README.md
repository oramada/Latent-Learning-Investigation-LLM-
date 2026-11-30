# Fresh crossed wiring and wording test

The test reused the saved A and E checkpoints. All exact device configurations were fresh. The same devices were scored under both wording families. Scores require both outputs in a pair.

| Environment and scale | Wiring | Wording | Restatements | Faded traces | E − A |
| --- | --- | --- | ---: | ---: | ---: |
| authored-text/25m | familiar | familiar | 39.79% | 47.86% | +8.07 pp |
| authored-text/25m | familiar | unfamiliar | 0.57% | 0.31% | -0.26 pp |
| authored-text/25m | unfamiliar | familiar | 40.26% | 46.93% | +6.67 pp |
| authored-text/25m | unfamiliar | unfamiliar | 0.52% | 0.21% | -0.31 pp |
| authored-text/100m | familiar | familiar | 28.91% | 19.06% | -9.84 pp |
| authored-text/100m | familiar | unfamiliar | 0.21% | 0.36% | +0.16 pp |
| authored-text/100m | unfamiliar | familiar | 29.06% | 17.97% | -11.09 pp |
| authored-text/100m | unfamiliar | unfamiliar | 0.31% | 0.42% | +0.10 pp |
| synthetic/25m | familiar | familiar | 62.55% | 100.00% | +37.45 pp |
| synthetic/25m | familiar | unfamiliar | 1.41% | 0.36% | -1.04 pp |
| synthetic/25m | unfamiliar | familiar | 62.66% | 100.00% | +37.34 pp |
| synthetic/25m | unfamiliar | unfamiliar | 1.35% | 0.68% | -0.68 pp |
| synthetic/100m | familiar | familiar | 6.88% | 68.07% | +61.20 pp |
| synthetic/100m | familiar | unfamiliar | 1.98% | 1.61% | -0.36 pp |
| synthetic/100m | unfamiliar | familiar | 6.51% | 67.60% | +61.09 pp |
| synthetic/100m | unfamiliar | unfamiliar | 2.19% | 1.41% | -0.78 pp |

## Locked contrasts

Effects in percentage points with 95% paired training-seed intervals. Each wiring stratum receives equal weight. Synthetic 25M is primary.

| Environment and scale | Familiar-wording gain | Change under unfamiliar wording |
| --- | ---: | ---: |
| authored-text/25m | +7.37 [-0.26, +15.00] | -7.66 [-15.35, +0.03] |
| authored-text/100m | -10.47 [-24.48, +3.54] | +10.60 [-3.39, +24.58] |
| synthetic/25m | +37.40 [+16.07, +58.73] | -38.26 [-60.75, -15.76] |
| synthetic/100m | +61.15 [+14.27, +108.02] | -61.72 [-108.52, -14.91] |

An independent parser recovered each source value, operation, and ordered connection from each prompt and reproduced the reference result. The checkpoint tokenizer round-tripped every scored prompt within its context window. The analysis uses existing checkpoints, with inference conditional on these test devices.

[Locked protocol](protocol.json) · [Per-seed effects and cell scores](results.json) · [Run ledger](run-ledger.json)
