# Stage II-A held-out results

The registered run completed all 126 neural checkpoints and all 105 target-by-block-by-predictor audits and behavioral tests. The archive verifier checked every checkpoint and error-audit manifest and replayed 1,720,320 paired behavioral trials. The exact zero-label gaps ranged from −18.94 to +18.95 percentage points across the seven layout pairs.

| Predictor family | Direction certified | Practical equivalence certified | Abstained |
| --- | ---: | ---: | ---: |
| Exact posterior | 33 | 39 | 21 |
| Fitted finite class | 33 | 39 | 21 |
| Brier Transformer | 1 | 0 | 92 |
| Brier and next-token Transformer | 0 | 0 | 93 |
| Brier, next-token and JEPA-style Transformer | 0 | 0 | 93 |

The table uses the registered statistical intervals over 93 budget-by-block comparisons per family. The independent accuracy interval confirmed every statistically certified direction. No independent accuracy interval was disjoint from its certificate. The sole neural certificate was the zero-label Brier one in local-layout block 1. Its interval was [+0.71, +25.77] points and the independent observed advantage was +14.06 points, with a simultaneous interval of [+10.45, +17.67]. The three learned families abstained on the other 278 comparisons. Some full-context runs showed large empirical gaps in opposite directions across objectives even though both layouts have exact ideal accuracy one. The finite-law ideal alone did not determine the trained policy's behavior.

Summed training time was 1.179 GPU-hours for the 126 checkpoints, excluding independent auditing and evaluation. Each learned family saw 283,852,800 public transcript tokens. The latent objective used another 99,532,800 EMA forward tokens. All per-block estimates, resource records, decision histories' hashes, and exact and statistical error budgets are in the verified archive. The compressed test traces and checkpoint binaries remain in the local run directory and can be regenerated with the registered commands. [Summary](summary.json) · [Full run ledger](run-ledger.json)

## Registered design

Seven layout pairs cover positive and reversed ideal gaps, an exact ideal tie, full-context saturation, a five-valued mixed-arity stress case, and two independently shuffled layout pairs. The three training blocks are independent. Each matched layout and objective cell uses a fresh initialization from its block seed and the same number of paired transcript inputs and supervised coordinate codes. The training horizon is fixed at 3,200 updates. No checkpoint or comparison is selected using audit or test outcomes.

The timestamped registration records the exact joint-law curves, family, schedule, runtime, and SHA-256 hashes of the design and execution code. [Registration](registration.json)

The independent audit and behavioral samples each use 16,384 paired libraries per target and block. All five predictor families and all 31 target-budget comparisons enter the 1,095-claim confidence family. Its 95% simultaneous Hoeffding radii are 3.49 percentage points for weighted squared posterior error, 1.75 for whole-summary mismatch, and 3.61 for the two-sided paired accuracy differences. A two-point equivalence verdict therefore needs a sufficiently tight certificate. The statistical zero-label interval can abstain at an exact tie even when observed posterior error is zero. For the exact and finite reference families, a separately reported population certificate uses analytic error budgets.

The evaluator freezes predictor and error-audit hashes before generating behavioral samples. Direction and practical equivalence are independent interval properties. A verdict abstains when neither property is established. It records sample regret of the exact ideal choice as descriptive and reports whether the independent accuracy interval confirms or contradicts a directional certificate. Test traces contain public transcripts, categorical scores, the exact audit-only reference codes, nearest-code summaries, oracle histories, and the subsequent query and answer.

The archive verifier recomputes the ideal curves by independent subset inversion and checks the saved confidence bounds against the registered formulas. It also replays the recorded queries and decisions from the registered seeds and verifies the aggregate accuracy tables. Before the main results were available, the verifier confirmed all 31 registered paired budgets and replayed all 80 test pairs in a separate conformance run.

From the root, reproduce the registered run and verify its archive with a CUDA-enabled PyTorch interpreter:

```sh
python -m research.stage_ii_a_run register configs/stage-ii-a-heldout-v1.json artifacts/stage-ii-a-heldout-replay
python -m research.stage_ii_a_run execute configs/stage-ii-a-heldout-v1.json artifacts/stage-ii-a-heldout-replay
python -m research.stage_ii_a_report artifacts/stage-ii-a-heldout-replay \
  artifacts/stage-ii-a-heldout-replay-archive --design configs/stage-ii-a-heldout-v1.json
```
