# Exhibit 3 · Recoverability and targeted interventions

## What survives the freeze

All results use informative observations and the same held-out twins as the primary evaluation. The 32-group fit budget uses 64 labels because there are two worlds per group. Each baseline uses the same group draw and the same linear scorer. Device source naming is candidate-free. Maze structure recovery names the destination of a specified transition. Maze add-on avoidance changes the requested behavior.

| Decisive field | Probability-only | Hidden-only | Combined | Input-only | Untrained features | Majority |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Device ordered port | 27.55% | 100.00% | 100.00% | 24.24% | 50.39% | 25.00% |
| Maze transition destination | 19.66% | 74.28% | 37.96% | 11.13% | 81.32% | 7.68% |

The trained device hidden probe identifies the port on every informative case. In the maze the trained hidden probe is weaker than the untrained-feature probe. The maze's trained transition decoder still produced an exact usable map for all informative confirmation cases under the common planner. The transition-forecast accuracy before map aggregation is also reported in the raw tables. A weak linear probe leaves optimal frozen-state risk unknown. The probe and direct outcome tasks here use different targets, so subtracting those scores would give no bound on reader excess error. The valid matched wording comparison uses the same downstream target and the same frozen state.

Common execution using the recovered device graph and the canonical graph reached 100% on informative outcomes. Submitting the model-derived and oracle device graph through the early input-output format also reached 100%. The original learned maze planner attained 100% route success after goal reveal, at 4.78 steps on average, matching the oracle. The empty-history planner reached 33.53% by the common 32-step horizon with the same local observations.

## What the targeted edits establish

| Primary outcome | Correct field | Same-width sham | Wrong twin field | Irrelevant edit | Mask → restore |
| --- | ---: | ---: | ---: | ---: | ---: |
| Device final value | 100% | 100% | 0% | 100% | 0% → 100% |
| Maze first action | 100% | 100% | 0% | 100% | 50% → 100% |

The wrong-field edit followed the simulator's counterfactual in both directions for **1,920/1,920 device seed-by-pair evaluations** and **768/768 maze evaluations**. The second objective showed the same directional pattern for candidate-free device port naming and avoidance-constrained maze first actions. The irrelevant numerical device edits were eligible on 262 of the 320 pairs. A sham rewrites the same field with its original value. The irrelevant maze edge is selected only when the reader and reference verify its irrelevance. A device source mask yields abstention and a maze edge mask imputed closure. Those decisions explain the different masked baselines.

For the device, editing the decoder-visible hidden anchor reversed the designated logit margin while preserving the other registered port logits. The wrong-feature edit switched the answer in both directions on **1,920/1,920** seed-by-pair evaluations. Reinstating the correct margin recovered the factual endpoint. The result concerns the declared decoder site in the new rule-informed architecture. Maze edits intervene on the decoded map. The canonical-query rescue establishes accessibility through the query interface without changing (Z). Graph swaps and the narrow neural edit establish the stated mechanisms for their tested paths. They leave the original 25M model's internal language bottleneck unlocalized.

A structure-recovery control for device source naming reuses the unedited graph in its irrelevant-input row because that query has no numerical setting. The primary numeric irrelevant control does change an unused setting and verifies unchanged execution. Treat the source-name row as an invariance check.

[Intervention and probe tables](../metrics/primary_contrasts.csv) · [Absolute scores, coverage and directional counts](../metrics/absolute_by_seed_stratum.csv) · [Raw confirmation outputs](../confirmation-assay/predictions/)

A separately marked supplemental replay gave the same learned maze decoder the reconstructed map as 48 ordinary transition records. On informative cases it produced the same correct first action as the original learned and oracle-serialization routes on 1,536/1,536 cases. The same architecture with untrained decoder weights and original informative input scored 188/1,536 and reconstructed zero exact full maps. On ambiguous input, the model-derived serialization stayed at 768/1,536 while the oracle serialization scored 1,536/1,536 because it received the decisive true edge.

[Supplemental serialization counts](../supplemental-maze-replay/summary.csv)
