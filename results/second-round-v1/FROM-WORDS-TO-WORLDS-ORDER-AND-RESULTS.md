# From Words to Worlds — second-round compute order and results

## Executive summary

The 120-run Modal H100 confirmation tested whether worked execution during pretraining improves unaided composition and transfers to diagnosis after the checkpoint is frozen. The registered synthetic 25M comparison gave **−0.78 percentage points** on strict rewiring pairs and **−0.35 points** on strict fitted diagnosis. Both study arms and the independently qualified positive controls scored near the floor under the joint wiring-and-wording holdout.

Changing only the wording restored both synthetic positive controls to **320/320** on the same held-out wiring pairs. The exploratory matched replay with familiar wording found gains on both strict endpoints at both synthetic scales. The authored-text results were mixed. The strongest supported claim concerns the tested faded-trace recipe, which included intermediate-value supervision, on unfamiliar synthetic wiring presented in familiar wording. The registered result concerns transfer across the combined shift.

## Historical first round

| Condition | Correct devices | Correct rewiring pairs |
| --- | ---: | ---: |
| Frozen decoder, unaided | 196/1,024 | 0/512 |
| Frozen decoder, recovered-rule prompt | 205/1,024 | 0/512 |
| Frozen decoder, inapplicable-rule prompt | 205/1,024 | 0/512 |
| Simulator, recovered rules | 1,024/1,024 | 512/512 |

The checkpoint returned all 200 trained rule entries and answered `2` on every device in both table-prompt conditions. The cause of the constant response remains open. [First-round report](../one-shot-device-rules-v1/README.md)

## Development and registration

- The original 20 paired development trainings finished. The shared-law authored-text follow-up selected arm E, faded worked traces. Across its two seeds, E gained 19.53 points in strict execution and 23.70 points in strict fitted diagnosis relative to A, restatements.
- Six synthetic development seed pairs under the value-focused objective gained 43.65 points in strict execution and 38.72 points in fitted diagnosis on average. All 12 checkpoints answered 200/200 one-step prompts. One restatement checkpoint answered 41/200 lookup-format prompts. The table recovered from its one-step answers solved every simulator rewiring and diagnosis case.
- The five-point interval-half-width calculation called for 5,600 trainings. The authorized study used 120 trainings across two environments, two scales, five arms, and six paired seeds. All 120 checkpoints were scored, all 24 five-arm blocks passed the exposure audit, and the held-out archives were staged after that audit.
- Each environment supplied 320 confirmation rewiring pairs, 64 matched diagnosis groups, and 300 depth-three devices. Composition used five FP32 legal outputs. Strict scores counted ties as incorrect. Fitted diagnosis averaged three draws of 32 fitting cases with regularization selected on disjoint validation data. Training-seed intervals used paired t intervals and case uncertainty used a whole-motif bootstrap.
- The primary contrast was E versus A at 25M in the synthetic environment. Practical margins were five points on both endpoints and ten points above the strongest diagnosis shortcut. The primary recall check used the one-step format with a 90% floor and a three-point equivalence margin. Separate lookup-format results are reported as a sensitivity check.

[Development and audit record](README.md) · [Locked confirmation protocol](confirmation-120-v2/protocol.json) · [Dataset manifests](confirmation-120-v2/manifests/)

## Registered confirmation results

The table reports faded traces minus restatements in percentage points, with 95% paired training-seed intervals.

| Environment | Scale | Strict execution gain | Strict fitted diagnosis gain |
| --- | --- | ---: | ---: |
| authored-text | 100m | +0.26 [-0.12, +0.64] | +0.00 [+0.00, +0.00] |
| authored-text | 25m | -0.05 [-0.53, +0.43] | +0.00 [+0.00, +0.00] |
| synthetic | 100m | +0.26 [-0.86, +1.39] | +0.26 [-0.97, +1.49] |
| synthetic | 25m | -0.78 [-1.95, +0.39] | -0.35 [-1.17, +0.48] |

On the primary comparison, restatements solved **27/1,920** pairs and faded traces solved **12/1,920**. Strict fitted diagnosis was **1.04%** and **0.69%**, respectively. Each checkpoint in the primary comparison answered all 200 one-step questions correctly. One restatement checkpoint scored 20% in the separate lookup format. The mean strict diagnosis advantage over the strongest registered shortcut was **0.69 points** for faded traces. The development-selected intervention required 25% strict composition accuracy. All 12 checkpoints in the registered intervention group fell below that threshold.

### All-arm secondary results

Rows average the six paired seeds. Rewiring and diagnosis require strict success on every case in a group. The deeper-device column reports per-device accuracy.

| Environment | Scale | Arm | Strict rewiring | Depth three | Strict zero-label diagnosis | Strict fitted diagnosis |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| authored-text | 100m | A | 0.26% | 33.33% | 0.00% | 0.00% |
| authored-text | 100m | B | 0.52% | 30.06% | 0.00% | 0.00% |
| authored-text | 100m | C | 0.42% | 32.44% | 0.00% | 0.00% |
| authored-text | 100m | D | 0.26% | 34.17% | 0.00% | 0.09% |
| authored-text | 100m | E | 0.52% | 32.11% | 0.00% | 0.00% |
| authored-text | 25m | A | 0.36% | 30.83% | 0.00% | 0.00% |
| authored-text | 25m | B | 0.26% | 31.22% | 0.00% | 0.00% |
| authored-text | 25m | C | 0.36% | 31.06% | 0.00% | 0.00% |
| authored-text | 25m | D | 0.47% | 33.00% | 0.00% | 0.09% |
| authored-text | 25m | E | 0.31% | 32.83% | 0.00% | 0.00% |
| synthetic | 100m | A | 1.25% | 19.61% | 1.04% | 0.78% |
| synthetic | 100m | B | 1.09% | 21.22% | 1.04% | 0.52% |
| synthetic | 100m | C | 1.30% | 18.89% | 1.56% | 1.82% |
| synthetic | 100m | D | 0.99% | 20.11% | 1.04% | 1.13% |
| synthetic | 100m | E | 1.51% | 19.11% | 1.56% | 1.04% |
| synthetic | 25m | A | 1.41% | 19.94% | 1.04% | 1.04% |
| synthetic | 25m | B | 1.04% | 19.17% | 1.56% | 1.04% |
| synthetic | 25m | C | 0.36% | 21.44% | 0.00% | 0.09% |
| synthetic | 25m | D | 0.94% | 20.28% | 0.78% | 0.95% |
| synthetic | 25m | E | 0.62% | 20.89% | 0.52% | 0.69% |

[Paired effects and motif intervals](confirmation-120-v2/paired-confirmation-results.json) · [All 120 cells](confirmation-120-v2/confirmation-cells.csv) · [Full secondary assays](confirmation-120-v2/secondary-assays.json)

## Held-out positive controls and wording crossover

The independently qualified positive checkpoints were evaluated with the locked scorer and readout. The exploratory crossover rerendered each fixed device using the alternate wording families. Its scores use the same frozen checkpoints and answer rule.

| Control | Development graphs, familiar wording | Development graphs, held-out wording | Held-out graphs, familiar wording | Held-out graphs, held-out wording |
| --- | ---: | ---: | ---: | ---: |
| authored-text-25m | 108/320 | 0/320 | 116/320 | 0/320 |
| synthetic-100m | 320/320 | 3/320 | 320/320 | 1/320 |
| synthetic-25m | 320/320 | 1/320 | 320/320 | 0/320 |

Entries count strict rewiring pairs. The audit also includes strict fitted diagnosis, one-step recall, and recovered-rule execution on the held-out panel.

[Verified assay results](confirmation-120-v2/heldout-assay-audit.json) · [Positive control ledger](confirmation-120-v2/heldout-control-ledger.json) · [Exploratory crossover ledger](confirmation-120-v2/wording-crossover-ledger.json)

## Exploratory matched familiar-wording results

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

[Exploratory results](confirmation-120-v2/familiar-wording-results.json) · [Evaluation ledger](confirmation-120-v2/familiar-wording-ledger.json)

### Exploratory intervention

Eligible 100M synthetic checkpoints used the same layer and site fixed on development. Each count is the number of transitions to the simulator’s predicted counterfactual output.

| Checkpoint | Eligible cases | Changed-value donor | Same-value donor | Irrelevant-node control |
| --- | ---: | ---: | ---: | ---: |
| E-439727 | 266 | 134 | 0 | 0 |
| E-806951 | 224 | 0 | 0 | 0 |
| E-945334 | 266 | 266 | 0 | 0 |
| E-943994 | 266 | 194 | 0 | 0 |

[Exploratory intervention ledger](confirmation-120-v2/familiar-intervention-ledger.json)

Across the four qualifying wider faded-trace checkpoints, the changed-value transplant moved **594/1,022** eligible predictions to the simulator's counterfactual output. Both controls yielded **0/1,022** switches. Three checkpoints showed shifts. One showed zero shifts. All four were selected by the same familiar-wording competence threshold.

## Compute, artifacts, and replay

The study took about **4 hours 7 minutes elapsed**. The 120 successful confirmation body runs used **11.83 H100-hours** of measured training, plus **0.15 H100-hours** for the 12 shared warmups. The timers exclude source packing, scheduling, interrupted attempts, artifact transfer, scoring, and intervention. The optional auxiliary factorial was outside the authorized 120-training matrix.

[Training compute by condition](confirmation-120-v2/training-compute.json) · [Modal run ledger](confirmation-120-v2/run-ledger.json) · [Matched exposure audit](confirmation-120-v2/matched-confirmation-exposure.json) · [Predictions and checkpoint receipts](confirmation-120-v2/runs/) · [Paper-ready paired table](confirmation-120-v2/paired-confirmation-table.tex) · [First-round and confirmation table](confirmation-120-v2/execution-diagnosis-table.tex)

Replay commands run from the repository root. The confirmation wrapper converts NumPy scalars for JSON export and uses the registered analysis.

```sh
uv run --no-project --with scipy python -m research.second_round_confirmation_replay results/second-round-v1/confirmation-120-v2
uv run --no-project --with scipy python -m research.second_round_confirmation_supplement results/second-round-v1/confirmation-120-v2
python3 -m research.second_round_confirmation_assay results/second-round-v1/confirmation-120-v2
uv run --no-project --with scipy python -m research.second_round_familiar_wording_report results/second-round-v1/confirmation-120-v2
```

---

## Appendix — verbatim second-round compute order

The complete original order follows. SHA-256 `215d04ee6e48f339779d8038a961dd062c7f4c9cc38c4f5b4664eb1b1cd63431`.

# From Words to Worlds — second-round compute order

**Run a confirmatory study of whether worked execution during pretraining improves unaided composition and transfers to diagnosis after the model is frozen.** Use the synthetic result to choose what to teach. Spell out the claim, build an evaluation that detects competence, and commit the large training budget after the development runs establish that the task is learnable.

## 1. Record the starting point and the claim

The first-round checkpoint returned all 200 trained rule entries. The simulator using those entries solved 512/512 fresh rewiring pairs. The checkpoint solved 0/512 pairs unaided, with the recovered table, and with an inapplicable table. Both table prompts elicited `2` on every device. This establishes that the recovered entries were sufficient for external execution and that the tested prompt did not enable the checkpoint to execute them. The cause of the constant response remains open. The first-round report is `rse-lean/results/one-shot-device-rules-v1/README.md`.

**Target claim.** At comparable recall of individual rules, pretraining on worked execution improves a model's ability to compose those rules on unfamiliar configurations. The same frozen model then uses that ability on a diagnosis task introduced after pretraining.

Treat this as a joint claim. Measure execution and diagnosis on the same checkpoints. Keep the existing `one-shot-device-rules-v1` files as a historical result. Use separate development and confirmation data in the second round.

## 2. Build and audit two environments

| Environment | Required construction | What to hold out |
| --- | --- | --- |
| **Synthetic devices** | Reuse the eight primitive rules over values 0–4. Generate trees or other explicitly executable device graphs. Give every arm the same primitive-rule entries. | Reserve entire wiring motifs for confirmation. Report a separate deeper-device test. |
| **Mechanisms described in text** | Pick systems with exact reference execution, such as gear trains or idealized circuits. Give every arm the necessary laws in the corpus. Use bounded arithmetic and specify rounding or use exact discrete outputs. | Reserve whole apparatus configurations and wording-template families. Keep necessary primitive laws available in training. |

For each environment, create the following datasets and verify them with the reference executor.

1. **Primitive recall.** Ask for single-operation outputs using the known lookup format. Also score one-step questions in the format used by the composition evaluation. This checks whether poor prompt decoding obscures competence. Label results on trained input pairs as recall.
2. **Rewiring pairs.** Hold leaf inputs and the inventory of rules fixed. Change one connection and require different correct final outputs. Canonicalize graph structures and block overlap at the declared motif level. Balance answer values so a constant predictor cannot appear useful. Use matched in-range pairs for the main test and report depth extrapolation separately.
3. **Matched diagnosis groups.** Construct near-identical cases with a fixed observed outcome, candidate descriptions, and candidate order within each group. Alter a connection so the correct cause changes. Counterbalance candidate positions across groups. Require exactly one cause that produces the observed outcome. Reserve disjoint groups for readout fitting, validation, and confirmation.

Create a manifest containing split, configuration ID, canonical motif ID, rewiring or diagnosis group ID, rule IDs, depth, template family, and reference outputs. Audit overlap before training. Record counts by family, depth, label, and group so test-set coverage is visible. Include no diagnosis prompts containing correct causes or derived traces from evaluation configurations in pretraining.

## 3. Freeze the evaluation interface

**Unaided composition.** Ask the model to predict the final output from the device description alone. Rank the fixed legal outputs from the model's likelihoods with an answer-scoring rule locked on development. Give no recovered table, intermediate values, execution trace, or simulator output at test time. The primary composition score is the fraction of matched pairs with both outputs correct. Also report per-device accuracy, one-step accuracy, and results by depth and motif.

**Zero-label diagnosis.** Construct the device that would result from each candidate change. Ask the frozen model to predict the output of each candidate configuration without showing it the observed outcome. Rank the candidates by the model's probability of the observed output. Use a fixed output vocabulary and score equal-likelihood cases as ties under a declared rule. The scorer applies the candidate change and compares predictions. The reference executor supplies labels and evaluates the reference control.

**Frozen-readout diagnosis.** Use a shared linear scorer over fixed candidate features derived from the model. Document the prompt, layer, token position or pooling, and normalization. Specify any output-probability features and how they enter the readout. Use **32 fitting cases per environment per readout** as the proposed primary budget, balanced across families. Tune regularization on a disjoint validation split with a fixed grid. Use the same labeled draws, validation data, and test groups across matched arms. Average repeated label draws within each checkpoint when estimating across-seed effects. Report accuracy on individual cases and strict success on every case of a matched group.

**Controls.** Run the reference executor as an upper bound, the recovered-rule executor as a sufficiency check, and the same frozen readout on a checkpoint with independently verified composition competence. Score candidate-only, wiring-hidden, and feature-only shortcuts. Document exactly which inputs each baseline sees. Fix strict tie scoring for the primary matched endpoint and publish tie counts. Report chance under the actual response protocol and show empirical constant-answer scores.

## 4. Prepare the five matched training arms

Share the source schedule, primitive-rule examples, device descriptions, and final-answer supervision. Use the same initialization and base sample order within each paired seed. Match original-source exposure, appended-token budgets, optimizer updates, and total loss-bearing tokens within each model scale. Verify these quantities after tokenization and packing. Use a common output format, and include answer-only composition examples in each arm's schedule.

| Arm | Appended training material | Scientific contrast |
| --- | --- | --- |
| **A. Restatements** | Restate facts already available in the device description, in a matched record format and length. | Main control for extra text and format. |
| **B. Linked operative rules** | Explicit laws and links to the components to which they apply. | Tests the contribution of making the applicable rules accessible. |
| **C. Ordered worked traces** | Correct operation, inputs, and intermediate value at each visited node, presented in execution order. Mix traced and answer-only examples at a fixed rate. | Tests exposure to worked composition. |
| **D. Reordered worked traces** | The exact same intermediate records as C, with node identifiers intact and order permuted. Keep source text and final-answer positions fixed. Verify that some prerequisite–dependent pairs actually switch order. | Isolates presentation order at matched information and training exposure. |
| **E. Faded worked traces** | Present traces more frequently early and shift toward answer-only examples later. Match C's total traced and answer-only encounters by example over the full run. | Tests whether gradually removing the scaffold helps unaided execution, at matched cumulative exposure. |

Export the data-generation configuration and an arm-by-arm audit of source tokens, annotation tokens, trace encounters, truncations, and per-stage schedules. Hold checkpoint selection and inference procedures constant across arms. Log differences in training cost even when the token counts match.

## 5. Run the development wave and qualify the evaluation

**Pilot matrix.** Run two environments × five arms × two paired seeds at the smaller scale, for **20 pilot trainings**. Use a separate budget for dense-trace positive controls. Profile training throughput and memory, and estimate the paired variation in the metrics that will decide the study.

Work through these checks in order:

1. Verify that the reference executor solves all scored composition and diagnosis cases. Investigate any ambiguity, mismatch, or accidental overlap.
2. Verify that a checkpoint trained with dense execution supervision can solve held-out rewiring pairs. If it fails, debug one-step parsing and scoring first, then test two-node devices before deeper graphs. Develop a competent regime using development data and record the attempted settings.
3. Run the independently competent checkpoint through the exact frozen-readout protocol. Check that the assay separates it from chance and the strongest shortcut. If composition is strong and the assay misses it, inspect the model-output interface, features, and candidate construction before scaling the study.
4. Choose C or E as the single primary trace recipe based on the development results. Favor a recipe that improves both endpoints over A. Document the choice and fix it before scoring confirmation. Keep the other trace and ordering comparisons in the experimental matrix.

## 6. Run the confirmation wave

**Proposed core matrix.** Two environments × two model sizes × five arms × six paired seeds gives **120 training runs**, in addition to the pilots and positive controls. Finalize model sizes, token budgets, seed count, and accelerator hours using measured pilot throughput and paired variability. Treat six seeds as a planning assumption. Tune the count to the precision needed for the prespecified effect sizes.

Before evaluating confirmation, freeze the following in a dated protocol:

- Dataset manifests and hashes, exact training configurations, seed list, checkpoints or checkpoint-selection rule, scripts, and scoring configuration.
- The primary trace recipe versus A, one primary model scale, two co-primary endpoints, and the confirmatory environment. Use synthetic devices for the primary claim and report the authored-text replication separately. Report both scales.
- The minimum meaningful gains and the required advantage over the shortcut. A concrete starting choice is a **5 percentage-point gain on each co-primary endpoint** and **10 points above the strongest prespecified shortcut on diagnosis**. Set these values using development information and scientific relevance. Report the estimates and intervals, and distinguish evidence of a positive effect from evidence that the effect is at least the chosen margin.
- The seed-level paired analysis and the method for uncertainty across cases. Treat independently initialized paired training runs as the units for training variability. Keep motifs and rewiring groups intact in case resampling. Report those uncertainty estimates separately or use a declared crossed analysis. Treat additional scales, depths, and label budgets as declared secondary comparisons.

Require both primary paired effects to have intervals excluding zero in the favorable direction, and require the estimates to meet the declared practical thresholds. Specify a minimum primitive-recall score and an equivalence tolerance before claiming comparable recall. Use the prespecified shortcut comparison for the absolute diagnosis hurdle. Keep the zero-label diagnosis score as a secondary measure of how much transfer is accessible before readout fitting.

For every arm and seed, save the checkpoint identifier, token and compute totals, item-level predictions, choice scores, ties, and run status. Recompute all reported metrics from saved outputs. Include failed runs and exclusions with reasons in the run ledger.

## 7. Follow up once competence is established

**Test internal use of intermediate values.** On checkpoints that clear the composition gate, choose an intermediate node and a donor or intervention value on development data. Use the simulator to predict the resulting final-output change. Fix the layer, site, and intervention procedure before confirmation. Compare interventions on relevant values with same-value and irrelevant-node controls. Report how often the model moves to the predicted counterfactual output.

**Test auxiliary prediction as a separate question.** If the core experiment yields competent checkpoints, run an optional **24-training** factorial at one scale in the authored-text environment. Cross restatements versus the selected trace recipe with standard training versus standard training plus the original withheld-representation objective, using six paired seeds. Match source exposure and report the objective's additional compute. Measure whether the auxiliary objective improves the same held-out endpoints in a setting with established competence. Keep its result separate from the primary trace effect.

The proposed training count is **140** for the pilot and core matrices, or **164** with the auxiliary factorial, plus positive-control runs. Recalculate the total after the pilot if the seed count changes.

## 8. Report the strongest claim the outcomes support

| Confirmatory outcome | Claim supported |
| --- | --- |
| Comparable primitive recall, stronger unaided composition, and stronger diagnosis in the same trace-trained checkpoints | Worked execution taught a capability that transferred to a diagnosis task introduced after pretraining in the tested environment. |
| Better composition, with diagnosis unchanged | Worked execution improved generalization across device configurations. Transfer through the tested diagnosis protocol remained limited. |
| Diagnosis improves at zero labels | The learned predictions support a later decision through a fixed probability-matching rule. Report separately what the fitted readout adds. |
| C beats D with identical records | Execution order contributed to the gain under this training schedule. |
| E beats C at matched cumulative trace exposure | The timing of scaffold removal contributed to the gain. |
| Traces improve neither endpoint and the positive control passes | The tested trace recipes had limited effects within a benchmark that detects competent execution. Report the size of effects the study can resolve. |

Ship the locked protocol, dataset manifests, run ledger, predictions, analysis scripts, and paper-ready tables. Put the same-endpoint first-round result alongside the second-round comparison. It shows why the target matters. **The win is a replicated improvement in execution and delayed diagnosis from a specific pretraining change.**
