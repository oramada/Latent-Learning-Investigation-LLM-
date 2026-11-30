# Second-round worked-execution study

The joint claim concerns unaided composition at comparable primitive recall and transfer to a diagnosis objective introduced after pretraining. Both endpoints use the same frozen checkpoints. The [verbatim compute order](COMPUTE-ORDER.md) governs the study. The [first-round report](../one-shot-device-rules-v1/README.md) remains the historical same-endpoint result.

The 120-run confirmation is complete. The registered primary gains were −0.78 points for strict composition and −0.35 for fitted diagnosis. The study checkpoints and independent positive controls scored near the floor when both wiring motifs and wording families were held out. In an exploratory crossover, both synthetic positive controls solved all 320 new wiring pairs using familiar wording. The matched checkpoint replay under familiar wording found gains on both strict endpoints at both synthetic scales. The authored-text replay did not show that pattern consistently. [Paired confirmation results](confirmation-120-v2/README.md) · [Held-out assay audit](confirmation-120-v2/heldout-assay-audit.md) · [Exploratory matched replay](confirmation-120-v2/familiar-wording-results.md)

| First-round condition | Correct fresh rewiring pairs |
| --- | ---: |
| Simulator with recovered entries | 512/512 |
| Frozen decoder, unaided | 0/512 |
| Frozen decoder with recovered entries | 0/512 |
| Frozen decoder with inapplicable entries | 0/512 |

The decoder recovered all 200 rule entries and answered `2` on all devices in both table-prompt conditions. The source of the constant response remains unresolved. The second round tests whether training itself can improve unaided execution and support a later diagnosis task.

The development benchmark uses the original eight five-valued synthetic rules and a separate authored-text environment describing idealized five-level signal racks. The signal-rack operations are exact, with saturating arithmetic and floor rounding where specified. Both environments have 30,000 training devices, 200 known primitive input pairs, a balanced 320-pair development rewiring panel, and 64 matched diagnosis groups in each of the disjoint fitting, validation, and development-test splits. Each diagnosis group contains three cases that share the same observed output and ordered candidate changes and have three different correct causes. The reference audit verifies both the graph execution and the candidate outputs.

The declared canonical motif consists of depth and the ordered gate-rule sequence. Entire rule motifs are allocated by phase. Confirmation also uses apparatus configurations and authored wording families reserved from development and training. The confirmation inputs are kept out of the Modal development bundles. The separate deeper panel scores depth extrapolation.

The development protocol fixes the independently trained dense control, proposed pilot seeds, assay thresholds, fit budget, script hashes, and dataset identities. It uses strict pair and group success and counts a tie as incorrect. The frozen linear readout uses the last hidden state at the final prompt token, normalized to unit length, and the model probability assigned to the observed output. Candidate prompts carry the post-change device and omit the observed output. The fixed scorer uses that outcome after the model computes its distribution.

[Development protocol](development-protocol.json) · [Synthetic benchmark manifest](synthetic-benchmark-manifest.json) · [Authored-text benchmark manifest](authored-text-benchmark-manifest.json) · [Modal run ledger](development-ledger.json)

## Completed pilot wave

All 20 Modal H100 decoder trainings completed. The local replay verified item predictions and strict endpoints. In every paired environment-by-seed block, A–E share initial weights, source order, source and annotation counts, loss-bearing token counts, shared primitive encounters, and the number of optimizer updates. C, D, and E each exposed every training device to a trace twice. D reversed the records with node identities intact. E scheduled both traced encounters in the first two of four device epochs.

| Environment | Arm | Lookup recall | One-step recall | Both devices correct | Strict diagnosis |
| --- | --- | ---: | ---: | ---: | ---: |
| Synthetic | A | 100.00% | 73.00% | 0.16% | 0.00% |
| Synthetic | B | 100.00% | 59.25% | 0.31% | 0.00% |
| Synthetic | C | 100.00% | 63.00% | 0.00% | 0.00% |
| Synthetic | D | 97.25% | 49.75% | 0.00% | 0.00% |
| Synthetic | E | 100.00% | 64.75% | 0.00% | 0.00% |
| Authored text | A | 100.00% | 89.25% | 0.00% | 0.00% |
| Authored text | B | 100.00% | 87.75% | 0.00% | 0.00% |
| Authored text | C | 100.00% | 88.75% | 0.00% | 0.00% |
| Authored text | D | 100.00% | 88.75% | 0.00% | 0.00% |
| Authored text | E | 100.00% | 87.75% | 0.00% | 0.00% |

Rows average the two seeds. Strict diagnosis is also averaged over three 32-label readout draws within each checkpoint. The pilots used 0.134 summed H100 training hours, excluding data preparation and scoring.

Separate learned graph controls reached 320/320 rewiring pairs and 64/64 strict diagnosis groups in each environment. These controls learned all primitive transformations and used a graph-structured architecture that routed compositions internally from the description. They demonstrate assay sensitivity and are outside the matched decoder training comparison. The first two dense decoder recipes failed the three-operation composition gate. Neither C nor E showed an improvement on both strict outcomes in the paired decoder pilots. Confirmation stays gated on development qualification.

[Pilot specification](pilot-protocol.json) · [Verified exposure match](pilot-match-audit.json) · [Cell-level results and paired pilot estimates](development-results.json) · [Pilot table](pilot-tables.csv) · [Assay control specification](assay-control.json)

## Development controls with output-changing training pairs

The original split held out entire ordered rule sequences. The wiring revision preserves coverage of those sequences and reserves the unchanged ordered ports and root orientation of whole connection groups. It also keeps confirmation wording families out of training and development. Each scored rewiring pair changes a single registered port and requires different outputs. The reference executor solves both endpoints in all scored development panels. Uniform independent guesses give 20% device accuracy, 4% rewiring-pair accuracy, and 1/27 strict diagnosis-group accuracy for three three-choice cases. A constant answer scores 20% per device and zero on whole balanced rewiring pairs. A constant choice scores 1/3 per diagnosis case and zero on whole counterbalanced groups.

| Development panel | Environment | One-step recall | Both devices correct | Strict zero-label diagnosis | Strict fitted diagnosis |
| --- | --- | ---: | ---: | ---: | ---: |
| Two operations, held-out rule combinations | Synthetic | 97.0% | 4/240 | 0/48 | 0.0% |
| Two operations, held-out rule combinations | Authored text | 100.0% | 78/240 | 10/48 | 22.2% |
| Three operations, held-out wiring | Synthetic | 90.5% | 1/320 | 0/64 | 2.1% |
| Three operations, held-out wiring | Authored text | 100.0% | 107/320 | 24/64 | 35.9% |
| Two operations, held-out wiring | Synthetic | 55.0% | 1/320 | 0/64 | 0.5% |
| Two operations, held-out wiring, value-targeted loss | Synthetic | 98.5% | 2/320 | 0/64 | 0.5% |
| Two operations, held-out wiring, node-prefix value loss | Synthetic | 100.0% | 5/320 | 0/64 | 0.0% |
| Two operations, held-out wiring, named-source curriculum | Synthetic | 100.0% | 3/320 | 3/64 | 1.0% |
| Two operations, held-out wiring, internal child state | Synthetic | 100.0% | 13/320 | 2/64 | 2.6% |
| Two operations, held-out wiring, child-record fading | Synthetic | 100.0% | 3/320 | 2/64 | 0.0% |
| Two operations, held-out wiring, staged-teacher training | Synthetic | 100.0% | 9/320 | 1/64 | 0.0% |

The three-operation authored-text decoder passed all four development gates and cleared the strongest shortcut by 35.9 percentage points on strict fitted diagnosis. It completed 356/640 devices correctly. This checkpoint establishes that a decoder can learn the authored-text capability, including transfer through the fixed zero-label scorer. Its shared output-changing pair objective and trace exposure were evaluated as one positive-control recipe. The matched pilots estimate the effect of the annotation recipe with the shared pair objective held fixed.

The two-operation synthetic checkpoint performed poorly on both seen and unfamiliar devices. In full precision it solved 8/320 sampled training pairs and 2/320 held-out pairs. In BF16 it solved 1/320 in each panel, with 245 seen-device ties and 201 held-out-device ties. The full-precision score ranked the correct output over its paired foil on only 49.2% of devices in both panels. That failure appears during learning as well as on held-out wiring.

The value-targeted synthetic control warmed up on primitives and then applied a five-value loss to final answers and intermediate trace outputs. It correctly answered 198/200 lookup prompts and 197/200 one-step prompts. Its unaided composition score was 119/640 devices and 2/320 strict pairs. The simulator using the recovered entries solved 306/320 pairs and 57/64 strict diagnosis groups. This reproduces the first round’s gap between rule recovery and unaided execution with new wiring and a separately trained checkpoint.

The node-prefix control continued from that checkpoint for 10,000 H100 updates. It supervised the output of each node at the end of that node’s wiring sentence. The frozen evaluation used the usual device description and final-output prompt. The checkpoint recovered 200/200 primitive entries, then solved 124/640 devices, 5/320 strict pairs, and 0/64 strict diagnosis groups. Its recovered-rule executor solved all 320 pairs and 64 diagnosis groups. An audit also found all 56 ordered rule sequences and all 380 distinct node-position, rule, and input tuples from the two-operation development pairs in the training graphs. The held-out wiring itself remains disjoint.

[Rule-combination control scores](paired-control/) · [Wiring control scores](wiring-control/) · [Revision protocol](wiring-revision/protocol.json) · [Reference and overlap audit with coverage counts](wiring-revision/dataset-coverage.json) · [Seen-versus-held-out predictions](wiring-revision/synthetic-probe.json) · [Value-targeted control scores and ledger](wiring-revision/answer-control/)

[Node-prefix control scores, training log, and ledger](wiring-revision/prefix-control/)

### Matched source-selection probe

The probe reused the 640 devices from the two-operation synthetic development set and the value-targeted checkpoint. It converted each device to two single-operation questions and verified every converted answer with the simulator. The short variants gave the two actual operand values as the only sources. The four-source variants retained both relevant and irrelevant source names. For the final operation, an oracle supplied the correct intermediate as an ordinary named source.

| Question about the same held-out device | Correct outputs | Both outputs correct |
| --- | ---: | ---: |
| First operation, two sources | 605/640 | 285/320 |
| First operation, four sources | 116/640 | 0/320 |
| Final operation, two sources including the oracle child value | 609/640 | 289/320 |
| Final operation, four sources including the oracle child value | 127/640 | 8/320 |
| Original two-operation device | 119/640 | 2/320 |

This failure appears before rule chaining is required. The four-source prompts change both sequence length and the need to select the named operands. The probe localizes the failure to that more demanding one-operation interface and motivates a training control that teaches source selection directly.

[Binding-probe prompts, scores, and run identity](wiring-revision/binding-probe.json)

The follow-up held the four-source prompt length fixed and moved the relevant values to the two familiar source positions. Accuracy on the earlier checkpoint remained low at 143/640 for the first operation and 130/640 for the final operation with the oracle child. Arbitrary source positions alone therefore do not explain the initial gap.

The named-source curriculum continued the node-prefix model for 12,000 updates. It supplied one-operation practice with four sources and added targets for the value of each mentioned input. It saw four-source single-operation examples and the original training devices, with every complete two-operation test graph held out. On the repeated probe it answered the four-source first operation correctly on 448/640 devices and the four-source final operation with the correct child supplied on 423/640. Both single-operation views were correct on 347 devices. The original unaided two-operation answer was correct on 69 of those 347 devices, and on 120/640 overall. It solved 3/320 strict pairs. Its recovered-rule executor solved 320/320 pairs and 64/64 strict diagnosis groups. Thus the curriculum improved execution in the one-operation interface, while success there rarely carried over to the complete prompt. The final-operation probe supplied the true intermediate for diagnosis and was separate from unaided scoring.

[Expanded probe before training](wiring-revision/binding-expanded-answer.json) · [Expanded probe after training](wiring-revision/binding-expanded-routing.json) · [Matched component replay](wiring-revision/binding-component-replay.json) · [Named-source control ledger and predictions](wiring-revision/routing-control/)

An externally staged diagnostic reused the named-source checkpoint. It asked the model for the first result, asked it for the final result under each of the five possible child values, and weighted each final distribution by the model’s own probability for that child value. The staged procedure used no reference values as inputs. It solved 382/640 devices and 146/320 strict pairs. Passing only the model’s top child prediction solved 380/640 devices and 148/320 pairs. The complete prompt still yielded 120/640 devices and 3/320 pairs. The comparison isolates a difference between performing the learned operations with external decomposition and applying them from a single description.

Marginal staged scoring improved strict pair accuracy by 44.7 percentage points for this checkpoint. Resampling the four held-out wiring motifs gives a descriptive 95% interval of 38.8 to 52.7 points conditional on this checkpoint.

Applying the same staged probabilities to the disjoint diagnosis sets solved 30/64 strict groups at zero labels. The 32-label readout averaged 44.8% across the three draws, 44.8 points above the strongest evaluated shortcut. The readout used a probability-weighted mean of the five conditional final-token features, normalized to unit length, plus the staged probability of the observed outcome. Those results characterize externally staged prompting on a single checkpoint. The complete-prompt version of that checkpoint solved 3/64 groups at zero labels and averaged 1.0% with the fitted readout.

The internal-child-state control added an embedding of the checkpoint’s predicted first-operation distribution at the first wiring sentence boundary and at subsequent mentions of that node. The learned decoder still received only the complete prompt at inference. After 10,000 H100 updates it solved 143/640 devices, 13/320 strict pairs, and 2.6% of strict fitted diagnosis groups. Its primitive recall remained 200/200. The explicit latent path in this architecture was insufficient to match the externally staged diagnostic, and it failed both development thresholds.

The child-record fading control inserted a complete first-operation record next to its wiring sentence, shortened the record to the named intermediate value in the second phase, and used only the original answer prompt in the third. During the first two phases, the same model’s assisted training prediction also supplied a training target for the complete prompt. The final frozen decoder solved 3/320 pairs and 2/64 strict diagnosis groups at zero labels. The fitted readout solved zero strict groups. This development control used a different recipe from the matched E condition.

The staged-teacher control trained on complete descriptions and gave the decoder the teacher’s output distribution and final-token representation as auxiliary targets whenever the frozen external staged scorer was correct on a training example. The scorer was correct on 61.1% of the training set. The student retained perfect one-operation recall and solved 9/320 held-out pairs, 1/64 strict diagnosis groups at zero labels, and zero with the fitted readout. The staged capability did not transfer through this training objective.

[Staged prompts’ component scores and predictions](wiring-revision/staged-routing.json) · [Staged score replay and motif interval](wiring-revision/staged-routing-replay.json) · [Staged diagnosis scores and predictions](wiring-revision/staged-diagnosis/) · [Internal-child-state training ledger and predictions](wiring-revision/latent-control/) · [Child-record fading training and predictions](wiring-revision/fade-control/) · [Staged-teacher training and predictions](wiring-revision/distilled-control/) · [Diagnostic LaTeX table](wiring-revision/synthetic-diagnostic-table.tex)

## Qualified synthetic decoder

A wider decoder trained on 200,000 distinct two-operation devices passed the complete-prompt synthetic development gates. The trainer generated all 100,000 output-changing pairs within the same 16 training motifs. An independent replay reproduced every ordered configuration identity. The checkpoint solved **320/320 rewiring pairs**, **640/640 individual devices**, and **64/64 strict diagnosis groups** with both zero labels and the fitted readout. It retained 200/200 one-step recall. The strongest fitted shortcut solved zero strict groups. The run combined a 100M architecture, expanded data, a one-operation warmup, and dense auxiliary value supervision. Its results qualify the full-prompt assay and the readout. They do not isolate which training change produced competence or estimate the matched E-versus-A effect.

The 25M repeat used the same expanded corpus, seed, and curriculum and also scored **320/320 pairs**, **64/64 zero-label groups**, and **64/64 fitted groups**. This shows that the expanded training recipe can produce a competent decoder at both sizes. The original 25M pilots used a different data and training recipe.

[100M positive control](wiring-revision/scale-control/evaluation/summary.json) · [25M positive control](wiring-revision/scale-control-small/evaluation/summary.json)

## Depth-extrapolation panels

The revised wiring benchmarks each have a reserved 300-device depth-three panel, with 60 devices for each final value. An added operation acts on a fresh depth-two base configuration drawn from a reserved wiring motif. The audit excludes base and extended configuration duplicates across training, development, rewiring, and diagnosis variants. The panels use the reserved confirmation wording families. [Depth extrapolation and secondary assays](confirmation-120-v2/secondary-assays.json)

[Synthetic depth manifest](wiring-revision/synthetic-depth-manifest.json) · [Authored-text depth manifest](wiring-revision/authored-depth-manifest.json)

## Revised authored-text pilots

All ten wiring-held-out pilots completed on Modal H100s. The token audit verified that A–E match within each seed on initialization, source identities and order, primitive exposures, total annotation tokens, loss-bearing tokens, optimizer updates, and two annotated encounters per device. Arm E scheduled the encounters in the first two epochs. The ten pilots used 0.272 summed H100 training hours, excluding data preparation and evaluation.

| Arm | One-step recall | Both devices correct | Strict zero-label diagnosis | Strict fitted diagnosis |
| --- | ---: | ---: | ---: | ---: |
| A. Restatements | 100.00% | 34.22% | 50.00% | 45.57% |
| B. Linked rules | 100.00% | 30.16% | 39.06% | 35.94% |
| C. Ordered traces | 100.00% | 16.41% | 17.97% | 19.01% |
| D. Reordered traces | 100.00% | 33.59% | 36.72% | 36.20% |
| E. Faded traces | 100.00% | 35.62% | 41.41% | 41.41% |

Rows average the two paired seeds. Fitted diagnosis first averages the three 32-label draws within each checkpoint. The A arm had 108/320 and 111/320 correct pairs. The C arm had 0/320 and 105/320, and E had 106/320 and 122/320. The zero-label scores show that strong transfer in this development environment was already available through the fixed probability rule for several arms.

[Modal run ledger](wiring-revision/run-ledger.json) · [Verified exposure match](wiring-revision/exposure-audit.json) · [Paired effects and seed-level variation](wiring-revision/development-results.json) · [Cell-level CSV](wiring-revision/pilot-tables.csv) · [LaTeX table](wiring-revision/pilot-table.tex)

### Authored-text pilots with explicit laws shared across all arms

The earlier authored pilots gave every arm the complete primitive input-output examples. Arm B additionally saw explicit law text in its annotations. The follow-up added all eight written laws to the common primitive training stream, without changing the development panel. All ten new runs finished. The matched audit confirmed that each law appeared across all arms and that its exact encounter count matched within each seed.

Faded traces improved strict composition by 33.75 and 5.31 percentage points in the two paired seeds, and strict fitted diagnosis by 36.98 and 10.42 points. The mean effects were +19.53 and +23.70 points. Ordered traces scored lower on both endpoints in both seeds. Faded traces was selected on development. The supplemental 100M synthetic comparison uses the same expanded support and a shared one-operation-only warmup within each seed. Its paired effect and training variation will inform the precision calculation before locking confirmation.

[Explicit-law paired results](wiring-revision/common-laws/development-results.json) · [Exact shared-law exposure audit](wiring-revision/common-laws/exposure-audit.json) · [LaTeX table](wiring-revision/common-laws/pilot-table.tex) · [Recipe selection](wiring-revision/recipe-selection.json) · [Supplemental synthetic pilot plan](wiring-revision/synthetic-expanded-pilot/protocol.json)

## Confirmation decision

The synthetic positive controls at both scales and the shared-law authored pilots passed development qualification. Faded traces improved both endpoints in the shared-law authored pilots and the value-focused synthetic pilots. Training and evaluation archives were built separately and verified locally. The evaluation archives include both reserved wording families and the depth-three panels. Modal received those archives after all matched training exposures passed verification.

The supplemental 100M faded-trace checkpoints had 259 and 412 tied five-value predictions out of 640 when evaluated in BF16. Scoring the same frozen checkpoints in FP32 removed those ties. They solved 1/320 and 3/320 strict rewiring pairs and no strict fitted diagnosis groups. The confirmatory scorer uses FP32 for the model, likelihoods, and readout to resolve numerical ties while retaining strict scoring for equal final values. Qualification controls and both arms of each primary development pair are replayed with that same scorer before the registration is written.

The separate 25M next-token development matrix used the expanded support and shared one-operation warmups. All ten cells finished and their saved predictions were replayed. Strict composition ranged from 0 to 1 correct pair out of 320, and strict fitted diagnosis ranged from 0% to 1.04% averaged across the three readout draws. One restatement run had zero accuracy in both primitive formats, while its matched faded-trace run recalled all 200 entries in both. The preserved failure ledger records the earlier source validation failures and the successful check for the isolated replacement worker.

[FP32 pilot ledgers](wiring-revision/synthetic-100m-fp32/) · [25M development plan and retries](wiring-revision/synthetic-expanded-pilot-25m/) · [All ten 25M next-token results](wiring-revision/synthetic-expanded-pilot-25m/pilot-tables.csv)

The 100M next-token comparison did not preserve comparable primitive recall. In FP32, both restatement checkpoints answered 20% of lookup prompts correctly; the faded-trace runs retained high recall. A matched 3,000-update refresh gave every checkpoint the same single-operation training. After this refresh, restatement lookup recall was 19.5% and 20.0%, while faded-trace recall was 98.0% and 100.0%. None of the four refreshed checkpoints solved more than 14/320 rewiring pairs. This optimization recipe has not been accepted for confirmation.

The next development comparison keeps the same synthetic corpus and outcome scoring. Its common objective emphasizes the legal final values and source values already visible in the text. On scheduled annotated examples, the same auxiliary slot holds a known source fact for A and the worked child value for E. The slot and loss-target counts are matched across the arms. This new pilot tests whether the stronger value supervision preserves comparable rule recall before examining the effect on composition and diagnosis.

[Verified primitive refresh results](wiring-revision/synthetic-100m-recall-refresh/) · [Value-focused pilot plan](wiring-revision/synthetic-value-pilot/protocol.json)

The first four value-focused calls stopped before optimization when the target-building code overwrote the primitive sampler. After that fix, the next four stopped at the source check because the GPU workers contained an older copy of the trainer. The replacement Modal image embeds the source and a GPU preflight verified the imported trainer and shared initialization on an H100. Four replacement calls were submitted with the original arms, seeds, data, and schedule.

[Pre-optimization failures](wiring-revision/synthetic-value-pilot/pre-training-failed-attempts.json) · [Stale worker failures](wiring-revision/synthetic-value-pilot/stale-worker-attempts.json) · [H100 preflight receipt](wiring-revision/synthetic-value-pilot/modal-gpu-preflight.json) · [Current pilot ledger](wiring-revision/synthetic-value-pilot/run-ledger.json)

Both value-focused seed pairs finished and passed the matched exposure audit. All four checkpoints recalled all 200 rule entries in both formats. In the paired development comparison, faded traces solved 320/320 rewiring pairs in each seed. Restatements solved 37/320 and 250/320. Strict fitted diagnosis was 100% in both faded-trace seeds and 15.63% and 84.90% with restatements, averaged across the same three label draws. The mean gains were 55.16 and 49.74 percentage points. The comparison changes the annotation-specific supervision as well as the displayed records. Both arms share the same final-answer and visible-source supervision.

The sharply different restatement scores yield paired standard deviations of 47.07 and 48.98 points. The candidate plan for a five-point interval half-width calls for 372 paired seeds, 7,440 training cells, and about 592 H100 training hours before warmups and evaluation. No confirmation calls were submitted. Four additional development seed pairs use the same objective, data and scoring to give a better variance estimate without examining held-out results.

[Value-focused paired development results](wiring-revision/synthetic-value-pilot/development-results.json) · [Matched exposure audit](wiring-revision/synthetic-value-pilot/exposure-audit.json) · [Unlaunched wide-budget protocol](confirmation-v1/protocol.json) · [Two-seed budget sensitivity](confirmation-v1/budget-sensitivity-from-two-seeds.json) · [Additional development seed protocol](wiring-revision/synthetic-value-precision-pilot/protocol.json)

Across six development seeds, faded traces improved mean strict execution by 43.65 points and mean strict fitted diagnosis by 38.72 points. All 12 checkpoints answered all 200 one-step prompts correctly. One restatement checkpoint answered 41/200 separate lookup prompts correctly. On that checkpoint, the rules recovered from the one-step answers solved 320/320 simulator rewiring pairs and 64/64 simulator diagnosis groups. The rules recovered from the lookup prompt solved zero of each. The locked analysis uses the one-step format for the primary recall equivalence check and publishes the separate lookup comparison and both recovered-rule simulator controls.

The six-seed fixed-width calculation called for 5,600 runs. The authorized confirmation used the original 120 training cells across both environments, both scales, all five arms, and six paired seeds. The protocol estimated about 10 H100 training hours before warmups and scoring. Verified training timers totaled 11.83 H100-hours, plus 0.15 for warmups. The pilot-based interval half-widths of about 45 points for composition and 43 for fitted diagnosis were planning estimates. The practical threshold remained five points on each endpoint. [Training compute](confirmation-120-v2/training-compute.json)

[Six-seed development evidence](wiring-revision/synthetic-value-precision-pilot/six-seed-planning.json) · [Recall-format diagnostic](wiring-revision/synthetic-value-precision-pilot/lookup-format-diagnostic.json) · [Authorized confirmation protocol](confirmation-120-v2/protocol.json) · [Locked manifests](confirmation-120-v2/manifests/)

The final archive audit verified both training and evaluation bundle hashes, independently replayed every archived reference output, and checked disjointness across training devices, diagnosis variants, rewiring pairs, and depth panels. Each environment contains 320 reserved rewiring pairs, 64 reserved diagnosis groups, and 300 depth-three devices. The audit used reference execution only. It did not score any model on the sealed data.

[Confirmation archive audit](wiring-revision/confirmation-archive-audit.json)

The paired inference replay separates training-seed uncertainty from test-motif uncertainty. It averages the three diagnosis draws within each seed, then resamples whole motifs with both arms and all groups kept together. For faded traces, the 95% paired training-seed interval was −24.4 to +27.2 points for composition and −63.7 to +55.4 for fitted diagnosis. The respective motif intervals conditional on these two seeds were −2.3 to +5.6 and −6.3 to −1.1 points. At the observed faded-trace diagnosis variation, six seeds imply a nominal 7.0-point interval half-width. Ten would imply a half-width of at most five points, and 16 would give 80% marginal power for a five-point effect under the pilot variance assumption. These scenarios use two authored-text seeds and do not establish the precision of the synthetic primary.

[Faded-trace paired uncertainty](wiring-revision/authored-faded-uncertainty.json) · [Ordered-trace paired uncertainty](wiring-revision/authored-ordered-uncertainty.json) · [Precision sensitivity](wiring-revision/precision-sensitivity.json) · [Inference replay](../../research/second_round_paired.py)

## Development intervention

The H100 intervention sweep reused the qualified authored-text control. Each donor changed a single leaf exclusive to one child node. A reference execution verified that one donor changed that child's value and the final output, while the same-value donor preserved both. The intervention copied one residual vector at the final token of the child wiring sentence. An intervention at the other child served as a site control. The analysis required the frozen model to answer the receiver and both donor prompts correctly before testing the intervention. Eight of 125 constructed cases met that criterion. Across seven layers, none of the three intervention conditions switched a prediction to the simulator's expected counterfactual output. This small development sweep supplied no site to commit to confirmation.

[Development intervention predictions and checkpoint identity](wiring-revision/authored-intervention-development.json) · [Intervention implementation](../../research/second_round_intervention.py)

The follow-up used both competent faded-trace checkpoints. It enumerated 733 single-leaf counterfactuals with a same-value donor and an unchanged control branch. It swept seven layers at the child wiring boundary and at the child’s reference in the root wiring. The receiver and both donors had to score correctly before patching. This yielded 39 eligible cases at seed 2731 and 54 at seed 4817. Across those cases, every relevant, same-value, and other-branch patch left the counterfactual outside the top prediction. The continuous counterfactual-versus-original logit margins were also near zero on average. These results constrain the tested sites and interventions. They do not identify a layer or site to carry into confirmation.

[Expanded intervention ledger](wiring-revision/authored-faded-intervention-ledger.json) · [Replayed top predictions and logit shifts](wiring-revision/authored-faded-intervention-replay.json)

The qualified wider synthetic checkpoint produced a positive development intervention. Each matched donor changed the same two child-only leaf values; the two donor conditions differed in whether the child’s computed value changed. At layer index 10, transplanting the changed-value donor’s state at the child wiring boundary switched **172/258** predictions to the simulator’s counterfactual output. The same-value transplant at that boundary and the changed donor transplant at the unchanged root operand both switched **0/258**. The layer was selected on development. It is a candidate for the eventual locked intervention and this sweep provides no held-out causal estimate.

[Synthetic intervention scores and controls](wiring-revision/synthetic-intervention.json)

All twelve checkpoints in the intervention plan fell below the 25% composition threshold under registered held-out wording. With familiar wording on the same graphs, four 100M faded-trace checkpoints cleared that threshold. The exploratory intervention used the locked layer, site, and donor controls. The changed-value transplant moved 594 of 1,022 eligible predictions to the simulator’s counterfactual, with 0 of 1,022 under each control. Three checkpoints showed transitions, and one showed none. These counts describe the four checkpoints that passed the familiar-wording gate. [Exploratory intervention and per-checkpoint counts](confirmation-120-v2/familiar-wording-results.md)

Replay the original pilots with `python3 -m research.second_round_analysis results/second-round-v1`. Replay the wiring pilots and regenerate the exposure audit and table with `python3 -m research.second_round_analysis results/second-round-v1/wiring-revision --wiring-pilots`. Use `--synthetic-diagnostics` in place of `--wiring-pilots` to replay the diagnostic table.

Replay the confirmation with `uv run --no-project --with scipy python -m research.second_round_confirmation_replay results/second-round-v1/confirmation-120-v2`. The wrapper converts NumPy scalars before JSON export and calls the registered analysis unchanged. Use `research.second_round_confirmation_supplement` for the per-arm secondary table, `research.second_round_confirmation_assay` for the positive-control and wording audit, and `research.second_round_familiar_wording_report` for the exploratory paired replay.
