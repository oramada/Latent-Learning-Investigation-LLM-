# One-shot matched device evaluation

The frozen worked-rule checkpoint got both answers right on none of 512 fresh wiring pairs in any model condition. The recovered-rule simulator got both answers right on all 512 pairs. The two model prompts with table blocks predicted the digit 2 for all 1,024 devices, regardless of whether the block contained the rules used by the device. The unaided model changed its answer on 54 of 512 pairs and got both answers right on zero pairs.

| Condition | Both devices correct | Individual devices correct |
| --- | ---: | ---: |
| Unaided model | 0/512 (0.00%) | 196/1,024 (19.14%) |
| Model with recovered applicable rules | 0/512 (0.00%) | 205/1,024 (20.02%) |
| Model with inapplicable rules | 0/512 (0.00%) | 205/1,024 (20.02%) |
| Simulator with recovered rules | 512/512 (100%) | 1,024/1,024 (100%) |

The paired gain in pair accuracy from providing applicable rules was 0.00 percentage points against each control. Both nominal 95% and multiplicity-adjusted intervals were [0.00, 0.00] points. Each motif contributed zero pair successes under all model conditions, so the 20,000-draw motif bootstrap degenerates at zero. The frozen minimum effect of interest was five percentage points. Uniform independent guesses give a 20% device-level reference and a 4% pair-level reference. Predictions that stay fixed when the answer changes cannot achieve the independent-guessing pair rate.

All 200 previously recovered lookup entries matched the reference. A fresh re-extraction on the H100 reproduced all 200 entries. Standard-tree device accuracy was 99/512 unaided and 101/512 with either rule block. On the redirected devices it was 97/512 unaided and 104/512 with either rule block.

This diagnostic documents a failure to use the supplied rules in this prompt for this checkpoint. Both table-block prompts were 190 tokens within a 192-token context, and both induced the same constant answer. The experiment cannot distinguish difficulty following this compact table format from difficulty applying the rules once understood. The comparison concerns one checkpoint and provides no estimate of a pretraining intervention effect.

## Frozen design and execution

- The panel contains eight pairs per motif across 64 motifs reserved from training. The archived device signatures used for exclusion include prior development and held-out devices, their rewired variants, and candidate changes. The preregistered file fingerprints and exclusion counts are in the protocol.
- Each pair holds the rule types and four named leaf values fixed. A single redirect changes one ordered leaf port. The standard device uses each leaf once. The redirected device uses one leaf twice and leaves one unused. Both reference implementations agree on the two distinct outputs.
- Both table blocks cover all 25 ordered inputs for each of three rules and use the same layout and length. The applicable and inapplicable blocks are each shared within a pair. The device description and constrained next-token scoring are identical across model conditions.
- The checkpoint is the step-3,600 mechanism arm from the 95/458 audit. Modal used one NVIDIA H100 80 GB and PyTorch 2.11.0+cu130. The inference export was verified tensor by tensor against the original checkpoint before upload. The local verifier matched all downloaded hashes and recomputed the paired statistics from the per-device predictions.

[Protocol](protocol.json) · [Frozen pairs and complete prompts](panel.jsonl) · [Predictions](predictions.jsonl) · [Summary and intervals](summary.json) · [Recovered and reference tables](rule-tables.json) · [Execution and checksums](execution.json)
