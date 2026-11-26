# Confirmatory RSE results

Across the six registered contrasts at 32 labels, every 99.17% paired interval included zero and was contained within the prespecified ±5 percentage-point meaningful-effect band. The intervals apply to the tested datasets, approximately 25M parameter models, training budgets, and frozen readout.

| Environment | Contrast | Difference (pp) | 99.17% interval (pp) | Independent blocks |
| --- | --- | ---: | ---: | ---: |
| ordinary-language | Semantic enrichment | +0.22 | [-1.26, +1.69] | 6 |
| ordinary-language | Subtree order | +0.21 | [-0.89, +1.30] | 6 |
| ordinary-language | Recursive selection | -0.69 | [-2.80, +1.41] | 6 |
| synthetic | Semantic enrichment | +0.08 | [-1.97, +2.14] | 6 |
| synthetic | Subtree order | +0.29 | [-1.54, +2.12] | 6 |
| synthetic | Recursive selection | -0.005 | [-0.43, +0.42] | 6 |

## Interpretation

The confirmatory data do not show a measurable advantage for semantic enrichment, recursive selection, or subtree order under this protocol. Each interval excludes a gain of five percentage points. This statement uses the preregistered effect scale and the paired-block interval assumptions.

All arms were censored at the largest label budget under the registered targets of 42% synthetic diagnosis accuracy and 75% ordinary-language diagnosis accuracy. Zero capped savings in this setting leaves the required number of labels unresolved.

The synthetic pilot positive control failed its development factual gate. The confirmatory scope is one synthetic rule library and authored ordinary-language mechanics. These limits constrain conclusions about models and source families outside the study.

## Accuracy and resource audit

- At 32 labels, ordinary-language accuracy was ordinary 33.52%, restatement 33.22%, tree 33.44%, level 33.23%, canonical-rse 33.03%, canonical-direct 33.73%.
- At 32 labels, synthetic accuracy was ordinary 33.33%, restatement 33.24%, tree 33.32%, level 33.03%, canonical-rse 32.72%, canonical-direct 32.73%, mechanism 32.93%.
- The ordinary-language study used 0.316 summed GPU-hours across 36 completed runs, excluding evaluation and data preparation.
- The synthetic study used 0.477 summed GPU-hours across 42 completed runs, excluding evaluation and data preparation.

[Primary contrast figure](primary-contrasts.pdf) · [Label-budget curves](label-budget-curves.pdf) · [Raw estimates](../evaluation/confirmatory-results.json)

## Completed secondary evaluation

- The synthetic mechanism control reached 20.75% on held-out factual composition. No run met the 40% development factual gate. No tree or level block reached the registered interpretation milestone at any checkpoint.
- In the ordinary-language study, arm means ranged from 83.6% to 93.6% for jointly recalling both quantities on sampled training observations. All 36 final checkpoints had zero joint accuracy across the 144 reserved factual cases each.
- The full simple-feature shortcut reached 34.03% on synthetic diagnosis at 32 labels.
- The full simple-feature shortcut reached 60.91% on ordinary-language diagnosis at 32 labels.

[Secondary evaluation artifacts](../secondary)
