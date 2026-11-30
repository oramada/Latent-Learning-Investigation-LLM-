# Structural exposure and a later task

Four paired seeds and three matched arms completed 12 Modal H100 training runs. Inputs, initialization within seed, input tokens, optimizer updates, and the number of auxiliary and final targets matched. The training loop records total **0.30 H100-hours**. Final forward development accuracy averaged **100.00%** for the coherent arm, **20.23%** for disrupted targets, and **100.00%** for the remapped arm's own learned output convention.

The test uses strict group accuracy on 320 fresh groups per panel with three cases per group. Each readout sees 32 fitting groups and 96 labels in a draw. The confidence intervals pair independently initialized training seeds and hold the case and wording panels fixed. The independent panel uses disjoint device configurations from the same reserved wiring families.

| Panel | Coherent | Disrupted | Paired gain and 95% interval |
| --- | ---: | ---: | ---: |
| Locked diagnosis | 100.00% | 4.01% | +95.99 pp [+92.95, +99.03] |
| Same diagnosis, unfamiliar wording | 1.54% | 2.29% | -0.76 pp [-3.17, +1.66] |
| Independent diagnosis panel | 100.00% | 4.66% | +95.34 pp [+92.49, +98.19] |
| Compound goal intervention | 100.00% | 1.67% | +98.33 pp [+97.58, +99.09] |
| Compound intervention, reordered wording | 1.67% | 0.89% | +0.78 pp [-0.18, +1.74] |

The primary gain cleared the five-point threshold and the independent panel agreed in direction. The primary coherent-versus-remapped difference was **+71.80 pp [+68.36, +75.24]** on the native diagnosis objective. The altered output convention affects that comparison. The untrained result on the primary panel was **0.00%**. The disrupted targets made the earlier task harder to optimize. The result shows what consistent forward structure learned under this training regime supports on a later task.

The phase excludes development seeds and reserves all fitting, validation, and final configurations. Wording-matched superiority cannot establish presentation-independent transfer. The compound task changes both a connection and a source value, and its separately rendered test moves the source clauses after the operation clauses.

[Study protocol](protocol.md) · [Paired contrasts](readout-confirmation/primary_contrasts.csv) · [Forward and readout curves](readout-confirmation/forward_and_readout_curves.pdf) · [Fixed-model motif sensitivity](readout-confirmation/case_motif_sensitivity.csv) · [Training exposure audit](confirmation-v2/forward_audit.json)
