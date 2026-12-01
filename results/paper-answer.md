# Answer to the RSE manuscript

The registered experiments did not establish a measurable neural-learning advantage for RSE at the tested budgets. The formal Lean results and the behavioral results address distinct levels of the research question. The Lean fixtures and exact organization checks pass. Across the six 32-label confirmatory contrasts, every 99.17% confidence interval included zero and lay inside the prespecified ±5 percentage-point band. The point estimates ranged from −0.69 to +0.29 points.

## Empirical findings

- **Content, selection and order.** The paired main study included 78 runs and 12 independently initialized blocks across the two environments. The three fixed-label contrasts in each environment use six blocks. All conditions had near-chance diagnosis accuracy at 32 labels. No arm reached the registered target within the label grid.
- **Interchange and sensitivity.** No synthetic checkpoint met the 40% factual gate. The mechanism control attained 20.75% on held-out factual composition. For ordinary-language factual scoring, all 36 runs had zero joint accuracy on the 144 reserved compositions. The simple-feature baseline attained 60.91% on the ordinary-language diagnosis at 32 labels. These are sensitivity limits on the tested models and readout.
- **Pretraining-free winner rule.** Across 12 held-out circuit, lever and calorimetry targets, every observed subtree-versus-level diagnosis difference was within ±2 points. One 95% interval established a practical tie, and 11 outcomes remained inconclusive. Subtree had lower suffix loss in three of the six corpus-size pairs. The optimizer's mean 0.69-point regret is descriptive.
- **Matched ordinary-language control.** A post-confirmatory audit used 64 pairs with exactly equal displayed factual and changed profiles and different correct causes. Its six frozen model arms showed 11.1% to 17.7% joint strict accuracy at 32 labels. Candidate-only and wiring-ablated simple controls had 0% joint strict accuracy. This separate audit leaves the registered contrasts unchanged.
- **Label and compute efficiency.** No target was attained within the registered label grid, so the number of labels needed and practical break-even savings remain unresolved. The main study and independent winner challenge used approximately 1.106 summed training GPU-hours on DGX Spark. This excludes pilot experiments, corpus work and evaluation. Training used fresh model weights.

## Evidence map

| Manuscript deliverable | Verified artifact |
| --- | --- |
| Reference fixture reproduction and mathematical checks | The four Python references and Lean fixture checks pass. The Lean predictive examples build. |
| Recursive selection, serialization and predictive organization | Shared accepted-record and registered-token audits, per-arm corpus replay and 15 passing unit tests |
| Simulator and ground truth | Exact synthetic evaluations and independently checked work-energy, circuit, lever and calorimetry reference solutions |
| Separated corpora | Published main held-out release and challenge data manifests with per-file SHA-256 |
| Six arms, mechanism control, paired schedules and from-scratch architecture | Main registration, preflight and training audit for all 78 runs |
| Frozen diagnosis, label and shortcut controls | Main curves and confidence intervals, secondary sensitivity reports and the exploratory matched-pair audit |
| Conditional activation interchange | Verified patching fixture and held-out study gate results. The gate excluded mechanistic interpretation for every block. |
| Synthetic pilot | Eight paired development runs with the mechanism sensitivity control and retained composition audits |
| Registered winner challenge | 96 completed runs and 192 checkpoint-linked readout files for 12 targets, with resource logs |
| Ordinary-language study and scaling | Main-study ordinary-language results, 25M/100M/300M development scaling and 8M/25M held-out ordering challenge |
| Reproducibility and figures | Versioned configs, corpus and resource audits, raw scores, model checkpoints and vector figures |

## Scope

The null estimates apply to these authored source corpora, model families, training budgets and frozen readout. They exclude five-point primary advantages within the paired interval assumptions. The missing factual competence and limited replication in the winner challenge prevent a broader conclusion about all RSE regimes.

[Main-study results](confirmatory-v1/report/results.md) · [Primary contrasts](confirmatory-v1/report/primary-contrasts.pdf) · [Winner challenge](ordering-challenge-evaluation-v2/winner-challenge.pdf) · [Reproduction and decisions](../docs/reproduction.md)
