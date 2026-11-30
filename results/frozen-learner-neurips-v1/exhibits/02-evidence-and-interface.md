# Exhibit 2 · Evidence and interface

The same frozen state answers the same late question under familiar wording, each of six separately written fact-preserving families, and a canonical query. Device accuracy scores a final value. Maze accuracy scores the first action before feedback. All comparisons use six paired training seeds and the same held-out worlds within each condition.

| Domain | Ambiguous, familiar | Informative, familiar | Informative, reworded | Informative, canonical | Evidence gain | Access loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Devices, 320 pairs | 50.00% | 100.00% | 53.07% | 100.00% | +50.00 pp | 46.93 pp |
| Mazes, 128 pairs | 50.00% | 100.00% | 45.96% | 100.00% | +50.00 pp | 54.04 pp |

The whole-pair 95% intervals for the access losses are **[45.16, 48.70] pp** and **[52.47, 55.60] pp**, respectively. The paired training-seed intervals are point intervals for these endpoints on the fixed panel because all six seeds made the same target decisions. That agreement gives no estimate of variation over independently sampled authors. The six families were written separately by one author. On devices, strict accuracy requiring both twins was 1,920/1,920 under informative familiar wording and 4,968/11,520 across the six informative rewordings, aggregating seed-by-pair predictions. Two wording families preserved all strict device answers. Three preserved all strict maze first actions on the informative panel.

The access losses were 46.15 pp for familiar device wiring and 47.71 pp for held-out wiring. Maze access losses were 54.43 pp for depth-first and 53.65 pp for Kruskal. Their difference was 0.78 pp, with a pair-resampling interval of [−2.34, 3.91] pp. Both maze generators were represented in training; their test worlds are disjoint. The family tables include all six effects and leave-one-family-out summaries.

Familiar wording yielded both the correct factual answer and the correct edited answer on all informative device members and on all 834 informative maze member-by-seed evaluations where the goal edit changed the optimal action. The edited-query table preserves the denominators and reference-changing flags. The canonical and verified raw-log readers reached the simulator ceiling with informative logs.

## Prospective repair

The development-selected canonicalizer learns how clause roles identify slots. It uses the same frozen world model and the same number of slot labels as the familiar-only reader. The augmentation ablation sees the augmented examples and their labels with clause context masked. The repair panel contains disjoint worlds and two fresh wording families.

| Domain | Fresh pairs | Familiar-only on rewordings | Repair on rewordings | Gain | Whole-pair 95% interval | Familiar accuracy before and after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Devices | 160 | 60.16% | 67.19% | +7.03 pp | [3.44, 10.94] pp | 100.00% |
| Mazes | 64 | 15.62% | 99.87% | +84.24 pp | [81.38, 87.37] pp | 99.87% |

The device gain was uneven across families. The repair achieved 100.00% on one family and 34.38% on the other. Held-out wiring alone gained 4.06 pp, below the prespecified five-point practical margin. The maze gain was large in both generators. The comparison supports query-interface repair within these template families. Different wording, open-ended language, and end-to-end large-model internals remain separate questions.

[Contrasts and separate uncertainty intervals](../metrics/primary_contrasts.csv) · [Generator and wiring comparison](../metrics/differences_between_strata.csv) · [Meaning edit items](../metrics/meaning_edits.csv)
