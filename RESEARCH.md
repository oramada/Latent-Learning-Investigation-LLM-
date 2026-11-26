# RSE research implementation

`main.tex` defines the scientific protocol. The Lean development and the frozen v1 Python examples define the mathematical and executable references. The local research implementation uses Python 3.11+ for corpus construction and PyTorch for training. The DGX measurements use Python 3.12, PyTorch 2.11 with CUDA 13 and BF16. SciPy supplies Student t quantiles and Matplotlib renders the development figures.

## Reproduction

```bash
python3 fixtures/rse_fixture_v1/reference.py
python3 -m unittest discover -s tests -v
(cd lean && lake exe cache get && lake build RSE.Fixtures RSE.Predictive.Examples && lake env lean RSE/Fixtures.lean)
```

`research.rse` independently tokenizes and caches each record. Breadth-first selection gives a placement forest. Tree, level, canonical and predictive layouts serialize the same immutable blocks in different orders. Direct retrieval ranks the same bank using source-only BM25. `research.organization` uses exact rational accessibility, full endpoint blocks, deterministic tied-score resolution, degree-ordered BFS, seeded random baselines and adjacent swaps. Exhaustive search supplies a score-level certificate on small graphs. The tests reproduce concrete Lean window calculations and the original v1 fixture token IDs. A general equivalence proof between Lean and Python is open.

```bash
python3 -m research.corpus --config configs/synthetic-development-v1.json --output artifacts/synthetic-development-v1
python3 -m research.natural --config configs/ordinary-development-v2.json --output artifacts/ordinary-development-v2
python3 -m research.holdout --plan configs/held-out-data-v1.json \
  --synthetic artifacts/synthetic-development-v1 --ordinary artifacts/ordinary-development-v2 \
  --output artifacts/held-out-data-v1
```

Corpus commands publish the config, bank, tokenizer, per-arm token totals, document length distributions, a golden production example and a manifest of content hashes. The held-out release is a separate artifact. Its labels are in separate files. The corpus and treatment selection code do not consume those files. Changes to the locked data artifacts require a new version and its own audit. The fixtures and manuscript remain in their upstream locations.

Use the same Python interpreter for every neural command. The workspace DGX jobs used `/home/omarramadan/saam-nanogld/.venv/bin/python`, which provided a CUDA-enabled PyTorch build. The development pilot ran all commands below for each arm and seed specified in `configs/synthetic-pilot-v1.json`. In the ordinary study use `configs/ordinary-study-development-v2.json` and its corpus path, 500 updates and checkpoints every 250 updates.

```bash
python -m research.diagnosis --corpus artifacts/synthetic-development-v1 \
  --output artifacts/synthetic-shortcut-audit-v1.json --raw
python -m research.train profile --corpus artifacts/synthetic-development-v1 \
  --output artifacts/dgx-profile-batch32-v1.json
python -m research.train train --corpus artifacts/synthetic-development-v1 \
  --preflight artifacts/dgx-profile-batch32-v1.json --arm tree --seed 2730 \
  --output artifacts/pilot-v1/2730-tree
python -m research.diagnosis --corpus artifacts/synthetic-development-v1 \
  --run artifacts/pilot-v1/2730-tree --target 0.42 --raw \
  --output artifacts/pilot-v1/diagnosis/2730-tree.json
python -m research.interchange --corpus artifacts/synthetic-development-v1 \
  --run artifacts/pilot-v1/2730-tree --checkpoint 400 \
  --output artifacts/pilot-v1/factual/2730-tree.json
python -m research.analysis --pilot artifacts/pilot-v1 --config configs/synthetic-pilot-v1.json \
  --baselines artifacts/synthetic-shortcut-audit-v1.json --output artifacts/pilot-v1/pilot-summary.json
```

`research.train` uses learned positions, fused AdamW, BF16 scaled-dot-product attention and a right-padded document batch. Positions on the right cannot affect earlier real tokens. Checkpoints include the optimizer and accumulated emitted and scored tokens. The training audit compares initial weights, source order, learning rates, padded positions and real token counts within each block. Ordinary text shares source exposure and padded batch shapes and has fewer emitted tokens. Its role as a reference is separate from the exactly token-matched primary contrasts. The CLI includes approximately 25M, 100M and 300M configurations. Each training shape requires a measured profile.

Diagnosis candidates receive individual trace-free prompts and share a linear score. Identical nested labeled subsets and development validation sizes are used across arms. The label grid counts examples used to fit the score. A separate common development validation set selects the penalty. Analysis averages repeated readout draws within paired blocks. The confirmatory analysis code uses six two-sided intervals at level `1 - 0.05/6` under the paired t assumptions. The pilot reports descriptive paired gaps. Activation interchange uses a balanced base–donor product, a separately scored filtered panel, and rank-matched random, shuffle, unpatched and same-value controls. Original readout jobs used six CPU threads. New readout jobs use one thread by default. A rerun of the final subtree checkpoint for seed 2730 produced identical ordinary-language accuracy curves across thread counts for all three readout variants.

## Development decisions and evidence

- Synthetic training uses a depth-two ordered device, permutations of modular addition and disjoint gate motifs. The 200 isolated primitive observations are shared across arms. The synthetic tokenizer uses a frozen grammar vocabulary and splits any literal marker into ordinary pieces. The synthetic lexical records describe general roles and reversibility. The 4,096 device documents share the same selected lexical graph. This tests controlled access but limits diversity. The restatements mirror block lengths and graph shape using opaque IDs and entailed source clauses. The positive control states the simulator’s local input–output tuples.
- The synthetic v1 preflight retained 4,096 of 4,096 device sources at 71 auxiliary tokens. Subtree and level order changed 20.81% of all device token positions. Median parent–child distance was 18 tokens in subtree order and 36 in level order. The 25,362,944-parameter model measured approximately 103,371 emitted tokens per second on GB10 over 20 timed updates, with roughly 1.19 GB peak allocated by PyTorch. These are short probe measurements.
- The synthetic pilot used two independent initializations with one fixed rule library. Final factual accuracy on development compositions ranged from 19.2% to 22.1%. The mechanism-enriched control failed the 40% factual criterion for interpreting swaps. The version with 16 primitive rows per batch also failed. A diagnostic restricted to the 200 isolated training cases reached 100% recall at 2,400 updates. Under the v3 curriculum, both subtree and the mechanism control retained perfect primitive recall after 1,200 composed updates. Their composition accuracy remained 19.6% and 20.0%. The v4 development corpus adds shared train-only queries for the two intermediate roles and the swap-format root prompt. These decisions use development results.
- Ordinary-language v2 uses original instructional prose based on published mechanics and authored apparatus descriptions. It retains all 624 apparatus configurations and six instructional passages. It uses source-style and mechanism-family splits and H1–H2 controls. Each record is 19 tokens, with a source-dependent symmetric cap so both selection arms expose the same token count. It uses idealized tabletop-style configurations, independently checkable work-energy and stage-wise force calculations, and fixed tolerance bands of 0.05 m/s and 0.05 m. There are no collected physical measurements or externally written source corpora in this development dataset. [Work-energy theorem](https://openstax.org/books/university-physics-volume-1/pages/7-3-work-energy-theorem), [spring work](https://openstax.org/books/university-physics-volume-1/pages/7-key-equations), [Hooke’s law](https://openstax.org/books/university-physics-volume-1/pages/5-6-common-forces), [constant-resistance stopping](https://openstax.org/books/college-physics/pages/7-2-kinetic-energy-and-the-work-energy-theorem)
- The held-out release has 1,200 synthetic cases across 32 reserved motifs, including 587 matched rewiring counterparts, and 1,152 ordinary-language cases across three composition families. The public audit confirms configuration coverage and releases no aggregate model score.
- Ordinary-language pretraining ran all six core arms for two seeds. Trace-free factual checks recovered both numerical outcomes on 35.4%–69.4% of sampled training sources across arms. All 12 runs jointly predicted the two outcomes in 0 of 144 development compositions. The development feature baseline reached 71.5% at 256 labels. A direction-matched development panel provides a diagnostic for that shortcut. Its full feature baseline reached 53.2% at 128 labels and its wiring-ablated baseline reached 22.9% on the same split. The original held-out release was kept separate until the confirmatory evaluation.
- The v4 synthetic mechanism control retained 100% primitive recall. Accuracy was 21.7% on sampled training devices, 22.1% on new devices using training motifs and 22.5% on reserved development motifs. This makes the capacity gap visible before a shift to reserved motifs. The factual gate still excludes activation-interchange interpretation. The patching code passed a toy-backbone check on 200 balanced crossed swaps.
- The depth audit computes reachability at depths zero through four and uses the exact paired source prefixes. At the synthetic pilot cap of 71 tokens, additional depth cannot add records past two. Broader caps extend reach, but the current synthetic bank has no fourth-hop records from its two source anchors.
- The ordinary-language scaling check trained subtree and level order at 25.60M, 99.76M and 302.92M parameters. All runs used 565,211 emitted tokens, shared source exposure and one independent initialization per scale. The sign of the diagnosis gap depended on the label budget. This short development check establishes that the three training paths run on the DGX Spark.

The synthetic pilot, ordinary-language study and scaling check each have a JSON summary, raw readout outputs and vector figures under `artifacts/`. Both development corpora rebuilt with byte-identical manifests. The resource reports account for emitted and padded tokens, estimated parameter FLOPs, elapsed accelerator hours and checkpoint sizes. Energy use, upstream authoring effort and several evaluation costs are currently unavailable.

## Remaining research stages

`research.final_evaluation` consumes a locked full study plan, paired checkpoints and a matching held-out release. The locked v1 registration fixes the model sizes, paired blocks, checkpoint exposures, readout budgets and accuracy targets. The current factual checks show insufficient sensitivity for interpreting the synthetic pilot as evidence about the hypotheses. The current ordinary corpus uses one authored source family for held-out outcomes, so stronger source diversity is needed for broad ordinary-language conclusions.

`research.challenge` registers timestamped, hashed winner predictions and serializes equal-information baseline and optimized layouts. Each input JSONL row contains `id`, `source_group`, `configuration_family`, `source_tokens`, `auxiliary_budget`, `eos_id` and an acceptance-ordered `records` list with `id`, `tokens`, `links`, `parent` and `depth`. Bundle records identify split group membership and hash the selected-record and vocabulary snapshots. `research.train` accepts the registration and its corpus ID through `--challenge-registration` and `--challenge-corpus`. Registration, serialization, training and checkpoint recovery passed a smoke test using the cart fixture. The v2 challenge registration binds independent corpus families, a development-frozen threshold, and compatible downstream panels before training. Its scoring method includes paired gaps, practical ties, abstentions, inconclusive winners, family-level uncertainty and regret. Runtime and memory logging cover the organizer. Predictive accuracy and practical cost savings remain open.

## Composition calibration and study preflight

The development routing audit extracted every isolated rule prediction from the frozen v4 model and applied those predictions through the simulator's wiring. The extracted table matched all 200 entries, and the shared diagnosis readout reached 100% at eight labels on the development audit panel. The diagnostic supplies external routing and observes exact simulated wiring. The same checkpoint answered the trace-free, original-rendering root question correctly on 20.7% of that panel. This identifies a failure of end-to-end composition despite usable rule knowledge and a sensitive scoring procedure with oracle features.

Version 5 rearranged the same factual clauses so leaf assignments were adjacent to their consuming stages. Its data audit covers 7,368 documents, with 7,168 reordered composed or shared-factual prefixes and 200 unchanged primitive rows. Every reordered prefix has the same token multiset, and every treatment suffix remains byte-identical at the token level. The v4 and v5 models had identical initialization, data indices, learning rates, padded positions, loss-token counts and emitted-token counts for all 3,600 updates. The inherited corpus metadata describes the audited source release. Compare the actual v5 training rows and its rendering audit for the reordered text. Root accuracy was 20.7% in v5 on the stage-local prompt and 18.6% on the original prompt. This comparison gives no evidence that clause proximity alone solves composition. The development swap gate remains unmet.

`research.exposure_plan` computes exact emitted-token checkpoints across independent seed schedules by aligning complete passes through the corpus or the two sampling strata. At batch size 32, the current unstratified ordinary and synthetic development corpora have exact common checkpoints every 315 and 537 updates. The first checkpoints contain 1,853,856 and 2,459,616 emitted tokens respectively in the augmented arms. The ordinary-text references have their own lower emission totals under the same source schedule. These are planning artifacts. The exact token counts were verified by replaying the actual sampler for three seeds.

`research.challenge_evaluation` audits registration provenance, completed matched runs and checkpoint token exposures before opening downstream panels. It takes registered evaluation settings inside each target's `evaluation` object. Those settings bind the environment, task ID, seed list, parameter count, step, tokens, label grid, draws, penalty grid, target accuracy, inference batch and the four panel file hashes. The panel directory contains `labels-train.jsonl`, `validation.jsonl`, `items.jsonl` and `labels.jsonl`. Raw checkpoint-backed scores supply the challenge report. The full-study evaluator now reports capped first crossings, censoring, accuracy at the cap and paired secondary intervals for label savings separately from confirmatory accuracy.


## Locked confirmatory study

The v1 registration in `artifacts/confirmatory-registration-v1.json` was generated from the versioned development-only design before training any of its 78 runs. It binds both published evaluation manifests, the six new paired block seeds per environment, the exact per-arm exposure grids, and the GB10 preflight. The primary contrast uses 32 labels and a five-percentage-point meaningful-effect scale. The final augmented-arm token counts are 4,919,232 for synthetic and 3,707,712 for ordinary-language. The ordinary-text runs match source exposure and padded compute with separately reported token counts. Six blocks provide approximately 90% planned power at a paired SD of 0.02 under the paired t model. The achieved precision is needed since the two-block pilot gives weak variance evidence. The preregistered analysis uses all six effects and intervals at level 0.9917.

The preflight estimated 0.75 GB10 GPU-hours for training and 52.8 GiB of checkpoints. It reports the model configuration, timed throughput, emitted and loss-target tokens, peak memory and approximate parameter FLOPs by environment. Evaluation adds runtime and storage. `research.study` trains or resumes the paired runs from the same hashed plan. `research.final_evaluation` audits both environments before opening their held-out panels and can also run a blind training audit. `research.study_secondary` fits shortcut controls and reports held-out factual accuracy. It gates synthetic activation swaps on development factual competence and retains censoring on the fixed token grid. `research.study_report` produces vector and PDF plots of the primary intervals and diagnosis learning curves. The synthetic sensitivity caveat and authored ordinary-source limitation apply to the eventual results.

The ordering challenge now includes a deterministic degree-ordered BFS variant selected by token bandwidth. The uncertainty report keeps interval-inconclusive winners visible and checks both declared source-group and configuration-family independence before bootstrapping. The record exporter round-tripped all 630 ordinary development documents through the frozen vocabulary and bank, reproducing both token orders on every document. This development reproduction is separate from the winner challenge's untouched target corpora and predictions.

## Independent-domain ordering challenge

The v2 ordering challenge is frozen in `artifacts/ordering-challenge-registration-v2/registration.json`. It records predictions for 12 targets spanning ideal resistor circuits, static levers and calorimetry, with two delayed outcome diagnosis tasks and two model sizes per domain. The added compact architecture is approximately 8M parameters and the larger one follows the main study's approximately 25M parameter family. Both initialize from scratch. Each corpus has 384 original observations from two configurations and 48 separately held observations for suffix-likelihood scoring. Each delayed task tests 192 fresh settings on a third configuration with inspection-style language absent from pretraining. The 128 fit and 64 validation cases per task are also separate from the scored cases. Each case contains three changes on distinct fields with distinguishable numerical outcomes at the frozen display precision.

The circuit solver verifies resistance reduction against exact nodal current balance. The lever solver verifies the moment after moving the origin and including the pivot reaction. The calorimetry solver verifies weighted temperature against exact heat lost by the warmer material and gained by the other participants. These are original descriptions of idealized systems with independently checked references. [Series and parallel resistors](https://openstax.org/books/university-physics-volume-2/pages/10-2-resistors-in-series-and-parallel) · [Static equilibrium](https://openstax.org/books/university-physics-volume-1/pages/12-1-conditions-for-static-equilibrium) · [Calorimetry](https://openstax.org/books/university-physics-volume-2/pages/1-4-heat-transfer-specific-heat-and-calorimetry)

The uncalibrated accessibility rule predicts subtree order in all three new domains. This experiment therefore measures how that reference prediction transports to these domains. A successful result would provide limited evidence about selecting a different traversal when the predicate reverses. Publication summaries retain both the measured point winner and an interval-based conclusion with a two-percentage-point practical tie band. The analysis keeps suffix NLL and delayed-task accuracy separate and records regret against the best measured arm. The 95% paired intervals have two independent seeds per target, and the family bootstrap has three clusters. Both require cautious interpretation.

```bash
python -m research.challenge_data --settings configs/ordering-challenge-data-v2.json \
  --output artifacts/ordering-challenge-data-v2
python -m research.challenge_workflow freeze --data artifacts/ordering-challenge-data-v2 \
  --settings configs/ordering-challenge-run-v2.json \
  --development artifacts/challenge-ordinary-development-roundtrip-v1 \
  --registration artifacts/ordering-challenge-registration-v2/registration.json
RSE_PYTHON=/path/to/cuda-enabled/python bash research/challenge_queue.sh
```

The queue preserves the primary study's priority on the DGX. Before the first challenge training update it profiles all six corpus-and-scale pairs, then trains the eight layouts with paired seeds, matching real token exposure and padded shapes. The compact final archives retain full FP32 model weights and provenance. Initialization retains the optimizer state for deterministic replay. The study retains no optimizer state at the final challenge step. The engineering fixture verified the complete checkpoint-to-score path for every layout with two paired seeds, including suffix NLL. Target scoring opens held-out labels only after the complete training audit. The target data rebuilt with identical manifests.


## Completed main-study results

All 78 paired training runs and the held-out confirmatory and secondary evaluations completed under the locked registration. Across both environments and all six 32-label effects, every 99.17% confidence interval included zero and fit within the preregistered ±5 percentage-point band. The contrast estimates ranged from −0.69 to +0.29 percentage points. No arm attained the registered diagnosis target within its label grid. This leaves the required number of labels unresolved.

The synthetic mechanism-enriched control achieved 20.75% held-out factual composition accuracy. The preregistered 40% development gate was unmet for all runs, so the secondary evaluation produced zero eligible activation-swap milestones. Ordinary-language arm means ranged from 83.6% to 93.6% when recalling both numeric outputs on sampled training sources. All 36 runs obtained zero joint accuracy on their 144 reserved factual cases. The simple-feature ordinary-language baseline scored 60.91% on the held-out diagnosis at 32 labels. These sensitivity limits matter when interpreting the confirmatory nulls.

[Results and interval table](results/confirmatory-v1/report/results.md) · [Primary figure](results/confirmatory-v1/report/primary-contrasts.pdf) · [Label curves](results/confirmatory-v1/report/label-budget-curves.pdf)

## Completed winner challenge and scope of the answer

The registered challenge completed all 96 training runs and 192 checkpoint-backed readouts across the 12 targets. The subtree prediction was made for all three domains. Every measured subtree-minus-level diagnosis difference fell inside the ±2 percentage-point practical band. One paired 95% interval fit entirely within that band. Eleven targets were inconclusive. These targets do not establish a predictive diagnosis advantage. Suffix loss favored subtree in three of the six corpus-and-scale pairs, and level order in the other three. The organizer's descriptive mean regret against the best observed layout was 0.69 percentage points, compared with 1.05 for the predicted layout. The means are observations from two paired blocks per target. No label-efficiency target was attained.

The winner challenge used 0.313 measured GPU-hours for training. The main study used 0.793 GPU-hours. These measurements exclude dataset preparation, inference and developmental studies. Measured per-run compute, checkpoint storage, organizer elapsed time and all target-level observations are available in the reports. With target nonattainment, practical break-even savings remain unresolved.

The density audit replays each frozen training document and verifies the serialized blocks in every arm. It counts scenario-scoped settings, wiring, outcomes and local dependency tuples separately from reusable conceptual definitions. The measure is an operational proxy at the stated granularity. It records corpus-level deduplication, mean per-document density, reachable records by depth, branch overlap and lexical distance distributions. Counts for subtree and level order agree by construction because the accepted records and source tokens match.

[Winner challenge figure](results/ordering-challenge-evaluation-v2/winner-challenge.pdf) · [Winner statistics](results/ordering-challenge-evaluation-v2/challenge-summary.json) · [Resource report](results/ordering-challenge-evaluation-v2/challenge-report.json) · [Synthetic density audit](results/synthetic-density-audit.json) · [Ordinary-language density audit](results/ordinary-density-audit.json)

The post-confirmatory ordinary-language control uses 64 exactly outcome-matched counterfactual pairs on the existing frozen backbones. The released case labels are separate, and this audit does not alter the registered contrasts. [Matched audit summary](results/ordinary-matched-audit-results-v1/matched-audit-summary.json)

[Complete answer and evidence map](results/paper-answer.md)
