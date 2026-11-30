# Latent Learning Across Language, Agents, and Rulemaking

## Research question

**What useful structure can a model or agent acquire before its downstream objective is specified, how is that structure stored, and what later signal makes it usable?**

The existing paper separates rule recovery from execution and shows that the execution advantage of the faded-trace recipe depends sharply on wording. This plan starts with the missing test closest to that paper: can a frozen model use earlier experience to solve a distinct task on fresh devices? It then tests the stronger Tolman-style claim in an agent that explores before its reward function is revealed. The rulemaking application asks whether a fixed-budget representation can preserve information for several downstream decisions that are specified later.

## Execution order and what to send

| Order | Work | Result to send back | What it unlocks |
|---|---|---|---|
| 0 | Freeze the design and inventory artifacts | One-page protocol, split manifest, artifact inventory, and literature map | A clear boundary between existing evidence, new confirmatory tests, and exploratory analyses |
| 1 | Replay the existing execution study | Verified aggregate results and a breakout by template pairing, seed, and wiring | A trusted baseline and an estimate of where the present result varies |
| 2 | Run fresh crossed diagnosis on saved checkpoints | Per-case predictions, paired-seed estimates, learning curves, and shortcut baselines | The first direct test of later-task transfer for the paper |
| 3 | Train matched controls with late objectives withheld | Paired structure-versus-control results at matched label and training budgets | Evidence that earlier structural exposure accounts for later-task gains |
| 4 | Run a goal revealed after exploration in a small maze | Pre-reward exposures, immediate post-reveal decisions, and adaptation curves | A direct test of learning before the reward objective is specified |
| 5 | Test storage and the signal that unlocks it | Cross-format readouts, retrieval ablations, and targeted rescue and intervention results | Evidence about which learned information is accessible and what intervention changes its use |
| 6 | Test a fixed-budget evidence menu on held-out rulemaking dockets | Docket splits, evidence selections, held-out predictions, and coverage audits | A cross-domain test of preserving information for a later objective |
| 7 | Stress-test cross-domain results and synthesize claims | Replication results, consolidated claim table, and data/code release manifest | A paper or research program with separate claims for behavior, mechanism, and application |

**The first meaningful new delivery is Stages 0–2.** Stages 3 and 4 are the central ambition. Data inventory for Stage 6 can begin alongside Stages 2–4. Freeze the rulemaking evaluation design before comparing selection methods.

## Stage 0 — Define claims and freeze the experiment

### Three claims and their evidence

| Claim | Test | Evidence needed |
|---|---|---|
| **Information is recoverable** | Query a trained rule or read out a device property | Better recovery than matched input and untrained-feature baselines |
| **Earlier learning supports a later task** | Freeze the backbone, reveal a withheld diagnosis or intervention objective, then fit a small readout | A gain on fresh cases at matched label and readout budgets, relative to input-only and matched-exposure controls |
| **Exposure before reward supports a later goal** | Expose an agent to a world, freeze or snapshot its state, and reveal a previously unspecified reward objective | Better first decisions or low-feedback adaptation than no-exposure and structure-disrupted exposure controls |

Forward-execution targets and worked traces are supervision. Through Stage 3, the withheld signal is the downstream objective. In Stage 4, keep downstream reward and goal identity out of the exposure phase. If an exploration arm uses intrinsic rewards, record it separately from passive exposure or self-supervised prediction.

### Inventory and protocol

- Inventory the checkpoints, hashes, tokenizer, training recipes, registered diagnosis splits, archived predictions, and executable scorer. Confirm access to the saved restatement, ordered-trace, and faded-trace arms before budgeting new training.
- Assign disjoint roles to pilot/development, readout fitting, validation, and final test. Record which template families and cases have already been examined. Keep a second sealed panel for any replication planned after the first test.
- Lock the primary objective family, score, label unit, primary budget, comparator, uncertainty procedure, exclusions, and planned seed count before viewing final results. Use development variance to choose the number of training seeds for a meaningful effect or interval width. Treat the sample counts below as design proposals.
- Start a claim ledger. For each claim, log its experiment ID, primary contrast, expected failure mode, and where an unsupported or inconclusive result would narrow the claim.

Send `protocol.md`, `split_manifest.json`, `artifact_inventory.csv`, and `literature_map.md`.

### Literature map

| Line of work | What it contributes to the design | Starting source |
|---|---|---|
| Classical latent learning | Separate the exposure phase from the condition that reveals learning. | [Tolman, *Cognitive Maps in Rats and Men*](https://psychclassics.yorku.ca/Tolman/Maps/maps.htm) |
| Modern spatial learning | Use shortcut or novel-start tests to distinguish flexible reuse from familiar-route repetition. Interpret claims about pre-reward acquisition in light of the experiment and model used. | [Shortcutting from self-motion signals in mice](https://pmc.ncbi.nlm.nih.gov/articles/PMC11554306/) · [Zheng et al., *Rapid Spatial Cognition in Mice*, preprint](https://pubmed.ncbi.nlm.nih.gov/42856237/) |
| Predictive maps and successor features | Compare a representation of future occupancy to a transition model that supports planning after the reward changes. | [Stachenfeld et al., *The Hippocampus as a Predictive Map*](https://www.nature.com/articles/nn.4650) · [Barreto et al., *Successor Features*](https://proceedings.neurips.cc/paper/2017/hash/350db081a661525235354dd3e19b8c05-Abstract.html) |
| Latent learning and episodic memory in ML | Compare what weights can supply with what retrieved experience makes available. Use codebooks and gridworlds as precedents when positioning the new crossed design. | [Lampinen et al., *Latent Learning*](https://openreview.net/forum?id=RuWGeX5ZiB) |
| Reward-free and unsupervised RL | Separate exploration from downstream reward and compare adaptation budgets. | [Jin et al., *Reward-Free Exploration*](https://proceedings.mlr.press/v119/jin20d.html) · [Laskin et al., URLB](https://arxiv.org/abs/2110.15191) |
| Goal conditioning and world models | Compare a goal-conditioned policy, a learned dynamics model plus planning, and episodic retrieval. Use goal relabeling or intrinsic exploration as explicitly identified baselines. | [Andrychowicz et al., *Hindsight Experience Replay*](https://proceedings.neurips.cc/paper_files/paper/2017/hash/453fadbd8a1a3af50a9df4df899537b5-Abstract.html) · [Ha and Schmidhuber, *World Models*](https://arxiv.org/abs/1803.10122) |
| Behavioral testing and prompt sensitivity | Use changes that preserve the target and changes that should alter it. Test whether the learning advantage generalizes across independently written templates. | [Ribeiro et al., CheckList](https://aclanthology.org/2020.acl-main.442/) · [Zhou et al., *Paraphrase and Solve*](https://aclanthology.org/2024.naacl-long.153/) |

## Stage 1 — Reproduce and dissect the existing execution result

1. Run the locked replay on the pinned protocol and archived predictions. Verify checkpoint and panel hashes, strict pair scoring, tie handling, and the paired contrasts. Start from the [archived crossed evaluation](https://github.com/oramada/rse-lean/blob/4c96e62acaba8a099c7b551cc42e7f5b3ee7f095/results/final-crossed-test-v1/README.md) and [locked replay implementation](https://github.com/oramada/rse-lean/blob/4c96e62acaba8a099c7b551cc42e7f5b3ee7f095/research/final_crossed_report.py).
2. Report all four existing template pairings separately. Within each pairing use the same devices across wordings. Since different pairings can cover different groups, report this as exploratory variation across **pairing and assigned cases** and give denominators.
3. For each seed, arm, wiring stratum, and pairing, report per-device accuracy, strict pair accuracy, both/one/neither correct, and identical-answer rate. Keep the existing shuffle and motif-matched references.
4. Check whether item-level outputs and the exact prompts are available for the ordered-trace arm and for a connection-recovery probe. Record these as inputs to Stage 5. The first diagnosis run can proceed with the saved primary arms once it has verified features and clean splits.

**Deliverable:** `execution_replay.json`, `execution_by_template_seed.csv`, the scorer commit and invocation, and a note identifying any discrepancy from the locked results. The reference comparison is **100% to 0.68%** for faded traces on the same held-out wiring pairs. Its familiarity contrast and wording interaction should stay separate from the new diagnosis analysis.

## Stage 2 — First new result: fresh crossed diagnosis

**Question.** Can frozen features improve a genuinely later diagnosis task on fresh devices, and does that benefit survive a change in wording?

### Dataset and objective

- Start with the existing **25M synthetic** checkpoints. Reuse the known forward rules, with disjoint exact configurations for readout fitting, development, and test. Maintain both seen and held-out wiring-pattern strata where possible.
- Choose **one primary diagnosis family** before test scoring. For example, given a device and an observed output change, choose which one of three ordered connection changes could have produced it. Use the simulator to verify the answer and reject ambiguous cases by a rule fixed in advance. Balance candidate positions and answer distributions. Audit that the diagnostic task and labels were absent from backbone training.
- Construct matched groups where the correct cause changes across cases while superficial candidate cues remain matched. Render the same test groups under familiar and held-out wording. Independently parse and validate each rendering. Fit the primary readout on familiar wording once, then reuse it on both test wordings. A mixed-wording fitting condition may be reported separately.

### Comparators and endpoint

| Comparator | What it tests |
|---|---|
| Full prompt with frozen backbone features | Whether prior representations support the later task |
| Strong input-feature readout | How far a comparable readout can go using surface and explicit device features alone |
| Random or untrained frozen backbone with the same feature interface | Whether architecture and dimensionality account for the gain |
| Candidate-only and wiring-hidden readouts | Whether shortcuts survive without the relevant connections |
| Simulator with the verified graph | Whether the cases are solvable under the task specification |

Use the same readout class, fitting groups, validation budget, and readout-selection procedure for learned-feature and input-feature comparisons. Keep a full-input baseline that can use the same information as the learned-feature readout, and an explicit-graph or simulator baseline separately. The latter can be a stronger information or computation reference.

**Suggested primary contrast:** 25M synthetic frozen features from the faded-trace arm versus the strongest input-feature baseline selected on development data, at **32 labeled diagnostic groups**, on fresh **held-out wiring under held-out wording**, scored by **strict group accuracy**. A group is correct only when all its constituent cases are correct. Report the familiar-wording contrast and the difference between wording contrasts alongside it. Define whether the fitting budget counts groups or individual cases and export both counts. If a group contains two cases, 32 groups consume 64 case labels. Keep budget curves at 8, 32, 128, and 256 groups as secondary. Report any zero-shot method separately from fitted readouts.

Start with six paired backbone seeds if all are recoverable. Use matched fitting draws and aggregate the draws within each backbone seed. Use a disjoint pilot for feasibility and power. A practical planning target is 320 test groups per wiring stratum if the generator can sustain ambiguity and shortcut checks. Lock the final counts and an effect worth detecting before unsealing the test.

**Readout of the result.** A gain in both wordings supports presentation-robust later-task use on this panel. A gain only under familiar wording supports later-task use conditional on presentation. Similar performance to the input baseline leaves a learned-feature advantage unestablished. If the simulator performs poorly or a candidate-only baseline approaches the full method, fix the task on development data before using it for inference.

**Send:** `diagnosis_protocol.md`, `diagnosis_predictions.parquet`, `diagnosis_by_seed_template.csv`, `diagnosis_contrasts.csv`, `diagnosis_label_budget_curve.pdf`, and a brief note on parsing, ambiguity, and shortcut audits.

## Stage 3 — Attribute the gain to prior structural exposure

The saved-checkpoint test measures what current representations support. This stage changes what information was available during training and holds the later readout procedure fixed.

- Train a **coherent-exposure** arm on observations or forward prediction. Keep the late diagnostic and intervention families out of every backbone-training arm. Train a paired **structure-disrupted** arm that preserves local text and frequency cues while perturbing the specific cross-example relation needed by the downstream task. Use a coherent remapped-world control where feasible so the control still has a well-defined training task. Audit frequency balance, solved objectives, and loss difficulty on development data. Include an untrained reference.
- Pair initialization, optimizer steps, token budget, and early task supervision wherever the treatment allows. Report realized data exposure and training loss. A control that turns the early task into label noise can change optimization difficulty, so check it against the coherent remapping and untrained references.
- Predefine a **second late objective** that changes how the structure must be used, such as selecting an intervention to reach a target output. Keep one objective family entirely outside backbone pretraining and development selection, and reserve an independently authored template set. Replicate the primary finding on a fresh panel before increasing model size or adding an environment.
- If testing the training schedule, compare **restatements, fixed ordered traces, and faded traces** on the same cases and wordings. The fixed-versus-faded contrast targets timing under matched trace exposure. Faded-versus-restated compares the full recipes.

**Primary analysis:** Paired difference in late-task strict accuracy at the locked fitting budget, coherent versus structure-disrupted exposure, with the same readout. Show label-efficiency curves and forward-task competence so the later result can be interpreted in light of the earlier training. Separate the effects of pre-exposure content, wording, and schedule. An independently generated test panel should be the first replication, followed by the authored-device setting or a new scale.

**Send:** per-run manifests and hashes, exposure audits, learning curves for the early task, the late-task prediction bundle, and a paired contrast table with the original and replication panels shown separately.

## Stage 4 — Direct late-reward experiment in a maze

### Minimal environment

Use a procedurally generated discrete maze with a fixed transition graph and multiple candidate goals. Reset to the same evaluation starts across arms. During exposure, reward is zero and the eventual goal is unspecified. Record or learn from transitions. Snapshot the agent, learned world representation, and memory. **After that snapshot, sample a goal using a sealed randomization schedule and reveal it.** Test from starts and start–goal combinations excluded from the learned trajectories. Keep the chosen goal reachable and report whether the necessary transitions were observed during exploration. Add a separate condition with a newly opened shortcut only after the fixed-dynamics test works. That condition tests replanning under a topology change.

### Two comparisons with different budgets

| Comparison | Arms | What it isolates |
|---|---|---|
| Does unrewarded exposure help after goal reveal? | Goal-free exploration vs. no pre-exposure, with equal post-reveal interaction budgets | The practical benefit of prior exposure when later feedback is scarce |
| What kind of exposure creates the gain? | Coherent logged trajectories vs. order- or transition-disrupted trajectories matched on observation counts and optimization budget | Whether the gain depends on learning transition structure |

Add a **coverage-matched passive trajectory** condition where feasible, an **early-known-goal** reference, and a **true-map shortest-path** reference. The early-known-goal arm gets the answerable objective from the start and is a performance reference. Compare random exploration and an intrinsic-reward exploration strategy as separate conditions. If one policy covers more states, report coverage as a result and use matched logged data to assess learning given the same exposure.

### Sequence and scores

1. Verify the environment and shortest-path reference on small hand-checkable maps. Record pre-reveal map reconstruction or next-state prediction, visited edges, and exact exposure costs.
2. At goal reveal, evaluate the **first navigation decision and first trajectory before reward feedback or weight updates**. Goal-conditioned planning or retrieval is allowed if it uses only the frozen snapshot and the goal signal.
3. Then equalize post-reveal feedback budgets and compare success rate, excess path length, and steps or rewarded episodes to a predeclared success threshold. Report the full adaptation curves and outcomes on tasks that never reach the threshold.
4. Extend to independently generated maze families and multiple goal types, such as reaching a goal, avoiding a region, or picking up an object before exiting. Compare tabular or learned dynamics plus planning, a goal-conditioned policy or successor-feature agent, and episodic retrieval from logged trajectories. Include both the familiar-world/new-goal split and the new-world split as separate tests.

**Primary outcome:** success on the first trajectory after goal reveal, aggregated by maze and paired across evaluation starts. Use normalized regret against the shortest-path reference as an efficiency companion. A pre-feedback gain with coherent exposure is the strongest evidence for the original objective in this program. An advantage emerging only after feedback supports faster subsequent learning.

**Send:** `maze_splits.json`, goal-reveal manifests with snapshot and reveal ordering, `exploration_trajectories.parquet`, `post_reveal_episodes.parquet`, paired maze-level first-episode results, adaptation curves, and a coverage report.

## Stage 5 — Identify what is stored and what unlocks it

Run these on confirmed checkpoints or agents, with discovery and final evaluation splits separated.

1. **Read out structure.** Decode ordered edges, intermediate values, or next-state relations. Train the probe in one wording or rendering and test it in another. Include random-feature and input-feature controls. Use the probe as evidence of recoverability.
2. **Locate a bottleneck with behavioral rescue.** Under the failing wording, ask which source feeds a named input. Then score final execution with three matched inputs: the original description, a verified canonical graph alongside the description, and a size- and format-matched control representation. If canonical edges help, repeat with verified intermediate values and an appropriate control to distinguish connection extraction from later steps. Keep device, reference answer, candidates, and scoring fixed.
3. **Separate weights from external memory.** Cross a trained or untrained backbone with no retrieval, verified relevant experience, and a matched irrelevant retrieval. Match available context length and judge both retrieval coverage and downstream performance. For the maze, retrieve pre-reward trajectories only.
4. **Intervene on candidate internal state.** If activation access and baseline competence permit, patch a correctly identified edge or value on a held-out set. Include same-value, irrelevant-location, and sham controls. Test whether predictions follow the simulator’s counterfactual answer. Report what changed, eligible denominators, the checkpoint distribution, and whether the discovery set was reused.

**Send:** a probe generalization matrix, paired rescue macro and item results, memory ablations, and an intervention table with control counts. A positive probe, a behavioral rescue, and a targeted intervention support different parts of the storage claim. Report them separately.

## Stage 6 — Rulemaking: evidence selection before later uses are known

### Define the task and audit what is observable

At the end of the comment period, give the selector only the proposed rule and material available by that cutoff. It produces a **fixed-budget, source-linked menu of comment passages or claims**. Freeze the selection before revealing which downstream task a readout will face. For training and test, separate whole dockets, respect document timestamps, and use an agency-held-out sensitivity analysis if coverage supports it. Keep duplicate campaigns and related dockets together across splits.

| Stage or endpoint | First feasible measurement |
|---|---|
| Proposed provision and public comments | Link a comment claim or passage to the provision it addresses. Validate a stratified sample of links. |
| Agency response | Predict which comment claims receive an observed agency response. Track unmatched or unverified responses as unknown. |
| Final provision change | Predict whether an aligned proposal provision changes. Audit alignment and distinguish absent final rules from unchanged provisions. |
| Litigation linkage | Measure held-out retrieval of verified comment, provision, or rule-to-case links if coverage and provenance pass audit. Record who or what generated candidate links. |
| Social outcomes | Inventory independently measured outcomes, timestamps, and units. Add this endpoint only when it has a defensible measured target and a feasible evaluation design. |

DOCKET provides linked rulemaking observations and DOCKETBench evaluates generated policy feedback. The PolicyFeedbackBench repository also documents a claim-level agency-response classifier. Authenticated access, train/test overlap, and availability of provision-change and court-link models still need to be audited before using them as baselines or labels. [DOCKET paper](https://arxiv.org/abs/2611.17914) · [DOCKETBench dataset](https://huggingface.co/datasets/docket-dataset-bench/docket-bench) · [PolicyFeedbackBench](https://github.com/alex2awesome/policy-feedback-bench/blob/main/README.md#axis-d--substantivity) · [Rulemaking corpus tooling](https://github.com/alex2awesome/public-comment-webpage)

### Compare selectors across late objectives

- **Start with two endpoints:** observed agency response and an aligned final-provision change. Choose the reporting unit for each before training. Hold out an objective family from selector tuning and reveal it only to the downstream readout, with any labels confined to the permitted fitting split. Evaluate the same menu across all declared objectives.
- **Match the evidence budget:** compare random, frequency-ranked, diversity/coverage, semantic retrieval, and learned goal-agnostic selectors at the same token budget. Include a goal-aware selector as a reference and a full-corpus readout where computationally feasible. Use identical readout capacity and label budgets. Report the comparisons that require more context separately.
- **Measure quality and coverage:** use a calibrated score such as Brier loss for binary prediction, plus a ranking metric where relevant. Report docket-macro performance, worst-objective performance or regret relative to the full-corpus reference, unique-claim and provision coverage, and coverage across verified stakeholder groups. Blindly audit a sample of included and omitted evidence, emphasizing rare high-salience claims and attribution. Measure support for each group before estimating performance for that group.
- **Use downstream rollouts only after those controls work.** Fit each transition predictor using training dockets and time-valid features, test calibration by stage on development data, and propagate uncertainty across rollouts. Compare a rollout-guided selector with the simple selectors on genuinely held-out observed outcomes and the coverage audit. Define its objective as preserving information for a declared set of downstream tasks under a budget. Historical response or change labels are predictive proxies. Simulated trajectories from those labels do not identify what would happen if an agency received a different summary.

**Send:** a data dictionary and cutoff policy, audited split and label-coverage tables, passage IDs and provenance for every menu, outcome predictions, calibration and coverage plots, and a docket-level error audit. Send any rollout implementation and results as a separate experimental bundle with assumptions, calibration, and uncertainty.

## Stage 7 — Synthesize the results and decide which claims to publish

| Result pattern | Claim it supports |
|---|---|
| Execution gap reproduces across new wording families | The apparent benefit of a training recipe depends on evaluation presentation in the tested settings. |
| Frozen features beat matched baselines on fresh diagnosis | Previously acquired representations help solve a task introduced after backbone training. |
| Coherent exposure wins against matched controls, and maze gains appear before reward feedback | The clearest evidence for acquisition before a later objective, with the structural-exposure comparison identifying a plausible source of the gain. |
| Intervention or retrieval changes the predicted outcome with matched controls | Evidence for how a specified signal makes a learned property usable in the tested system. |
| Fixed-budget menus retain performance on a held-out objective and preserve documented coverage | Evidence for transferable information retention at that budget on the measured endpoints. |

Replicate the strongest claim with a frozen pipeline and an independently generated sample before broadening it. Report dropouts, negative results, and exceptions by wording or objective. The synthetic paper can be revised after Stages 1–3. The maze and rulemaking work can become separate studies if their controls, endpoints, and audiences require it. The larger program is strongest if it can make the same **exposure → frozen state → late signal → measured behavior** comparison in each setting.

### Cross-domain methods contribution

Standardize the comparison around a frozen representation, a late task signal, and a fixed adaptation budget. In the device study the signal is a labeled diagnosis set, in the maze it is a new goal or reward specification, and in rulemaking it is a newly declared prediction objective. Track performance at both the first permitted readout and increasing feedback budgets. Publish what the signal contains in every arm so its contribution can be separated from prior exposure.

A stronger methods extension is to study **how much task-relevant information a fixed representation preserves across late objectives**. For each declared objective, report the loss gap between a budgeted representation and its full-information reference under matched readout conditions. Show both average and worst-objective gaps with uncertainty. Use the synthetic executor or true-map planner to validate the measurement before applying it to dockets. Evaluate a single-goal selector as a baseline for objective specialization. Treat small gaps as evidence for the tested objective family and readout class. A general claim of lossless compression would require separate assumptions and a proof.

## Standard handoff for every result

Send a read-only result directory or ZIP with this minimum structure. A short report plus the raw result tables is enough for the first review.

```text
run_summary.md
protocol.md
manifest.json
splits/
metrics/primary_contrasts.csv
metrics/per_seed_or_cluster.csv
metrics/exclusions_and_failures.csv
predictions/                 # item-, episode-, or docket-level records
figures/
reproduction/                # code commit, command, environment, and artifact hashes
```

- **`run_summary.md`** gives the hypothesis, arm names, status of the test, main estimate and interval, denominators, and any deviations. Include one sentence stating what the result supports.
- **`manifest.json`** records the experiment ID, code commit, dataset and split hashes, model identity, seeds, training or interaction budgets, and the locked scoring version.
- **`primary_contrasts.csv`** records the endpoint, arms, estimate, units, interval, uncertainty unit, and actual sample size. Label confirmatory, pilot, and exploratory rows explicitly.
- **Raw records** retain stable IDs, objective and template family, case or cluster, predictions or actions, references, and exclusion status. Label seeds for training and nested readout fitting separately. For rulemaking, attach permitted evidence IDs and metadata instead of unneeded source text.
- **Uncertainty and multiplicity.** Pair arms by training seed where the design permits. Report fixed-template uncertainty separately from variation across authored template families. Resample or model shared devices, mazes, and dockets at their proper level. Choose the confirmatory family and its multiplicity rule before unsealing test scores. Never count repeated judgments on a shared model or document as independent trainings or dockets.

## Immediate queue

1. Lock Stage 2’s primary diagnosis task, budget, comparator, and split.
2. Confirm access to the six paired checkpoints and replay the existing execution result.
3. Send the verified replay and a development-only diagnosis feasibility check with shortcut baselines.
4. Run the locked fresh diagnosis test and send the full result bundle, including both wordings and all seeds.
5. Commit the matched-exposure and late-reward protocols before starting those runs. In parallel, inventory the rulemaking links and timestamps so the application can begin from endpoints you can actually observe.