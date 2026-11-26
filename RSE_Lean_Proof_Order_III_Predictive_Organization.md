# RSE Lean 4 — Proof Order III: Predictive Semantic Organization

**Project:** From Words to Worlds: Recursive Semantic Expansion for Latent Learning in Language Models  
**Depends on:** `RSE_Lean_Proof_Order.md` (Order I), `RSE_Lean_Proof_Order_II_General_Theory.md` (Order II)  
**Companion manuscript:** `From_Words_to_Worlds_Predictive_RSE.tex`  
**Status:** Proposed theorem and implementation targets. No Lean proofs, neural training results, or priority claims are supplied by this specification.

## 0. The scientific objective

Orders I and II ask whether information-equivalent experiences can produce different learning requirements, and characterize several restricted learners. Order III asks whether we can **predict the winning presentation before training and construct a better presentation without training a target model**. It introduces a mathematically specified organizer operating after RSE Algorithm 1 selects records. It does not replace lexical recursion, the content-matched experiments, or the delayed objective.

The key distinction is between (i) an exact rule for a specified access channel and world distribution, (ii) a tractable graph surrogate available from a frozen corpus, and (iii) empirical prediction of the performance of a full-context Transformer. Never identify these three objects. Graph layout alone does not identify conditional entropy, optimization dynamics, or the distribution of future tasks. The ambition is a portable, falsifiable pretraining rule, not a universal claim that closer dependencies always help.

## 1. Dependency order

Continue numbering after Order II. Import its verified definitions; the dependency names below are conceptual rather than promises about existing APIs. Use the same pinned Lean/mathlib revisions. Prefer exact finite rational probabilities and finite sums for executable scoring and combinatorial theorems, then prove real-valued/logarithmic corollaries.

| # | Module (under `RSE/Predictive/`) | Prerequisites | Required result |
|---:|---|---|---|
| 36 | `LayoutSpec.lean` | I: Selection, Serialization | Legal block permutations, source preservation, exact encoding and span semantics |
| 37 | `Accessibility.lean` | 36, II: WindowGeometry | Exact visibility score, weighted hyperedges, window-mixture and corpus aggregation |
| 38 | `HyperedgePosterior.lean` | 37, II: Posterior | Generalize pair masks to independent additive secret shares of arbitrary arity |
| 39 | `PredictiveTransfer.lean` | 38, II: AdaptiveLabels | Exact no-label transfer, exact adaptive-label value, pretraining/label curves |
| 40 | `AutoregressiveAccess.lean` | I: Information, 36 | Directed predecessor access; conditional entropy and exact witness-class loss |
| 41 | `NonIdentifiability.lean` | 37–40, II: ResourceLimits | Graph-only impossibility and pairwise-versus-joint information counterexample |
| 42 | `RandomLayout.lean` | 37 | Exact random-layout expectation for equal-length record positions |
| 43 | `Derandomize.lean` | 42 | Conditional-expectation algorithm, certified approximation lower bound |
| 44 | `LocalOptimizer.lean` | 36–37 | Executable best-of-seeds optimizer with monotonic score and finite termination |
| 45 | `ExactOracle.lean` | 36–37, 44 | Enumeration oracle and optimality certificates; optional bounded-state DP |
| 46 | `RobustPrediction.lean` | 37–41, II: ChannelOrder | Margin certificates, score perturbation and bounded-regret implications |
| 47 | `CrossCorpus.lean` | 46 | Mixture robustness, held-out prediction scoring, development/target separation |
| 48 | `ResourceEconomics.lean` | II: ResourceLimits, 39 | Total-cost and amortization break-even, Pareto dominance and feasibility |
| 49 | `MainResults.lean` | 36–48 as completed | Export verified flagships, examples, axiom and scope ledger |

**Core path:** 36–39, 44, 46, 48, 49. The derandomization, autoregressive entropy and graph-impossibility branches can run in parallel. Complete exact restricted-model results before attempting a correspondence theorem for a neural learner. The optional branches must not prevent exporting already proved core theorems.

## 2. Legal layouts and the reference predictive rule (36–37)

A document has an unchanged source prefix, a finite nonduplicated set of accepted token blocks with stable IDs and fixed typed link fields, and EOS. A legal layout permutes complete blocks without altering their contents or the source. If a grammar imposes ordering constraints, explicitly restrict the finite candidate family; for the reference RSE format stable IDs make arbitrary block permutations decodable. Selection and accepted-parent placement are fixed before optimization; traversal order must not feed back into the selector. Include delimiters, IDs and links in block lengths. Prove that the output is an invertible encoding of the same records and an exact token multiset permutation; a bag-of-tokens identity alone is not enough to establish semantic equivalence. Keep the same truncation/packing/reset policy, or forbid truncation in the comparison.

For each dependency unit `e`, let `P_e(σ)` be the nonempty set of token positions needed to recover it (include identity and metadata unless public). The unit may be a hyperedge, not only a pair. For a document of length `L` and window length `1 ≤ W ≤ L`, let legal starts be `0,...,L-W`. For uniformly sampled starts define

```text
p_e(σ,W) = max(0, min(min P_e,L-W) - max(0,max P_e-W+1) + 1)/(L-W+1).
```

Use integer arithmetic inside the numerator. If a nominal window exceeds L, use W'=L; if there are no eligible dependencies, define the document score as zero and report its frequency. Use a public window mixture `λ(W)` and normalized nonnegative dependency weights `a_e` (sum 1 on each nonempty document). Define

```text
V(σ) = Σ_W λ(W) Σ_e a_e p_e(σ,min(W,L)).
```

Average document scores under a fixed public distribution (uniform documents in the reference). The practical default is unit weights for distinct directed lexical links between emitted records, treating each link's two whole blocks as its required set, and the equally weighted nominal window grid `{32,64,128,256}` in tokens. Deduplicate ordered pairs; reverse links count separately only if present. Keep lexical and verified mechanism hyperedges as separate prespecified scores. This is a finite, deterministic **surrogate**, not a proved Transformer transfer predictor. A directed link score based on co-visibility is symmetric in the order of its endpoints; it does not represent directed autoregressive access. Later modules formalize that distinction.

Required exports:

```text
legal_layout_same_records
legal_layout_same_token_multiset
legal_layout_preserves_source_and_budget
hyperedge_hit_probability_exact
visibility_score_unit_interval
visibility_score_full_window_invariant
corpus_score_permutation_invariant_documents
```

Prove full-window invariance including `L=1`, boundary clipping, duplicate positions, empty graph convention, and nonempty record-block assumptions. Prove that the score is computable without invoking a model, labels, or optimizer training. For a finite candidate family, select its maximal score with deterministic lexicographic tie-breaking. Predict tree versus level by the sign of the difference; use a frozen dead zone `η≥0` and abstain inside it. No statistical interpretation of `η` follows from geometry alone.

## 3. Flagship A: exact predictive transfer law (38–39)

### 3.1 A mechanism-hyperedge class with exact access semantics

Let `q≥2`, `Θ_i` independent uniform elements of `ZMod q`, and `r_i≥2` distinct share positions per mechanism. For each mechanism in each fresh document independently sample `r_i-1` uniform masks. Set the final share to `Θ_i - sum(masks)` modulo q. Thus the sum of all shares equals the mechanism. Share positions and their IDs are public, and the complete records reveal all mechanisms regardless of serialization. Each local observation samples a window using a value-independent distribution and exposes the shares present. The same hidden Θ persists across observations; masks are fresh for every sampled document, including repeated layout draws. Different mechanisms have disjoint *share values* and independent masks. Shared metadata is public and independent of Θ. Do not extend this posterior theorem to arbitrary shared-mask graphs (Order II handles a different structured model), or to multiple windows cut from one already observed document with the same masks.

Prove that any proper subset of the shares for a mechanism is independent of that mechanism, by an explicit finite counting/bijection argument. Conditional on all observed windows and values, each recovered coordinate is known and all remaining coordinates are jointly independent uniform. Formalize exposure labels (which shares are seen) as part of the transcript; their distribution must be independent of the secrets. Prove the claim inductively for fresh observations. No unproved independence lemma may stand in for the count.

```text
proper_share_subset_uniform_independent
full_share_sum_recovers_mechanism
fresh_hyperedge_transcript_posterior
```

### 3.2 Derive a pretraining-free predictor of optimal delayed performance

Let `p_i(σ)` be the probability a single fresh observation exposes all shares of mechanism i, obtained by the exact layout geometry or a public document/window mixture. After n independent observations and before the test query, reveal a task weight vector `w` on coordinates; the prediction target for query i is Θ_i, or an invertible transformation of it known from the task. The query i is sampled only after the label phase. Exact label oracle: a call for i reveals Θ_i, and nothing else. At zero labels,

```text
A*(σ,n,0,w) = 1 - (1 - 1/q) Σ_i w_i (1 - p_i(σ))^n.
```

For n≥1 and nonnegative weights summing to one, define `Φ_n(σ,w) = Σ_i w_i [1-(1-p_i(σ))^n]`. Then the accuracy difference between two layouts is exactly `(1-1/q)(Φ_n(σ1,w)-Φ_n(σ2,w))`. This is a **before-training winner rule**, not just an existence separation. For n=0 all layouts tie and baseline accuracy is 1/q. At n=1 it reduces to weighted visibility. For n>1, do not replace the saturated exposure score by the linear sum without proving preservation of rankings. In the practical manuscript the downstream objective is withheld: use a declared prior over task weights or uniform weights when selecting layouts, then evaluate each realized task. Exact per-task prediction given w is a theorem about a known evaluation law, not permission to use held-out labels or target-task details in the optimizer.

For k>0, condition on recovered set R and choose up to k highest-weight unknown coordinates. Prove the adaptive optimum, including that no other history-dependent policy beats it in this model. Then integrate over the law of R. Marginal hit probabilities alone generally do not determine this value: prove inclusion-exclusion for the joint hit distribution, or import Order II. Use a finite exact algorithm to calculate `K*(σ,n,a,w)` for target a, with an explicit unreachable state. Show a fixed target accuracy or label threshold can be predicted before fitting any model in this class. A prior mixture of tasks has expected risk linear in task weights for k=0; for k>0 apply the task-conditioned optimal policy before averaging, not an unproved average-weight replacement.

```text
hyperedge_zero_label_layout_law
predictive_order_sign_exact
hyperedge_adaptive_topk_optimal
hyperedge_label_requirement_exact
prior_averaged_zero_label_rule
```

**Flagship A:** `predictive_order_sign_exact`. Supply fixtures where tree wins, level wins, and both tie. For example, use two ordered roots r1,r2 with unique children c1,c2; subtree emits r1,c1,r2,c2 and level emits r1,r2,c1,c2. For aligned windows of two record slots and uniform starts within this four-record suffix, the pair {r1,c1} has hit probabilities 1/3 and 0, while {r1,r2} has probabilities 0 and 1/3; uniform weights over these two mechanism units give a tie. These are separate masked mechanism-record worlds (the second pair need not be a lexical link). Verify the actual RSE serializers and, for full-token windows including the unchanged prefix and EOS, recompute the hit probabilities using the token-level formula. Do not label arbitrary permutations as traversals. State which required dependencies are encoded by the mechanism records versus merely co-occurring lexical links. Show that no labels or target model training enter the exact score. This target generalizes Order II's pair theorem and focuses it on predictive selection of the winning order.

## 4. Flagship B: directed predictive loss and the limits of topology (40–41)

### 4.1 Autoregressive access is not undirected co-visibility

For a finite random document `Tσ`, a predictor sees absolute position, the last W previous tokens (and a retained prefix only if specified). Let `C_t` and `D_t` be retained and discarded history. The exact excess optimal summed log loss over the unrestricted optimum is the sum of `I(T_t;D_t | C_t, L≥t) Pr(L≥t)`. Import the corresponding proof from Order I, including EOS. A directed witness for a value token t is a set of preceding positions that suffices to determine its conditional distribution. Do not use later tokens as context. Model an exact subclass where, for each value-token prediction event, all witness positions retained implies conditional entropy `h_good(t)`, and all other legal histories give conditional entropy `h_bad(t)` in expectation conditional on the public access pattern. State these entropy assumptions explicitly; prove them in at least one actual finite distribution (e.g. an independent uniform target formed by summing independent masks, with all masks necessary). If each value is emitted once and all fixed metadata is predictable from position, the optimal loss is the sum of these two cases. With a static layout, the visibility indicator is deterministic at each event; for public random layouts/context policies integrate over the public pattern. For layouts in which witnesses can occur after the target, the witness-based subclass must separately establish the same entropy law or exclude that layout. If earlier targets can reveal missing masks, the entropy premise may fail. Require a proof of conditional sufficiency, not a graph assertion.

```text
directed_witness_visible_iff
bounded_loss_excess_sum
witness_class_loss_exact
witness_class_layout_sign_exact
```

Do not infer delayed transfer from reduced suffix loss. In the neural experiment report both. An exact rule for optimal restricted prediction does not imply an optimal gradient-based training policy.

### 4.2 Impossibility and interaction

Prove that a topology-only rule cannot universally select the better of two orders over all distributions consistent with a nonminimal dependency graph. Construct four record positions, W=2, orders `[a,b,c,d]` and `[a,c,b,d]`. Use the same public graph containing both possible dependency edges `(a,b)` and `(a,c)`. In world 1 the secret is shared by a,b; c,d are independent masks. In world 2 it is shared by a,c; b,d are independent masks. The nonselected edge is a candidate relation, not an information-bearing dependency. The exact one-window posterior theorem reverses the preferred order. This proves nonidentifiability from an unweighted candidate graph; it does **not** establish the same result if the graph contains only known faithful causal dependencies with fully specified mechanisms. For that stronger claim construct a separate faithful-distribution counterexample with explicit distributions, or leave it open. A rule may use graph plus verified mechanism weights and channel specification.

Prove a synergy counterexample: independent uniform bits U,V with secret `Θ=U xor V`. Individual mutual informations with Θ are zero, joint information is one bit. Therefore summing pairwise information scores cannot generally recover the value of jointly exposed mechanisms; hyperedges are necessary for such a surrogate family. Also construct two layouts for n>1 whose weighted linear exposure ranking disagrees with the saturated score, or exhibit a finite rational hit-probability example and label it abstract if not realized by legal layouts. Example equal weights, hit vectors `(1,0)` versus `(0.45,0.45)`, n=2: linear prefers the first, saturated prefers the second. Prove exact inequalities and do not misidentify them as actual token layouts without construction.

```text
topology_only_predictor_not_universal
xor_information_synergy
linear_visibility_not_saturated_ranking
```

## 5. Flagship C: certified layout algorithms (42–45)

### 5.1 Random-layout benchmark and deterministic approximation

In the equal-length abstract record model with m records, a uniform permutation, and a fixed contiguous window of w record slots (`1≤w≤m`), an r-record dependency is fully visible with probability

```text
C(w,r)/C(m,r)
```

(with zero numerator for r>w). This is also the expectation of the uniform-start hit score over permutations, because every fixed window has the same uniformly random set of identities. Derive it by counting subsets/permutations. For nonnegative weights summing to one and a public mixture of window sizes, compute `B_rand = Σ_w λ(w) Σ_e a_e C(w,|e|)/C(m,|e|)`. At least one permutation has score at least this bound. For each partial placement, compute the conditional expectation of the final score by finite combinatorics: a required vertex already placed outside a particular window forces zero; otherwise the remaining r' required vertices must land in its u unfilled slots among M unfilled positions, with probability `C(u,r')/C(M,r')`. When M=0 handle the deterministic case explicitly. Choose the next identity with maximal conditional expectation. Prove the averaging identity over possible next placements and induction to a complete permutation with score ≥ `B_rand`.

This gives a deterministic, certified baseline guarantee, and since OPT≤1, a weak multiplicative approximation factor of `B_rand` when positive (score ≥ B_rand·OPT). Report the factor's dependence on window width and maximum hyperedge size; it can vanish as m grows. This is not a strong constant approximation theorem. The model assumes unit record slots or equal token blocks with compatible aligned windows, not arbitrary unequal token lengths. The full token-level reference uses Module 44 instead. For variable-length blocks, an exact conditional expectation by enumeration is possible but may be factorial; no polynomial-time claim without a proved algorithm and cost model.

```text
uniform_permutation_hyperedge_probability
random_layout_expected_score
conditional_expected_score_partial_layout
derandomized_layout_at_least_random
weak_approximation_factor
```

For the polynomial finite arithmetic implementation, count loops over candidate placements, dependencies and windows (a naive polynomial bound suffices); distinguish arithmetic operations from bit complexity. Use exact rationals and show the implementation returns the same score as the mathematical objective. A stronger approximation guarantee, or an optimality theorem for bounded treewidth/paths, is a stretch target only with a precise graph class and proved recurrence. An optional hardness result: for unit records, W=2, uniform positive edge weights on an undirected graph, maximizing the number of adjacent graph edges reaches m-1 iff a Hamiltonian path exists. Prove the equivalence first; call the decision problem NP-hard only after supplying a correct polynomial reduction from the known problem and a source/theorem for that problem's hardness.

### 5.2 Actual RSE optimizer and exact oracle

Reference organizer uses legal serialized blocks, not record generation. Compute the surrogate in Module 37. Seed candidates: canonical subtree and level, canonical stable-ID order, fixed-seed random permutations, and a deterministic graph baseline (degree-ordered BFS or reverse Cuthill–McKee with specified tie rules). Choose the highest-scoring seed, breaking ties by lexicographic ID sequence. On that seed perform adjacent-block swaps, choosing the lexicographically first maximal strict gain; terminate at no positive move or a public iteration cap. Return the resulting layout, which scores at least as high as every original seed. This matches the manuscript. Refining every seed is a separately specified alternative, not the reference policy. No target model gradients, held-out task labels, or corpus-dependent tuning enter the frozen rule. Use an optimizer family independent of subsequent test results.

Prove legality and exact token-multiset preservation at every step, score nondecrease, finite termination for uncapped strict improvement on the finite candidate family, and score at least every input seed. If capped, do not claim local optimality. If uncapped, prove adjacent-swap local optimality only. Construct a local optimum not globally optimal, or use an exhaustive executable search to find a counterexample and then prove its finite values. Enumerate all permutations for small m as an exact oracle, tie-break deterministically, and report certified surrogate gap `OPT - achieved`; this certifies score, not downstream accuracy. Do not claim arbitrary local search has a good approximation ratio. Optional: derive a DP for equal slots with objective summing weights of pair/hyperedge completions when their last vertex is added within the current window. State `(used subset, ordered suffix of length W-1)` with positions; reward for a completed hyperedge is its weighted count of containing windows given its min/max positions and boundary clipping. Prove optimal substructure and exact equality with enumeration; state exponential complexity and handle window mixtures via maximum retained suffix. If boundary dependence requires more state, add it rather than claiming an incorrect DP.

```text
optimizer_preserves_rse_encoding
optimizer_score_ge_each_seed
strict_local_search_terminates
uncapped_optimizer_adjacent_local_optimum
enumeration_oracle_global_optimum
optimizer_certified_surrogate_gap
```

**Flagship C:** both a formally verified pretraining-free optimizer for actual variable-length RSE blocks and a nontrivial certified algorithmic guarantee for the specified equal-slot family. Compare them without transferring the latter's approximation guarantee to the former.

## 6. Flagship D: robust prediction and portability (46–47)

Separate score `S` from a bounded performance functional `U`, e.g. expected frozen-backbone accuracy at matched budget. If `|U(σ)-(a+b S(σ))|≤ε` uniformly over a declared finite family, with b>0, then selecting an exact score maximizer incurs performance regret at most 2ε. For an approximate maximizer with score gap ≤δ, regret ≤bδ+2ε. A pairwise predicted difference of magnitude greater than `2ε/b` has the correct sign. Prove by explicit inequalities. These are **conditional certificates**, not a theorem that Transformers satisfy the approximation premise. If calibration estimates ε empirically, give a separately valid uncertainty statement; never claim a uniform bound on unseen corpora from finite development agreement alone.

Derive score robustness: for normalized weight distributions w,w' and visibility values in [0,1], `|S_w-S_w'|≤TV(w,w')`; same for window mixtures. With score perturbation ≤δ uniformly, an ordering margin greater than 2δ is robust. For the saturated term, `|[1-(1-p)^n]-[1-(1-p')^n]|≤ n|p-p'|` by factorization for n≥1. Give bounds for a jointly perturbed task and channel, and avoid double-counting uncertainty if using a coupling. If selecting for a set of possible task/window weights, formalize robust maximin score and regret over the finite candidate family, prove attainment and a simple lower bound from nominal score minus the uniform perturbation. An arbitrary new corpus changes the record universe: a distribution-robustness theorem must compare compatible indexed feature sets or explicitly state the coupling; do not pretend the same graph underlies every corpus.

```text
surrogate_regret_bound
surrogate_margin_sign_certificate
weight_tv_visibility_stability
window_mixture_tv_stability
saturation_lipschitz
robust_layout_optimum_attained
```

**Portability protocol (empirical, not a Lean theorem):** freeze corpus splits, tokenizer, resolver, link typing, weights, window grid, candidate set, optimizer and tie/dead-zone rule on development families. A simple uncalibrated rule is the default; any calibrated variant must be frozen separately. Hash predictions for new independent corpus families *before training either target order*, with fixed model scale, compute/label budget and evaluation panel declared. Predict signs and optionally calibrated gaps; record ties and abstentions. Compare to always-tree, always-level, majority-development sign, random, token-distance/minimum linear arrangement, reverse Cuthill–McKee or degree BFS, and a strong development-selected fixed baseline. Graph heuristics must use the same records and budgets. Report coverage, unconditional correct/wrong/tie rates, accuracy conditional on non-abstention, signed regret versus the actual best measured order, and uncertainty across independent corpus families and paired training seeds. Treat practically negligible differences as a predeclared tie; report continuous observed gaps regardless. Do not turn noise into labels by post-hoc threshold choices. For real held-out corpora use independent family splits; do not claim generalization from held-out permutations of a single corpus. If deriving a concentration bound for sign accuracy, state IID/exchangeability assumptions and prove or import the bound for the actual sampling unit; no theorem under arbitrary domain shift. In the manuscript, explicitly report failures and distinguish optimizer benefit from winner-prediction success.

## 7. Flagship E: practical resource break-even (48)

Define an end-to-end ledger for pipeline p with fixed performance target and maximum budgets. Include definition-bank construction/verification, teacher generation, sense resolution, record selection, layout optimization, serialization, storage, target model training, evaluation and downstream labeling/readout. Use common units only after explicit nonnegative unit prices or a common measured energy/currency unit; report the raw resource vector as well. Pretraining FLOPs and GPU time are not interchangeable. Treat shared costs consistently, report from-scratch and amortized cases, and keep research-only pilot/search cost separate from deployment cost, reporting both. Do not assign zero cost to externally supplied banks without also disclosing upstream costs or unknowns. Include inference cost if claiming deployment-wide savings (RSE has unchanged inference input in the core method, but model size might differ).

For one baseline and optimized pipeline, let `F` be the incremental reusable upfront cost; `S` the per-use *net* cost saving after all non-amortized costs, for runs meeting the same target. With a reuse count r≥1, net saving is `r S - F`. If F≥0 and S>0, weak break-even occurs at the least integer r≥1 with r≥F/S, and strict savings at r>F/S. Prove integer rounding and all boundary cases; S≤0 and F>0 imply no break-even. If costs differ by task, use cumulative sums rather than a constant amortization claim. If a pipeline never reaches the target under the cap, mark infeasible/censored; do not assign a fictitious cost or treat censoring as actual target achievement. Prove Pareto dominance if all comparable resource components are no greater and at least one strictly smaller. Show that one compute saving alone need not imply lower total cost when preprocessing or labels are expensive.

```text
net_saving_identity
amortized_weak_break_even
amortized_strict_break_even
nonpositive_saving_no_break_even
pareto_cost_dominance
unreached_target_not_comparable_as_attained
```

For the restricted channel, combine the exact label/exposure curves with a nonnegative price vector and finite grid to obtain a certified resource-minimizing policy. Use explicit finite feasible set, exact oracle, and tie rules. This is a genuine optimization theorem for the specified learner; neural target attainment and cost curves must be measured, not inserted as assumptions and announced as results.

## 8. Main exports, verification, and scientific stopping rules (49)

| Priority | Flagship target | Meaning |
|---|---|---|
| 1 | `predictive_order_sign_exact` | A pretraining-free winner rule for independent masked-hyperedge worlds |
| 2 | `optimizer_preserves_rse_encoding`, `optimizer_score_ge_each_seed` | Executable organizer preserves information and cannot worsen the declared surrogate versus its seed set |
| 3 | `topology_only_predictor_not_universal`, `witness_class_layout_sign_exact` | Necessary qualifications and a directed predictive-loss theory |
| 4 | `derandomized_layout_at_least_random` | Certified deterministic construction in the equal-slot subclass |
| 5 | `surrogate_regret_bound`, `surrogate_margin_sign_certificate` | Conditional bridge from a validated surrogate to decisions, not a proof of neural transfer |
| 6 | `amortized_weak_break_even` and restricted resource optimizer | Explicit economic conditions for useful adoption |

Completion requirements: pinned Lean project, `lake build`, CI, no `sorry`/`admit`/custom axioms, `#print axioms` for each flagship, exact finite fixtures (including both order preferences, ties, empty graph, budget edge, full window, unequal blocks, q=2, zero labels, unreachable targets). For each theorem record assumptions, proof status, model-to-experiment correspondence and counterexamples. Link mathematical functions to the executable Python organizer by a refinement proof before claiming Python verification. Keep source and fixtures versioned. Do not claim that a tested example is a theorem or that a theorem about a restricted learner is a result about Transformers. Formalization itself does not establish novelty; compare to existing graph layout, curriculum/data ordering, causal abstraction, and statistical decision theory before submission.

## 9. Relationship to the manuscript and collaboration

The revised manuscript adds a predictive-order protocol and a proposed optimizer while leaving the reference RSE transformation, exact dog/cart fixtures, enrichment/selection/order comparisons, original propositions, and delayed diagnosis intact. Treat this order as a research program. Integrate only actually verified declarations into the eventual results section. Record preliminary analysis and failure cases as well as positive evidence. The strongest empirical milestone is a timestamped prediction on an unseen corpus, followed by replicated training that confirms or rejects it at matched compute. The next milestone is a positive end-to-end saving across independent corpora/tasks/scales. Coordinate attribution and public release with the researcher whose latent-learning proposal inspired the project; the new method is a proposed extension, not an agreed collaboration or authorship arrangement.

Related work to audit: Díaz, Petit and Serna, *A survey of graph layout problems*, ACM Computing Surveys 34(3), 313–356 (2002), https://doi.org/10.1145/568522.568523; Dini et al., *On the impact of pretraining data ordering in transformer encoder- and decoder-only language models*, Knowledge-Based Systems 342, 115850 (2026), https://doi.org/10.1016/j.knosys.2026.115850. The latter studies ordering of examples/curricula, not the specific fixed-record within-document comparison specified here. Neither citation establishes novelty of RSE or the proposed organizer.
