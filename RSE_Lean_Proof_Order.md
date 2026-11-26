# RSE Lean 4 — Formal Research and Implementation Order

**Project:** From Words to Worlds: Recursive Semantic Expansion for Latent Learning in Language Models  
**Objective:** establish a machine-checked theory connecting information-preserving organization, restricted computational access, and the amount of supervision needed for a previously unspecified objective.  
**Status:** proof specification, not a completed Lean development. The new separation results below are proposed theorem targets, not verified results or established novelty claims.

## 0. Governing instructions

Implement in the order below. Do not stop after verifying the existing manuscript. The flagship contribution is a rigorous **latent-learning separation theorem**: two invertible presentations of the same experience induce different downstream label requirements for a precisely specified learner.

- Use Lean 4 and mathlib; pin the exact toolchain and mathlib revision. Verify the actual API before choosing imports. All theorem names below are proposed names, not existing library declarations.
- No `sorry`, `admit`, custom axioms, opaque assumptions equivalent to the conclusion, or numerical testing presented as a universal proof. Inspect `#print axioms` for the flagship theorems; document accepted standard Lean axioms and any evaluator trust assumptions. Prefer kernel-checked proofs; separate executable regression tests from theorem proofs.
- Start with finite types, explicit finite probability laws, rational counting, and finite sums. Introduce real logarithms and entropy only after the combinatorial statements work. Do not depend on a large general measure-theoretic library unless necessary.
- Keep definitions of world, observed stream, observation channel, learner, and downstream objective separate. Prove lower bounds over all learners in the specified access class, including randomized and adaptive label queries where claimed.
- Distinguish an abstract proof from a proof about the actual Python implementation. A Lean implementation plus conformance tests is not a proof of Python refinement.
- Record exact assumptions, the scope of each conclusion, and unresolved lemmas. Do not assert implications for full-context Transformers, consciousness, symbol grounding, or empirical RSE performance.

## 1. Repository and dependency order

| Order | File / module | Required outcome |
|---:|---|---|
| 1 | `RSE/Core.lean` | Token, sense, record, bank, queue, graph and configuration definitions |
| 2 | `RSE/Selection.lean` | Executable breadth-first selection and invariants |
| 3 | `RSE/Serialization.lean` | Traversals, exact content equality, source preservation, decoding |
| 4 | `RSE/Fixtures.lean` | Exact agreement with frozen fixture outputs |
| 5 | `RSE/DepthBudget.lean` | Depth nesting and budget nonmonotonicity counterexample |
| 6 | `RSE/FiniteProbability.lean` | Uniform/product laws, independence, conditioning and finite decision risk |
| 7 | `RSE/Information.lean` | Information equivalence, entropy and Bayes loss (manuscript Proposition 1) |
| 8 | `RSE/BoundedHistory.lean` | Both directions of the bounded-window gap (Proposition 2) |
| 9 | `RSE/LatentWorld.lean` | Masked-mechanism world and two information-equivalent observation streams |
| 10 | `RSE/AccessSeparation.lean` | Accessible identification and inaccessible-channel indistinguishability |
| 11 | `RSE/DelayedTransfer.lean` | Exact downstream label-accuracy curve, lower bound and attaining policy |
| 12 | `RSE/SampleComplexity.lean` | Finite-exposure upper bounds, label savings and scaling separation |
| 13 | `RSE/CausalWorld.lean` | Simulator semantics and invertible single-site interventions |
| 14 | `RSE/Interchange.lean` | Exact and approximate shared interpretation (Proposition 3) |
| 15 | `RSE/CausalComposition.lean` | Conditional multi-site abstraction and counterexamples |
| 16 | `RSE/Limits.lean` | Full-access equivalence, grounding/access limits and non-universal ordering |
| 17 | `RSE/Results.lean` | Public theorem exports, axiom audit and reproducibility index |

The algorithmic and information branches are prerequisites for the manuscript claims. The new finite-counting separation (9–12) can proceed independently of difficult entropy API work once module 6 is complete. The causal branch (13–15) can proceed in parallel after the finite-probability foundation. If resources are limited, finish the flagship theorem rather than adding speculative abstraction generalizations.

## 2. Phase I — Verify RSE as an executable primitive

### Core specification

Use the latest manuscript, `From_Words_to_Worlds_RSE_Fixture.tex`, Algorithm 1, and the `rse_fixture_v1` configuration as the source of truth. Model a bank entry as an ID, a complete independently encoded record block and an ordered list of linked IDs. Model the resolver as a deterministic function from source text to ordered root IDs. For generic theorems, abstract the tokenizer and resolver with explicit well-formedness conditions; the miniature fixture instantiates these conditions.

The operator is:

```text
RSE(s, K, N, b, order) = sourceTokens(s) ++ serialize(select(s,K,N,b),order) ++ [EOS]
```

Select roots left to right using a FIFO queue, with roots at depth 1. Reject missing IDs, already accepted IDs, overdepth candidates and records too large for the remaining budget. Only an accepted record below the depth limit enqueues its children. Preserve first accepted parent, acceptance order, and all intrinsic links, including links to records that were not emitted. Count all record tokens; reserve EOS separately. Effective auxiliary budget is `min(b, contextLimit - sourceLength - 1)` after validating source length. No truncation or reordering to fill the budget.

### Required theorems

| Proposed theorem name | Exact guarantee |
|---|---|
| `select_terminates` | Finite roots, finite links per bank entry and bounded depth imply termination. Use a well-founded potential or explicitly sufficient finite fuel, and prove fuel is not exhausted while work remains. |
| `select_budget_safe` | Sum of lengths of accepted complete blocks is at most effective auxiliary budget. |
| `select_depth_safe` | Every acceptance has depth in `1..N`. |
| `select_nodup` | Accepted IDs are pairwise distinct. |
| `select_provenance` | Every accepted ID is reached through an accepted parent chain ending in a resolved root, following bank links. |
| `select_parent_acyclic` | Every parent was accepted earlier; accepted parent links form an acyclic forest. |
| `select_skip_no_children` | A rejected occurrence produces no child enqueues; a budget rejection does not stop processing the remaining queue. |
| `select_deterministic` | A fixed well-formed configuration has unique output (functional or relational specification agreement). |
| `traversal_perm` | Tree, level and canonical order each visit every accepted ID exactly once. |
| `serialize_token_multiset` | Serializations have identical token multisets and lengths. |
| `serialize_decode_records` | Given the fixed configuration and valid source, each encoding decodes to the same selected ID-to-record map and intrinsic links. Distinguish record content from traversal metadata. |
| `rse_preserves_source` | Output starts with the unchanged source token sequence. |
| `rse_context_safe` | Valid outputs fit the context limit including EOS. |
| `rse_zero_depth` | Output at depth zero is exactly the source tokens followed by EOS. |

Prove parsing using atomic reserved delimiters and escaping or a verified self-delimiting token grammar. Equal token multisets alone do **not** imply lossless decoding of records or information equivalence. Show both separately. If proving recovery of first-parent metadata, reconstruct it from resolved roots and accepted graph by replaying the relevant BFS ordering, or explicitly include it in the decoded object. Do not assume recovery from a multiset alone.

### Fixture acceptance tests

Read the actual `config.json` and `fixtures.json`. Generate Lean data reproducibly from the frozen configuration, record its hash and compare all expected token IDs, accepted IDs, order, budget and events for tree/level/canonical modes. Include the dog example (46 auxiliary / 50 total), cart, depth zero, and skip-long-accept-short case. Test cycle, duplicate, missing-bank and context cap cases as appropriate. Match the Python closed-vocabulary and input error conventions. If the generic Lean API differs, document the adapter and prove the adapter properties separately.

### Depth versus budget

Prove `select_depth_prefix` (and hence `select_depth_subset`): with fixed source, bank, resolver, encoding and effective budget, raising maximum depth from N to N+1 preserves the earlier acceptance sequence as a prefix. Reason: FIFO processing visits shallower candidates before newly enabled deeper ones. The claim is about accepted IDs and their blocks, not a prefix of the final tree serialization.

Prove `budget_not_monotone`: exhibit a bank with two independent root records of costs 8 and 5, in that order. Budget 5 accepts the second; budget 8 accepts the first and skips the second. Use an abstract cost model or construct legal encoded blocks of those costs. Thus record sets need not be nested as budget rises. Prove total consumed tokens remain bounded, not that consumed tokens or semantic usefulness must increase monotonically with budget.

## 3. Phase II — Formalize information and computational accessibility

### 3.1 Finite information foundation

Define entropy, conditional entropy, mutual information, and expected log loss for finite laws (natural logarithms, zero-mass convention, positive probabilities on supported outcomes). Prove or reuse checked versions of:

- Conditional entropy invariance under a bijection, including bijections indexed by the conditioning variable.
- Conditional mutual information invariance under lossless encodings.
- Chain rule and nonnegativity of conditional mutual information.
- Bayes log-loss optimum via Gibbs/KL inequality, or an equivalent finite proof, including zero-probability cases and EOS.

Separate conditioning on a known fixed bank from a law over unknown libraries. If expansion is a deterministic function of the observed prefix and a known bank, the conditional information supplied beyond those variables is zero. A finite learner can still benefit from explicit presentation. Do not confuse this with extra information from an auxiliary source unknown to the learner.

### 3.2 Manuscript Proposition 1 — Information equivalence

For B = factual prefix, M = selected linked records, and S_tree / S_level = invertible serializations conditional on B (and any needed fixed configuration), prove:

```text
I(Q; S_tree | B) = I(Q; S_level | B) = I(Q; M | B)
BayesSuffixLoss(tree) = BayesSuffixLoss(level) = H(M | B)
```

Extend to conditioning on depth, and to joint matched corpora with a shared random library by using joint invertibility and the appropriate corpus law. Distinguish summed per-document loss from normalized per-token loss. Include EOS in the chain rule. Prove that fixed-weight causal-decoder prefix losses coincide under identical prefixes and masks if the predictor is a function of preceding tokens only; gradient equality is optional and requires differentiability and identical weights/normalization.

### 3.3 Manuscript Proposition 2 — Bounded-history separation

Define a predictor that sees only absolute position and the preceding W tokens, not a persistent state or entire earlier prefix. For a variable-length sequence, weight each conditional loss by the probability of reaching that position.

Prove the exact access penalty:

```text
H(T_t | C_t) - H(T_t | C_t,D_t) = I(T_t;D_t | C_t)
```

For the manuscript's seven-record tree, with a two-record value window, formally calculate the losses after the common initial records V,A:

| World | Tree suffix loss | Level suffix loss | Difference (level − tree) |
|---|---:|---:|---:|
| Independent uniform leaves, additive gates mod q | 3 log q | 4 log q | +log q |
| Fixed zero leaves, independent uniform child offsets | log q | 0 | −log q |

Use `ZMod q` or a finite equivalent; q ≥ 2, no primality assumption. Include fixed headers, common prefix, and terminal token in the full statement. In the second world the offsets are random under the stated document distribution, not public constants the predictor already knows. Prove the uniform conditional distributions by counting or finite bijections, then lift to log loss. Verify that the window actually discards the stated dependencies.

This proves a restricted **prediction-loss** separation, not a sample-complexity or downstream-transfer separation. The next phase supplies those independently.

## 4. Phase III — Flagship: a formal latent-learning separation

### 4.1 Construct a minimal, exact world

Let `d ≥ 1`, `q ≥ 2`, and `W ≥ 2`. A shared hidden library is a uniform independent vector θ in `(ZMod q)^d`. On each fresh document, draw independent uniform masks X_i and emit the values:

```text
Y_i = X_i + θ_i (mod q), for i = 1,...,d.
```

Represent X_i and Y_i as distinguishable indexed records, with public deterministic metadata and no hidden information in IDs or lengths. Use constant dummy records as padding. Begin with the simplest model where each tagged value is a single symbol in a finite alphabet; any token-level lifting must preserve the claimed window distances.

Construct two sequences from **exactly the same records**:

- **Local**: X_i and Y_i are adjacent for every i; padding is placed outside the paired values as needed.
- **Dispersed**: all X_i, then at least W dummy symbols, then all Y_i. No contiguous window of at most W symbols contains both records of any pair.

Use exactly the same number of dummy symbols in both sequences. Specify deterministic orders and equal lengths. These are abstract information-matched local/dispersed serializations, not automatically Algorithm 1's tree/level traversals. An optional bridge lemma can realize the construction using a particular RSE graph, but must prove that the actual traversal rules produce it. Without that bridge, describe this as an abstraction of the RSE principle.

### 4.2 Specify the pretraining access model before proving anything

The restricted learner receives one window of length W from each **independent fresh document**, with the same position-sampling law in both arms. It may know the sampled position, record identities, sequence length, encoding and all public metadata. It may retain all received windows, compute arbitrarily on them, and use private randomness independent of θ. It may not obtain two windows from the same document, inspect full documents, access the hidden library, or receive correlated masks. The sampler must not select positions using θ or unseen document values. For the first theorem use independent uniform valid starts (sequence length at least W); a stronger adaptive-start result is optional.

This restriction is an observation channel, not a claim that a sliding-window Transformer trained on a complete document obeys it. A learner allowed to aggregate multiple windows of the same document can reconstruct pairs, breaking the lower bound. Explicitly model this in the limits phase.

### 4.3 Prove information-equivalent full documents

- `local_disperse_perm`: the two full documents are permutations of identical records.
- `full_document_recovers_library`: either full document determines θ via Y_i − X_i for every i.
- `full_information_equal`: both full documents have exactly the same information about θ and any query conditioned on public metadata. If θ is uniform and independent across d coordinates, each reveals d log q nats about θ.

### 4.4 Prove the accessible-channel upper bound

- `local_pair_recovers_mechanism`: any window containing X_i and Y_i identifies θ_i exactly.
- `local_pair_hit_positive`: for uniform valid starts, every i has a positive probability p_i of exposing its pair. Compute p_i from the actual sequence; define `p_min = min_i p_i > 0`.
- `local_all_recovered_bound`: after n independent fresh windows, a union bound gives

```text
P(some mechanism not recovered) ≤ Σ_i (1-p_i)^n ≤ d(1-p_min)^n.
```

- `local_zero_label_accuracy_bound`: after pretraining, use recovered mechanisms on a fresh query and uniform guessing otherwise. Bound expected accuracy from below by `1 - (1 - 1/q)(1-p_min)^n` (uniform test index); also give the all-mechanism high-probability statement.

Do not claim a finite random exposure guarantees recovery with probability one unless the sampling scheme enforces coverage. For a deterministic coverage variant, prove exact recovery after d pair-covering local observations under a common public schedule, provided the dispersed channel still satisfies the no-pair restriction.

### 4.5 Prove the inaccessible-channel lower bound

This is the key lower-bound obligation, not an assumption:

- `dispersed_no_pair`: no allowed window contains both X_i and Y_i for any i.
- `dispersed_window_uniform`: conditioned on any θ and allowed position, all visible nonconstant values are jointly uniform and independent of θ. Prove using independent masks and the fact that each visible index contributes at most one of X_i or X_i+θ_i.
- `dispersed_transcript_independent`: an arbitrary finite transcript of fresh independent windows is independent of θ. Prove factorization by induction; if extending to adaptive starts, condition on the prior transcript and independent randomness.
- `dispersed_posterior_uniform`: every positive-probability transcript leaves the full library uniformly distributed, so no downstream-free decision rule can infer a hidden coordinate better than 1/q on average.

The learner can have unlimited computation after receiving the restricted transcript. The information bottleneck is in the observation process, not an artificially weak decoder. This makes the impossibility claim strong **within the specified class**.

### 4.6 Introduce a new task only after pretraining

After the pretraining transcript is acquired and fixed, reveal a downstream objective parameter. Start with the explicit single-mechanism task: given a fresh uniform index I and value x, predict x+θ_I mod q. To make the delayed objective nontrivial, allow a post-pretraining revealed bijective output relabeling or invertible downstream composition from a prespecified family. The decoder knows the objective specification at this phase; it was not part of pretraining. Prove the basic case first, then lift to the family by bijectivity. A stronger diagnosis task or held-out compositions are optional new targets, not consequences of the basic theorem.

The downstream label oracle returns an exact answer for a chosen index/input, revealing one θ_i. Give both arms the same oracle and budget k (0 ≤ k ≤ d). Allow adaptive choices based only on available observations, prior labels and independent private randomness. The test index is fresh, uniform and independent; no test label may be queried after seeing the test index unless a different protocol is explicitly studied.

Prove by induction that, in the dispersed arm, every unqueried coordinate remains independent uniform conditional on the transcript and all queried indices/answers. Adaptive selection cannot reveal an unqueried coordinate. Thus the Bayes-optimal expected accuracy after at most k distinct-coordinate queries is

```text
A_disperse*(n,k) = k/d + (1 - k/d)/q.
```

The formula is independent of n. Prove both directions: any strategy is upper-bounded by this expression; querying k distinct coordinates and using the known answers or guessing achieves it. For repeated queries, use the number of distinct coordinates and show repeats cannot improve the bound. State the result under the uniform prior, not for every fixed library separately.

### 4.7 Formal theorem for label complexity

For target accuracy `a` in `[1/q,1]`, the exact dispersed-arm minimum label budget is

```text
K_disperse(a) = ceil(d * (a - 1/q) / (1 - 1/q)).
```

Prove the integer threshold and range (including boundary cases). For targets below chance, label requirement is zero. For any target `a < 1`, choose finite n so `1 - (1 - 1/q)(1-p_min)^n ≥ a`; then the local arm achieves target with zero labels. For `a = 1`, use the deterministic coverage variant or explicitly condition on complete recovery; do not claim finite IID windows guarantee perfect expected accuracy.

**Flagship theorem: `information_equivalent_latent_label_separation`.** For any q ≥ 2, d ≥ 1, W ≥ 2 and fixed accuracy a strictly between chance and one, construct the matched full documents and restricted pretraining channels above. Prove:

```text
full information(local) = full information(dispersed)
K_local(n,a) = 0                  for sufficiently large finite n
K_disperse(n,a) = ceil(d*(a-1/q)/(1-1/q))   for every n
```

Therefore the downstream label gap grows linearly with d for fixed q and a. Report the dependence of the local pretraining exposure bound on p_min and d; this is a downstream-label separation, not automatically a reduction in total compute. A clean finite-counting theorem plus this bound is the minimum ambitious result. The entropy corollary supplies the information-theoretic interpretation.

### 4.8 Stronger optional results — only after flagship verification

1. Prove exact local-channel accuracy conditional on the set of recovered mechanisms, including an adaptive downstream labeling strategy that prioritizes unrecovered coordinates. Derive a trade-off curve in n and k.
2. Establish lower bounds for more general window channels using a leakage parameter (e.g., probability of seeing a full pair or a bound on information about unqueried coordinates); derive the corresponding accuracy bound with a correctly proved decision-theoretic inequality.
3. Extend the construction to a family of downstream objectives sampled after pretraining, requiring multiple recovered coordinates (e.g., compositions over independent subsets). State the test distribution and oracle explicitly; prove rather than assume any new formula.
4. Realize a scalable locality separation for the actual subtree/level traversals of a well-formed RSE graph, preserving the same record multiset, token budget, and semantics. This bridge would make the theorem much closer to the implemented intervention.

## 5. Phase IV — Mechanistic understanding and causal reuse

### Causal simulator

Formalize the manuscript's finite binary-tree structural equations. Define a surgical intervention at a single node as replacing its local equation with a value, holding exogenous inputs and other mechanisms fixed. Prove `intervention_response_bijective`: along the unique path to an ancestor query, each gate is bijective in the affected argument with its sibling fixed, hence the composite response F_x is bijective. Explicitly require the intervened role to be on that path.

### Manuscript Proposition 3 — exact interchange

Given nonempty base/donor supports, a bijective response F_x for each base, donor activation h(d), donor value z(d), and patched prediction G_x(h), assume every tested pair satisfies:

```text
G_x(h(d)) = F_x(z(d)).
```

Prove existence and uniqueness of α **on the image of h on the tested donor support**, with `α(h(d)) = z(d)` and `G_x(h) = F_x(α(h))` for every tested base and donor activation. Show collisions in h cannot encode two distinct donor values under exact agreement. A simple witness is `F_x0⁻¹ ∘ G_x0` for any tested base x0. Do not claim a unique map on the whole activation space or an identified neural subspace.

### Approximate interchange

For finite independent base and donor laws and interchange error ε, prove:

```text
P(α(h(D)) ≠ z(D)) ≤ ε
P(G_X(h(D)) ≠ F_X(α(h(D)))) ≤ 2ε
```


Choose a base with donor-averaged error at most ε; then apply invertibility and the union bound under the common donor law. Prove the 1/q donor-independent baseline for a uniform donor value conditional on the base; prove the base-independent baseline under the explicitly balanced root context. Do not extend these statements to filtered challenge panels without new assumptions. Add a counterexample demonstrating why conditioning on successful or selected pairs can break independence or uniformity.

### Multi-site causal abstraction (stretch)

Define high-level world transitions and low-level transitions with a specified abstraction α. Prove an intervention commutation theorem under explicit local compatibility conditions:

```text
α ∘ lowLevelIntervention = highLevelIntervention ∘ α
```

A useful nontrivial target is a compositional theorem on an acyclic causal graph: if each node's abstracted update commutes with its high-level structural equation for all reachable parent configurations, and simultaneous interventions preserve the abstraction at targeted nodes, induction along a topological order gives agreement at every queried output. Extend to sequential interventions if closure and compatibility hold. For approximate local errors, prove an error bound under a stated coupling and union-bound conditions, not a universal guarantee.

Construct a counterexample where every tested single-site intervention agrees but a two-site intervention disagrees (e.g., an unobserved interaction activated only when two changes occur). This prevents treating Proposition 3 as proof of global mechanistic understanding. The stretch theorem is a sufficient-conditions result, not proof that the trained model meets those conditions.

## 6. Phase V — Limits and impossibility results

- **Full-access equivalence:** if encodings have computable inverse maps and learners may use them without cost, there is a simulation of every decision rule between the streams with the same statistical risk. No universal sample advantage follows solely from a permutation. If accounting for computation, include decoding cost instead of assuming it away.
- **Deterministic expansion:** conditional on source and a known fixed bank/configuration, deterministic expansion cannot add Shannon information. It can change access cost or inductive bias. Formalize this as a corollary of the finite information results.
- **Observation-channel counterexample:** allowing all windows from the same document can recover the full record pairs; the flagship impossibility relies on one independent fresh document per observed window.
- **Ordering is not universally optimal:** export both signs from Proposition 2. No general guarantee that deeper expansion, subtree order, or larger budgets improve downstream competence.
- **Semantic grounding limit:** if two worlds produce identical observed distributions but require different downstream answers, a learner using only those observations cannot distinguish them. Formalize a finite two-world lower bound if useful; do not claim a theorem about consciousness or the complete symbol grounding problem.

## 7. Definition of done and manuscript integration

### Required release artifacts

- Pinned Lean project (`lean-toolchain`, Lake configuration, manifest) with `lake build` succeeding from a clean checkout.
- Theorem index listing exact statement, assumptions, module, dependencies, and status for each result.
- Axiom audit for the main theorem, both bounded-history constructions, information equivalence and causal interchange. No unfinished proof hidden behind an assumed lemma.
- Executable fixture conformance report with source configuration hash, expected/actual token IDs and edge-case tests.
- Minimal README explaining setup, verification commands, and the distinction between proved results, empirical hypotheses, and optional targets.
- Manuscript table mapping theorem names to Proposition 1, Proposition 2, Proposition 3, and the new latent-learning separation. Include explicit observation-channel assumptions in any paper theorem.

### Completion gates

1. **Method verified:** selector, serializations, fixture conformance and boundary properties.
2. **Existing theory verified:** all three manuscript propositions with their exact scopes and both ordering examples.
3. **New theory verified:** full-information equivalence, dispersed transcript independence, optimal adaptive label lower bound and attaining strategy, finite local exposure bound, and scaling separation.
4. **Ambitious extension:** at least one additional meaningful theorem (e.g., actual RSE traversal bridge, multi-objective transfer, or multi-site abstraction), plus the corresponding counterexample or limitation.
5. **Publication:** independent literature audit, actual Lean artifacts, experimental results, and clear separation between mathematical learner model and Transformer behavior.

## 8. Central claim to aim for

> Equal information content does not imply equal accessibility under a restricted observation channel. In a constructed family of environments, organizing related records locally enables a learner to acquire reusable mechanisms before a downstream objective is revealed, while an information-equivalent dispersed presentation can require a number of downstream labels proportional to the number of mechanisms.

This is the research target, not an empirical finding or a verified theorem yet. It connects the Stanford researcher's latent-learning question (what is learned before an objective arrives, and how it becomes useful later) to a precise, falsifiable theory of information organization. RSE is the executable intervention; Lean supplies the scoped mathematical guarantees; Transformer experiments test whether an analogous phenomenon occurs in practical learning systems.
