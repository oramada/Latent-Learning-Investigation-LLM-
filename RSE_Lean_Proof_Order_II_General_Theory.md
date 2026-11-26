# RSE Lean 4 — Proof Order II: General Theory, Optimality, and Limits

**Project:** From Words to Worlds: Recursive Semantic Expansion for Latent Learning in Language Models  
**Companion:** `RSE_Lean_Proof_Order.md` (Order I)  
**Source protocol:** `From_Words_to_Worlds_RSE_Fixture.tex` and its frozen reference fixture  
**Status:** Advanced theorem specification; no new theorem in this document has been machine-checked or established as novel.  
**Purpose:** Move from a single constructive separation to a parametric theory of when the structure of information changes its accessibility, the supervision needed to use it, and the limits of causal reuse.

## 0. Research objective and non-negotiable scope

Order I establishes the verified algorithm, three manuscript propositions, the masked-mechanism separation, and scoped causal abstraction. Do not duplicate those developments. Order II builds a reusable mathematical framework that subsumes that separation and gives **upper and lower bounds, exact optimal policies in identifiable subclasses, layout-dependent scaling laws, and impossibility results**.

The central quantity is not a universal function of a semantic graph alone. Define a *model-dependent* label requirement:

```text
K*(G, sigma, N, b, W, n, P, Q, O, L, a)
```

where `G` is a record/dependency graph, `sigma` the serialization, `N` the maximum expansion depth, `b` the auxiliary budget, `W` the observation window, `n` the number of fresh pretraining observations, `P` the world and mask law, `Q` the delayed query distribution, `O` the label oracle, `L` the permitted learner class, and `a` the target expected accuracy. The pretraining token/observation budget is not the same as a FLOP or wall-clock budget. Introduce a separate computational-cost variable only when a cost model is defined.

The ambitious target is to derive computable expressions or tight bounds on this quantity for nontrivial families, with the information-equivalent comparison arising as a corollary. No claim is intended for arbitrary graphs, arbitrary learning algorithms, or full-context Transformers. Semantic organization is a presentation intervention; information supplied by recursive selection is a different intervention. Causal structure of a simulator is distinct from the lexical graph of a dictionary.

### Research discipline

- Import the verified definitions and theorems from Order I; if a required lemma is absent, implement and prove it before use. Use Lean 4/mathlib pinned to the same revisions.
- All names below are proposed declarations, not assertions about current mathlib APIs. Prefer finite distributions, exact counting and finite sums first; prove real/logarithmic corollaries after combinatorial results.
- No `sorry`, `admit`, custom axioms, conclusion-equivalent hypotheses, finite testing passed off as universal proof, or empirically estimated assumptions passed off as theorems. Audit `#print axioms` on every exported flagship theorem.
- State exactly what the learner sees, what it retains, when the task is revealed, how labels are chosen, and when the test query is sampled. Distinguish a fresh-window observation channel from an attention window in a Transformer trained on all windows of a document.
- Do not claim a proof of the actual Python implementation unless a refinement theorem connects its semantics to Lean. Do not claim a generalization bound for Transformers without proving a correspondence to the learner model.
- Use the term *functional understanding* only for precisely specified behavioral and interventional properties. No conclusion about consciousness, subjective experience or complete symbol grounding follows.

## 1. Dependency and execution order

Create a second namespace, e.g. `RSE.Advanced`, importing Order I. Module names are suggested. Independent branches can be developed in parallel once their dependencies compile.

| Order | Module | Depends on | Required deliverable |
|---:|---|---|---|
| 18 | `Advanced/DecisionProblem.lean` | I: FiniteProbability | Finite worlds, transcripts, delayed tasks, adaptive oracles, Bayes accuracy and label complexity |
| 19 | `Advanced/ChannelOrder.lean` | 18, I: Information | Simulation/garbling, exact equivalence, approximate dominance and lower bounds |
| 20 | `Advanced/Posterior.lean` | 18 | Exact posterior under arbitrary value-independent exposure of masked records |
| 21 | `Advanced/AdaptiveLabels.lean` | 20 | Optimal weighted adaptive-label theorem, attaining policy and exact expected accuracy |
| 22 | `Advanced/WindowGeometry.lean` | 20, I: Serialization | Window hit probability from positions, block span and boundary clipping |
| 23 | `Advanced/GraphLayout.lean` | 21–22 | Layout-dependent transfer bounds, optimality in a restricted layout family |
| 24 | `Advanced/CoverageScaling.lean` | 21–23 | Finite pretraining exposure, exact coverage laws, sample/label tradeoffs |
| 25 | `Advanced/TraversalBridge.lean` | 22–24, I: Selection | Actual tree/level traversal separation for an explicit legal record forest |
| 26 | `Advanced/GraphDifferenceWorld.lean` | 18, 20 | Shared-mask graph model, component-posterior theorem |
| 27 | `Advanced/GraphQueryOptimality.lean` | 26 | Exact graph query risk and optimal adaptive supervision under pair oracle |
| 28 | `Advanced/LinearChannels.lean` | 18–20 | Finite-field masked linear observations; quotient and affine posterior |
| 29 | `Advanced/LinearTransfer.lean` | 28 | Rank/row-span criterion, optimal delayed linear-query accuracy and label bounds |
| 30 | `Advanced/ObjectiveFamilies.lean` | 21, 27 or 29 | Objective family revealed after pretraining; multi-coordinate and multi-query transfer |
| 31 | `Advanced/RobustLeakage.lean` | 19–21, optionally 28 | Approximate observation models, TV decision bounds, information-theoretic limitations |
| 32 | `Advanced/RecursiveSelection.lean` | I: Selection, 22 | Selection coverage and separation from explicitly restricted direct retrieval |
| 33 | `Advanced/AbstractionComposition.lean` | I: CausalComposition, 18 | Compositional causal abstraction, counterexamples, robust reuse bounds |
| 34 | `Advanced/ResourceLimits.lean` | 19, 23–25, 31 | No universal order, full-access equivalence, exposure cost, finite-state extension |
| 35 | `Advanced/MainResults.lean` | all completed branches | Machine-checked flagship exports and audit of remaining scope |

**Core path:** 18–25 and 35. **Broader theory:** 26–31. **RSE and understanding extensions:** 32–34. Modules 26–29 are independent extensions after the common foundations; the graph branch does not need to wait for finite-field linear algebra. Do not let a difficult optional extension block export of the already proved core results.

## 2. Formalize the decision problem before the learning theorem (18–19)

### 2.1 Finite two-stage experiment

Let `Theta`, `T`, `Task`, `Query`, `Answer`, and `Action` be finite types. A prior `mu` draws a shared hidden world `theta`. A pretraining channel `C_sigma` produces transcript `t` conditional on `theta`. A task specification `u` is drawn independently of `theta,t` unless a different dependence is explicitly modeled; reveal `u` only after `t` is fixed. The label phase permits at most `k` adaptive oracle calls, chosen using `t,u`, previous responses and independent private randomness. Then a fresh test query `j ~ Q_u` arrives. No further label queries are allowed. The target is `f(theta,u,j)`. Start with deterministic exact label oracles.

Define the transcript posterior, conditional Bayes accuracy, expected optimal accuracy `A*(C,n,k,u)` and `K*(C,n,a,u) = min { k : A* >= a }` with `Option Nat` or extended natural numbers for unreachable targets. If optimizing over policies, use finite decision trees and prove attainment; do not silently assume an infimum is a minimum. Randomized policies are mixtures of deterministic strategies in this finite problem. For target accuracy 0 or at/below the no-label baseline, `K*=0`.

Required declarations:

```text
bayes_accuracy_finite
bayes_policy_exists
randomization_cannot_improve_bayes_accuracy
accuracy_monotone_labels
accuracy_monotone_exposure_when_prefix_retained
label_complexity_threshold_iff
```

### 2.2 A general information-access ordering theorem

Define garbling: `C2 = C1 >>= K` for a world-independent stochastic kernel `K` on transcripts. Prove for any common delayed decision problem (including adaptive labels):

```text
A*(C1,n,k,u) >= A*(C2,n,k,u)
K*(C1,n,a,u) <= K*(C2,n,a,u)
```

The proof is explicit simulation: a learner with `C1` can generate `C2` and run the other policy, reproducing the joint law including later labels. If two channels simulate each other, all finite bounded decision risks agree. Full invertible serializations with free decoding are a special case. Exact equality of mutual information alone is **not** sufficient for this decision-theoretic equivalence. Prove a concrete counterexample if useful.

Define directed approximate simulation error as the infimum of `sup_theta TV(C2(theta), K(C1(theta)))` over world-independent kernels. For any fixed feasible `K` with error `delta`, show `A*(C2) <= A*(C1)+delta` for accuracy in `[0,1]`; extend to any loss in `[0,1]` using contraction under the same downstream policy and oracle. Prove the finite TV variational or coupling lemma used. State the direction of simulation explicitly. This provides a general bound for near-equivalent access channels without confusing them with equivalence of complete documents.

Theorems: `garbling_accuracy_dominance`, `garbling_label_dominance`, `mutual_simulation_decision_equivalence`, `approximate_simulation_risk_bound`.

## 3. Exact general theory of masked-record accessibility (20–21)

This branch generalizes Order I's local-versus-dispersed example to **any** public, value-independent distribution of accessible record subsets.

### 3.1 World and posterior

Take `d >= 1`, `q >= 2`. Hidden mechanisms `theta_i` are independent uniform elements of `ZMod q`. In a fresh document, give mechanism `i` two distinguishable records:

```text
X_i = U_i
Y_i = U_i + theta_i
```

where each `U_i` is independent uniform across coordinates and documents. Public metadata, record selection masks, ordering and window starts are independent of hidden values, conditional on previously observed public history if an adaptive channel is studied. Every document exposes a subset of record positions once; all record values visible in that subset are retained. Multiple windows from one document may be modeled only as their joint union, not as fresh independent observations.

Let `S(t)` be the set of coordinates for which both records were visible in at least one *same* document. Prove:

```text
posterior(theta | t) = uniform over { theta : theta restricted to S(t) = recovered(t) }
```

For any positive-mass transcript, known coordinates are determined; all unknown coordinates remain independent uniform. For each observed record pair, the likelihood is either zero (inconsistent) or constant on the compatible worlds; a singleton record has constant likelihood for all worlds. Multiply across fresh documents and normalize by counting. For adaptive observation masks, condition on the preceding transcript; choices must not depend on inaccessible hidden data. Record identities, positions and selection events are part of the transcript and must not leak the hidden values.

Strengthen to `I(theta;T)=E[|S(T)|] log q` for the uniform prior. The expectation is over random observations, not a claim of deterministic recovery.

Theorems: `masked_transcript_likelihood`, `masked_posterior_factorization`, `unknown_coordinates_uniform`, `masked_access_information_exact`.

### 3.2 Weighted optimal label policy (first exact characterization)

A delayed task queries coordinate `i` with public probability `w_i >= 0`, sum `w_i=1`. The label oracle reveals one chosen coordinate, and the output for a query is a known bijection of `theta_i` (e.g. add a known input). No test index is known while buying labels. At most `k` labels may be requested. Allow arbitrary adaptive policies and private randomness.

Define `TopKWeight(U,k)` as the sum of the `min(k, |U|)` largest weights in the unknown set `U`. Prove the exact optimal conditional accuracy:

```text
A*(t,k,w) = 1/q + (1-1/q) [sum_{i in S(t)} w_i + TopKWeight(S(t)^c,k)].
```

Proof obligations: posterior invariance of unqueried coordinates under adaptive querying; no advantage from repeat queries; any terminal recovered set adds at most `k` coordinates; the top-weight policy achieves the upper bound; ties are resolved deterministically or shown irrelevant. For arbitrary public weights, this result is stronger than the uniform-coordinate formula of Order I. Average over transcripts for an exact expected accuracy curve.

For uniform queries, derive:

```text
A*(n,k) = 1 - (1-1/q)/d * E[(d-|S_n|-k)_+].
```

The expression is valid with correlated recovery events; do **not** assume the indicators of recovery are independent. Here the positive part is truncated natural subtraction or its real counterpart. Prove the exact `K*` as a finite threshold over this function. Add monotonicity and a conditional discrete diminishing-returns result for labels (the successive gains are the sorted remaining weights times `1-1/q`); expectation preserves this property.

Theorems: `adaptive_query_posterior`, `weighted_topk_optimal`, `expected_label_accuracy_exact`, `uniform_positive_part_formula`, `label_marginal_diminishing_returns`.

## 4. Geometry of semantic layout (22–24)

### 4.1 Exact visibility from token spans

Let a complete token document have length `L >= W >= 1`. Legal windows have starts `0,...,L-W`, with start probability `pi(s)`. For a required set of token positions `P_i`, define the valid-start set `V_i` of windows containing every required position. For a nonempty set with minimum position `l_i` and maximum `r_i`, derive:

```text
lo_i = max(0, r_i-W+1)
hi_i = min(l_i, L-W)
p_i  = sum_{s in [lo_i,hi_i]} pi(s)
```

Under uniform starts, `p_i = max(0,hi_i-lo_i+1)/(L-W+1)`. Implement arithmetic with integers or carefully justified truncated naturals. The empty interval has probability zero. Prove the formula for record blocks by setting `P_i` to all positions required to recover both records (or only their values if identity is independently accessible). Do not conflate whole-record visibility with observing one value token. If metadata is not recoverable from the observed tokens or public configuration, add it to required positions.

Define graph layout statistics: dependency span, hit probability, weighted visible coverage and union-bound exposure risk. For a known record layout they are computable from positions. Distinguish lexical edges from information-bearing mechanism edges.

Theorems: `window_contains_iff_bounds`, `uniform_hit_probability`, `span_exceeds_window_zero`, `interior_pair_visibility`, `layout_hit_monotone_window_under_compatible_sampler` (only if a coupling of window samplers justifies monotonicity; otherwise restrict to fixed starts or existence of a containing window).

### 4.2 Exact pretraining–label tradeoff and optimality

For independent fresh windows with a common distribution, `P(i not recovered after n)=(1-p_i)^n`. Combine with the weighted posterior theorem:

```text
A*(sigma,n,0,w) = 1 - (1-1/q) sum_i w_i (1-p_i(sigma))^n.
```

This is an exact graph-layout-to-transfer law for the masked-pair class. For any `k`, use the full distribution of `S_n`, not only the marginals. Define `p(T)=P(one window reveals no pair in T)`; for any subset `T`, `P(T subset of unknown_n)=p(T)^n`. Use inclusion-exclusion (or a finite dynamic program over subsets) to compute the full law of `S_n` and therefore the exact positive-part/top-k expression. Validate both derivations on small finite cases. The dynamic program can be exponential in `d`; do not claim efficiency beyond its proved complexity.

Derive:

- A sufficient zero-label pretraining bound using `p_min>0`: `A* >= 1-(1-1/q)(1-p_min)^n`.
- A matching obstruction if any weight mass `w0` belongs to mechanisms with `p_i=0`: zero-label accuracy is at most `1-(1-1/q)w0` for every `n`; with labels, apply the top-k bound to permanently inaccessible coordinates.
- For complete recovery with probability at least `1-delta`, union bound `sum_i(1-p_i)^n <= delta`. A necessary condition follows from each individual miss probability. Keep a sufficient expected-accuracy bound separate from a high-probability complete-recovery bound.
- For fixed `n` and uniform `q`, a pointwise dominance of hit probabilities implies weakly better **zero-label** accuracy. It does not imply dominance for positive `k` without a coupling of recovered sets; prove that a pathwise set-inclusion coupling suffices for all label budgets.

Theorems: `zero_label_layout_law`, `unseen_subset_probability`, `coverage_distribution_exact`, `finite_exposure_sufficient`, `zero_hit_accuracy_ceiling`, `recovery_set_coupling_dominance`.

### 4.3 Restricted layout optimum and counterexample to universal optimality

First solve a class with disjoint two-symbol pairs, fixed `L,W`, public uniform starts, and enough identical padding to put every adjacent pair away from both boundaries. For `W>=2`, a pair has at most `W-1` valid starts (provided the window fits); adjacent pairs placed in the interior simultaneously attain that bound. Specify a sufficient construction: place at least `W-1` padding symbols on both ends and all pairs contiguously between them. Prove this layout maximizes every pair hit probability simultaneously and hence optimizes the zero-label criterion for all `n,w` among permutations of the same symbols. Do not claim it is uniquely optimal. Do not claim positive-label optimality until a recovered-set coupling or a direct risk proof exists.

For arbitrary required hyperedges the objective becomes a weighted layout optimization with spans and overlaps. Define its finite optimum and prove attainment by enumeration. Prove upper/lower bounds by comparing achievable visibility sets and using the exact law. For overlapping hyperedges, a single permutation may not minimize all spans simultaneously; construct a counterexample, e.g. with three required two-symbol pairs on three vertices under `W=2`. All three cannot be adjacent in a linear layout. A general graph-optimality theorem must include explicit constraints; any claimed complexity-hardness reduction must be proved, not assumed.

Theorems: `adjacent_interior_pair_optimal`, `disjoint_pair_layout_zero_label_optimal`, `layout_optimum_attained`, `overlapping_edge_incompatible_locality`.

## 5. Bridge the general theory back to RSE Algorithm 1 (25)

The first order's local/dispersed construction is an abstract permutation. Here prove an actual subtree/level traversal separation for a legal accepted forest, rather than renaming two arbitrary permutations.

### 5.1 Explicit construction

For `d` mechanisms, resolve `d` roots in public order `r_1,...,r_d`. Each root links to exactly one distinct child `c_i`. Use two definition passes (`N=2`), a budget sufficient for all `2d` complete blocks, no duplicate IDs, and no other links. Root blocks contain `X_i`; child blocks contain `Y_i`. All blocks have common token length `ell` (use legal fixed padding if needed), and IDs, delimiters, links and the position of each value within a block are public. The source prefix and EOS are identical across arms and do not expose hidden values. A fresh mask changes record values from document to document; treat this as a mechanism-record instance of the reference traversal, with a bank per document. It is **not automatically a fixed lexical dictionary experiment**. Prove the exact relation to the generic selector from Order I and state this distinction prominently.

Selection visits all roots and then all children. The two traversals must be derived from the actual serializer:

```text
subtree: r_1 c_1 r_2 c_2 ... r_d c_d
level:   r_1 r_2 ... r_d c_1 c_2 ... c_d
```

At token level choose `W >= 2ell` so a full adjacent pair can be visible, and `d*ell >= W` so the two value positions in level order (same within-block offset) are too far apart to occur together. If identity recovery requires complete blocks, define the required-position model accordingly. Ensure the entire document is long enough for a legal window. Use the same record blocks, positions sampler, prefix, EOS, and budget. Verify the public source and padding contain no value-dependent metadata or recoverable paired information.

### 5.2 Required proof obligations

```text
reference_selector_accepts_entire_pair_forest
reference_subtree_pair_order
reference_level_pair_order
reference_pair_stream_content_equivalence
reference_subtree_positive_pair_hit
reference_level_zero_pair_hit
reference_traversal_label_separation
```

Combine the exact traversal equations with the masked posterior and label theorem. For any fixed `q>=2`, `a` strictly between chance and 1, and sufficiently large `d` satisfying the window constraint, prove there is a finite number `n` of common pretraining windows for which subtree order reaches `a` with zero labels while level order needs

```text
ceil(d * (a-1/q)/(1-1/q))
```

labels for uniform queries. Prove the gap is linear in `d` for fixed `a,q`, report the dependence of the sufficient `n` on `d,L,W,ell`, and count actual observed tokens `nW`. For fixed `W,ell` and layout length linear in `d`, establish an explicit `O(d)` sufficient *expected-accuracy* exposure bound at fixed target, if the hit lower bound is proportional to `1/d`; a complete-recovery high-probability bound generally includes a `log d` factor. Derive concrete constants or a verified asymptotic statement. Do not claim a reduction in total compute merely from the downstream label gap.

**Flagship A — `reference_traversal_linear_label_gap`:** Actual RSE subtree/level serializers induce a provable asymptotically growing delayed label gap in an information-matched masked mechanism-record family, under the stated independent fresh-window channel.

This is closer to the paper's executable intervention than Order I's arbitrary local/dispersed permutation. It remains a restricted observation theorem. The full-context Transformer comparison is empirical.

## 6. Graph-structured mechanisms, not just independent pairs (26–27)

The masked-pair model makes each dependency independent. Develop a second exact theory in which observations reveal *relationships between shared variables*. This gives a graph-theoretic interpretation of what the learner has acquired.

### 6.1 Shared-mask difference world

Let a finite vertex set `V` have `v >= 2` elements. Each hidden `theta_i` is independent uniform in `ZMod q`. In fresh document `j`, draw a single uniform mask `U_j` independent of the world and other documents. Record `Z_{j,i} = theta_i + U_j` at each exposed vertex. A public observation subset `H_j` reveals the corresponding records from that document. Any two co-observed vertices reveal their difference; isolated observations reveal no absolute value. Build the undirected observation graph `G_t` by adding every pair co-observed in a document. Store observed differences on edges (with oriented signs).

Prove consistency of edge differences around cycles for supported transcripts. Show that the posterior is uniform over the compatible assignments, each of which differs from a reference assignment by one independent additive shift per connected component. In particular:

```text
|posterior support| = q^(number of connected components)
H(theta | t) = components(G_t) log q
I(theta; T) = (v - E[components(G_T)]) log q
```

The last expression uses a uniform prior. The information quantity is the mutual information before observing `T`, not the entropy of one particular posterior. Prove via counting: the likelihood of any nonempty observed subset, given a compatible world, is `1/q`; observations from different fresh documents multiply. Do not assume that unobserved edges are independent of observed differences.

Theorems: `difference_likelihood`, `difference_posterior_component_shifts`, `difference_posterior_cardinality`, `difference_information_exact`, `edge_cycle_consistent`.

### 6.2 Exact downstream prediction and label optimality

The delayed task queries `theta_i - theta_j` for two distinct vertices. If they are in the same component, their difference is determined. Otherwise the answer remains uniform. A supervision action reveals an exact difference for any chosen vertex pair and merges two components if distinct. Labels are obtained before the fresh test pair is drawn.

For a public ordered-pair distribution `w(i,j)` on distinct pairs, define the covered weight of a partition `P`:

```text
covered(P,w) = sum_{i != j, sameComponent(P,i,j)} w(i,j)
A(P,w) = 1/q + (1-1/q)*covered(P,w).
```

For any adaptive policy with at most `k` queries, the final partition is reachable by at most `k` merges. Conversely, if every vertex pair is a legal oracle action, every such coarsening can be achieved by a fixed sequence of merges. Since posterior predictability depends on the partition and not the realized differences, the optimal conditional accuracy is exactly the maximum of `A(P',w)` over these coarsenings. Prove both directions, including randomized policies. This characterizes arbitrary weighted query distributions; it does not assert that the optimization is computationally easy.

**Solve the uniform-pair special case exactly.** Suppose component sizes are `s_1 >= ... >= s_c >= 1`, and `r = min(k+1,c)`. An optimal policy merges the `r` largest components into one and leaves the others separate. For uniform distinct ordered vertex pairs, prove:

```text
A*(t,k) = 1/q + (1-1/q) *
  [ (sum_{i=1}^r s_i)*(sum_{i=1}^r s_i - 1)
    + sum_{i=r+1}^c s_i*(s_i-1) ] / [v*(v-1)].
```

Suggested proof: maximize the sum of squared component sizes after at most `k` merges. If two nonsingleton groups of original components exist, transfer a positive-size original component from the group with smaller total size to the larger one. This preserves the number of groups while strictly increasing the objective; repeat until only one nonsingleton group remains. Swapping a smaller selected component with a larger unselected one cannot decrease the objective. Formalize boundary cases `k=0`, `c=1`, and `k>=c-1`. Prove the integer merge budget counts original components, not vertices. For a restricted oracle graph, the reachable partitions change; do not reuse the unrestricted formula without proof.

Derive the minimum label budget by finite search on this exact monotone curve. Provide an example of two information channels with the same expected component count (or even the same deterministic component count) but different component sizes and downstream risks. E.g., partitions of six vertices with sizes `(5,1)` versus `(3,3)` both leave two independent shifts, but cover different numbers of uniform ordered pairs. This makes the distinction between entropy and task-specific accessibility mathematically explicit.

Theorems: `difference_query_known_iff_connected`, `difference_query_bayes_accuracy`, `adaptive_merge_optimality`, `uniform_merge_largest_optimal`, `uniform_pair_label_curve`, `same_entropy_different_transfer`.

**Flagship B — `graph_partition_latent_label_characterization`:** For this shared-mask graph family, the topology of the learned observation graph determines an exact optimal downstream supervision curve. Equal posterior entropy need not imply equal downstream usefulness.

## 7. A broader algebraic characterization (28–30)

### 7.1 Masked linear observation channels

Work over a finite field `F` of size `q`, with a uniform hidden vector `theta in F^d` and independent uniform fresh masks `xi in F^r`. Use a field type rather than `ZMod q` unless primality is proved. An observation has publicly specified matrices and emits

```text
Y = A theta + B xi.
```

Allow matrices to differ by document, layout and public observation subset. Prove that `Y | theta` is uniform over the coset `A theta + im(B)`. Let `C` be a quotient map with kernel `im(B)` (or a full-rank matrix of left-nullspace rows annihilating `B`). Prove that the observation reveals exactly `C A theta`, up to world-independent noise. Give a constructive equivalence via simulation in both directions, or separately prove posterior sufficiency. The rank of `C A` is independent of the chosen quotient representation. For a transcript of independent fresh masks, stack the constraints to form `H_t theta = y_t`.

For every supported transcript:

```text
posterior = uniform on an affine coset of ker(H_t)
|support| = q^(d-rank(H_t))
I(theta; T) = E[rank(H_T)] log q.
```

If matrices are chosen adaptively from the previous transcript, prove the same posterior formula by likelihood induction, requiring that public choices use only the available transcript and independent randomness. Do not treat adaptive measurement matrices as independent of all observed responses. Equal full-stream content is established separately by an invertible serialization theorem.

Prove that the pair model and the shared-mask graph model embed into this framework when working over a finite field. In the graph model, the edge difference matrix has rank `v - number of components`; prove this via the kernel of vectors constant on connected components, valid in all field characteristics. The pair model does not need field machinery, so retain its broader `ZMod q` result.

Theorems: `masked_linear_coset_uniform`, `quotient_observation_sufficient`, `linear_transcript_affine_posterior`, `linear_information_rank_law`, `graph_incidence_rank`, `pair_channel_linear_specialization`.

### 7.2 Delayed linear query theorem

A test query asks for `l(theta)` for a known linear functional `l`. Conditional on transcript, let `R= rowSpan(H_t)` be the known functional subspace. Prove:

```text
l in R      => l(theta) is determined
l not in R  => l(theta) is uniform over F.
```

Use annihilator/kernel duality and uniformity of a nonzero linear functional on a finite-dimensional vector space. For arbitrary public query weights `w(l)` summing to one, define `weight(R)=sum_{l in R} w(l)`. If the oracle permits one exact functional measurement per label from a fixed allowed set `O`, derive:

```text
A*(t,k,w,O) = 1/q + (1-1/q) * max_{l_1,...,l_j in O; j<=k}
                weight(span(R union {l_1,...,l_j})).
```

No choice of oracle measurement may depend on inaccessible world values; later actions may depend on observed answers. Any adaptive terminal span is one of the feasible spans, and the conditional posterior is uniform given the terminal history. Hence the maximum is an upper bound pathwise. A fixed sequence attaining the finite maximum gives equality. This argument is for exact linear labels and a known query distribution independent of later labels, not for noisy or nonlinear oracles.

For the special case where the query is uniform over all nonzero functionals and the oracle allows every functional, rank is the sufficient statistic. If `r=dim(R)` and `r'=min(d,r+k)`, prove:

```text
A*(t,k) = 1/q + (1-1/q) * (q^r' - 1)/(q^d - 1).
```

Derive the minimum rank needed for target `a` and the exact conditional label requirement `max(0, targetRank(a)-r)`. Prefer integer powers and a finite minimum; a logarithmic closed form is optional after careful rounding and edge-case proofs. For random pretraining rank, the unconditional label requirement at a fixed global budget is the threshold of the *expected accuracy* curve; it is not generally the expectation of the conditional label requirement.

Theorems: `linear_query_determined_iff_mem_rowspan`, `linear_query_bayes_accuracy`, `adaptive_linear_oracle_optimal`, `uniform_nonzero_query_rank_curve`, `rank_target_label_complexity`.

**Flagship C — `linear_access_rank_to_transfer`:** A family of masked linear learning environments admits an exact posterior, a rank-based information law, and an exact downstream label-optimality characterization. The independent pair and graph-difference theories are special cases at the channel level.

### 7.3 Multiple objectives revealed only after pretraining

Define a family of query distributions `Q_u` and label action sets `O_u` indexed by a public task `u` sampled independently after pretraining. Distinguish two protocols:

1. Task-specific labels can be chosen after `u` is revealed, but before the test query; the optimal expected accuracy is the average of the task-specific optimum if policies may depend on `u`.
2. A shared label set must be chosen before `u` is revealed; it must optimize the expectation over objectives jointly. Show that the shared-label optimum cannot exceed the task-specific optimum. Construct a strict example (two unknown independent coordinates, two equiprobable tasks each targeting one, one label). If both settings allow a joint output, define its scoring rule explicitly.

For a multi-output linear task `L theta`, under a uniform posterior on `theta0 + ker(H)`, prove the best exact-vector success probability is `q^(-rank(L restricted to ker(H)))`. The rank is the dimension of the image of the restricted map. Prove the relation to stacked rank when useful. Do not multiply single-query probabilities unless the corresponding independence is proved. A multi-output diagnosis or nonlinear composition must be modeled as a new query; these linear formulas are not universal causal-reasoning bounds.

Theorems: `task_specific_label_advantage`, `delayed_objective_strict_example`, `joint_linear_query_bayes_accuracy`, `multiobjective_transfer_law`.

## 8. Robustness, leakage, and approximate information (31)

Exact hidden-world constructions make lower bounds transparent but may be fragile under alternative data channels. Quantify the fragility rather than ignoring it.

### 8.1 Transcript-level leakage bound

Let `P` be the actual joint law of `(theta,T)` and `P0` an ideal law with the same hidden prior and transcript marginal but independent hidden state and transcript. If `TV(P,P0) <= delta`, prove any common downstream policy, including adaptive exact labels, has accuracy differing by at most `delta` between these laws. This is data processing under the common policy-and-oracle channel. Taking optima preserves the bound.

In the uniform independent-coordinate setting with at most `k` labels, conclude:

```text
A_actual*(k) <= k/d + (1-k/d)/q + delta,     0<=k<=d
```

and derive a label lower bound with target `a-delta` clipped at chance. This yields a robustness result for near-inaccessible channels, not just exactly independent ones. For a per-observation error bound that is uniform over supported histories and worlds, prove an `n*delta_step` hybrid or coupling bound clipped at one; specify what distributions are coupled and how public histories are handled.

### 8.2 Information leakage corollary

Under natural logarithms, prove or import a checked finite Pinsker inequality `TV(P,P0) <= sqrt(KL(P||P0)/2)`. Since `KL(P||P0)=I(theta;T)`, obtain a decision bound with `sqrt(I/2)` (clip at one). Use `I` of the entire transcript, not the sum of unconditional per-window values unless the chain rule and needed assumptions justify it. If the required entropy theorem is not available, export the TV result first and mark the Pinsker corollary pending. An optional sharper coordinate-wise bound must explicitly handle correlations and adaptive label querying.

Theorems: `joint_tv_policy_contraction`, `leaky_dispersed_label_lower_bound`, `adaptive_channel_hybrid_bound`, `mutual_information_leakage_corollary`.

## 9. Recursive selection as a separate mathematical intervention (32)

The layout theory holds selected content fixed. Do not conflate it with the recursive retrieval question from the manuscript.

Define a lexical/dependency graph with fixed bank records, positive token costs, contextual roots and ordered outgoing links. Define a set of required propositions for each task. These requirements are public for analysis but may not be used by the selection policy unless explicitly permitted. Prove a reachability lemma: with no effective budget truncation, Algorithm 1 selects exactly the vertices reachable within the specified number of definition passes (roots are depth 1), excluding missing records and paths through missing records. With truncation, prove lower bounds on acceptance when the cost of all reachable records up to a layer fits; do not claim arbitrary shortest-path completeness under a binding budget.

Construct a family in which crucial records lie strictly beyond the root definition pass. A *restricted direct policy* can only select root records or a stated one-step candidate set, whereas the recursive selector can follow the exposed links. Give both the same auxiliary token cap, and prove a separation in relevant proposition coverage. For an actual transfer separation, connect the additional records to a hidden-variable observation model and show the direct arm receives no information about that variable while the recursive arm recovers it. Use fresh masks or independent hidden facts and explicitly account for information in identifiers and source text.

If the direct policy is permitted unrestricted global lookup or a teacher that already knows the answers, this lower bound does not apply. Prove an equivalence or counterexample in which global retrieval selects the same records as recursion. If adding irrelevant filler to equalize token count, prove the filler is independent of hidden facts and does not introduce relevant links. Keep this branch distinct from the exact fixed-content traversal comparison.

Optional stronger target: formulate selection under a graph-constrained budget as maximizing expected covered task weight, prove optimum exists, and prove approximation guarantees only for a carefully specified submodular coverage class. The accepted-parent reachability constraint and token costs can break naive greedy approximation arguments; any approximation theorem must state its feasibility assumptions and demonstrate them.

Theorems: `untruncated_bfs_exact_reachability`, `layer_cost_sufficient_for_coverage`, `recursive_vs_local_retrieval_coverage_gap`, `recursive_selection_latent_transfer_gap`, `global_retrieval_counterexample`.

## 10. Compositional causal reuse and operational understanding (33)

Import the exact and approximate single-site interchange theorems from Order I. The extension should clarify what additional evidence is needed to move from one variable to a reusable causal computation.

Define a finite acyclic high-level structural causal model, a low-level state model, an abstraction `alpha` mapping designated low-level components into high-level values, and aligned intervention maps. Require local update commutation on all reachable parent configurations, including those induced by the allowed intervention family. Require targeted low-level interventions to set the corresponding abstracted component correctly, and ensure nontarget components follow the specified update dynamics. Then prove, by topological induction, simultaneous-intervention agreement at every node and every queried output. Sequential interventions require closure of the reachable set and compatibility of the transition maps; prove separately.

For approximate reuse, use an explicit common coupling of high-level and low-level runs. At each node, suppose the conditional probability of a local abstraction mismatch given correct parents is at most `eps_v` for every allowed intervention under the specified law. Prove the probability of any mismatch among ancestors of a queried node is at most the sum of their local bounds, including intervened nodes when they are not exact. This is a union/first-error bound, not a universal stability theorem. A sharper path-weighted bound would require justified contraction assumptions.

Construct a two-site interaction counterexample: all baseline and single-site interventions agree, but a low-level output has an extra interaction term activated only by two simultaneous interventions. This proves single-site tests are insufficient for global causal abstraction. Also distinguish transfer to a new diagnostic readout from reuse of a variable in factual prediction: a claim of mediation of a diagnosis advantage requires an intervention on the diagnostic computation itself.

Theorems: `dag_local_commutation_implies_global`, `simultaneous_intervention_agreement`, `sequential_intervention_closure`, `coupled_local_error_global_bound`, `single_site_not_multi_site_counterexample`.

**Flagship D (stretch) — `compositional_causal_reuse_bound`:** A scoped local-to-global causal reuse theorem for abstracted computations under explicitly compatible interventions. This is not a proof that arbitrary neural activations instantiate an SCM. Its novelty relative to causal-abstraction literature must be assessed independently.

## 11. Beyond missing windows: bounded memory over the full stream (34)

This branch is an important stronger separation. It addresses the objection that the masked-pair lower bound works because the learner never sees both values. Here the learner sees **every token** but may retain only a bounded state in a single pass. This is a different resource model; do not import the fresh-window lower bound into it.

### 11.1 A full-stream communication-complexity separation

Take two independent uniformly distributed binary vectors `x,y in {0,1}^d`. Both streams contain exactly the same indexed records. The local stream interleaves `x_i,y_i`; the dispersed stream presents all `x_i` and then all `y_i`. The desired downstream feature is the binary inner product

```text
f(x,y) = sum_i x_i*y_i mod 2.
```

The learner reads each stream once, left to right, and has at most `S` bits of persistent state, i.e. at most `2^S` states. Position/record identity is public, and all algorithmic randomness is independent of `x,y`. There is no external transcript, write-only output that can later be read, weight update outside the counted state, or repeated pass. Define the accounting for public position and private randomness. An unbounded amount of computation at each step does not enlarge retained state. After reading the stream, the output is a function of the final state and permitted task information.

Local order can compute the inner product with two bits of state (running parity and current `x_i`), assuming free public position and deterministic record headers. Prove exact correctness by induction.

For dispersed order, the memory state at the boundary after the `x` block is a message of at most `S` bits to the `y` computation. For a deterministic algorithm, partition `{0,1}^d` into message cells `C_m`. The best predictor conditioned on a message and `y` has advantage over chance bounded by

```text
(1/2) * 2^(-d) * sum_m E_y |sum_{x in C_m} (-1)^(x dot y)|
 <= (1/2) * 2^(-d) * sum_m sqrt(|C_m|)
 <= (1/2) * sqrt(2^S / 2^d).
```

Prove orthogonality of the binary characters by an explicit cancellation bijection or finite product sum. Prove the first Cauchy–Schwarz step using the resulting second moment, and the second using at most `2^S` cells and total cell size `2^d`. Condition on independent randomness to lift the deterministic bound to randomized learners. The receiver in the communication relaxation may inspect all of `y` freely, making the lower bound valid for the smaller streaming class. Cap the upper bound at one if needed.

Therefore any dispersed learner achieving expected accuracy `a>1/2` requires

```text
S >= d + 2*log2(2*a-1).
```

Use an equivalent exponential inequality before deriving logarithms. For fixed target accuracy above chance, the lower bound grows linearly in `d` while local order uses constant memory. Equal full-stream information follows by the same invertible permutation argument as Order I.

To preserve the delayed-objective aspect, extend to `g>=2` independent groups of `d` pairs, with a task index chosen only after the stream is read. The task asks for the parity inner product in the chosen group. Local order maintains one bit per group plus one current input bit, giving at most `g+1` bits under free public position. For a fixed group, expose other groups' data as independent side information in the lower-bound relaxation, and condition on those values and on private randomness. The same dispersed lower bound holds for that group's prediction if the index is known to the receiver; average over a uniform independent delayed group. For fixed `g`, this supplies a constant-versus-linear memory separation for an actual family of future queries. Do not describe this as a label-complexity result: there are no downstream oracle labels in this construction. A joint memory/label tradeoff is a further open theorem target.

Prove the grouped construction can be serialized by the accepted root–child forest of Section 5 (using blocks with public group/index IDs and bit values). This makes the result about the same traversal pair as the reference method, albeit on a different synthetic task and learner class. No claim is made about gradient-based training, arbitrary neural weights, or multiple-pass learners.

Theorems: `binary_character_orthogonality`, `interleaved_inner_product_two_bit_correct`, `message_cell_inner_product_bound`, `dispersed_stream_memory_lower_bound`, `delayed_group_streaming_separation`, `rse_full_stream_memory_separation`.

**Flagship E — `information_equivalent_streaming_memory_gap`:** Even when both learners see the entire information-equivalent stream, one-pass finite-state learners may require asymptotically different memory resources to preserve information useful for a delayed task. This would complement, not replace, Flagship A's supervision separation. The inner-product communication bound is a classical technique; novelty of its use or extensions must be evaluated against prior theory.

### 11.2 Impossibility and scope results

Export or strengthen these limits from Order I:

- **Full access/free inverse:** every unrestricted decision rule transfers across invertible streams at equal statistical risk. Any claimed cost separation needs a cost/access restriction that prevents this simulation for free.
- **Multi-window recovery:** if a learner can store and join all indexed windows of each document, masked pairs become recoverable from the dispersed stream as well. Prove a concrete recovery algorithm and show its label advantage vanishes after complete coverage.
- **Repeated passes:** the one-pass memory bound is not a multiple-pass theorem. Give a simple multiple-pass recovery strategy for the inner-product task if useful; stronger time–space tradeoffs require additional lower bounds.
- **Non-universal layout:** the opposite-sign bounded-history examples from Order I remain essential. Also distinguish zero-label optimality for disjoint pairs from general graph optimization and positive-label optimality.
- **Unknown external truth:** if two worlds yield identical available transcripts and all permitted labels but differ on the correct answer, no policy can reliably distinguish them under a balanced prior. State the exact Bayes lower bound. Deterministic dictionary expansion cannot create external information absent from the learner's total inputs and known bank.
- **Resource accounting:** for each flagship, report pretraining observations, tokens, passes, retained state bits, downstream labels, and any free side information. A saving in one resource does not imply a saving in all resources. Do not claim a Transformer FLOP bound from a restricted statistical or streaming model.

## 12. Main result exports and completion gates (35)

### Flagship theorem targets in recommended proof priority

| Priority | Target | What success establishes |
|---:|---|---|
| 1 | `weighted_topk_optimal` + `zero_label_layout_law` | Exact relationship between observation geometry and downstream supervision in the masked-pair family |
| 2 | A: `reference_traversal_linear_label_gap` | Growing label gap for actual subtree/level serialization on a legal RSE mechanism-record forest |
| 3 | E: `information_equivalent_streaming_memory_gap` | Growing memory gap despite full-stream exposure, in a one-pass finite-state model |
| 4 | B: `graph_partition_latent_label_characterization` | Exact graph topology–dependent supervision requirements, including an optimal merge policy |
| 5 | C: `linear_access_rank_to_transfer` | Broader affine posterior and exact optimal transfer theory encompassing the graph and pair channels over fields |
| 6 | `recursive_selection_latent_transfer_gap` | Separately identified benefit of following links rather than a specified local retrieval policy |
| 7 | `leaky_dispersed_label_lower_bound` | Robustness of a supervision lower bound to controlled information leakage |
| 8 | D: `compositional_causal_reuse_bound` | Explicit sufficient conditions for global reuse under compatible simultaneous interventions |

The module numbers are the dependency order, not a requirement to finish every stretch target before proving the next independent flagship. Once 18–25 compile, publish the core theory index. Modules 26–34 can follow independently. E is high scientific priority even though it appears late in the file/module sequence.

### Acceptance criteria for each theorem

1. A precise, independently understandable mathematical statement and explicit resource model.
2. A Lean declaration with a kernel-checked proof, no unproved supporting lemmas, and an axiom audit.
3. Boundary cases checked symbolically: `d=1` where allowed, `q=2`, `k=0`, maximal labels, zero visibility, full recovery, missing or unreachable targets, and any nonempty-support requirements.
4. At least one worked finite example or executable fixture illustrating the theorem. A test does not substitute for a proof.
5. A proof-scope statement identifying which change to the observation, oracle or memory model invalidates the result.
6. For new mathematical claims, an independent literature/novelty audit. Do not describe a formalization of known decision theory, entropy or communication results as a new theorem merely because it is formalized in Lean.

### Reproducibility artifacts

- One pinned Lean project integrating Orders I and II, with a clean `lake build` and CI.
- A theorem registry listing module, exact statement, assumptions, proof status and `#print axioms` output for all flagships.
- Executable examples for window geometry, posterior recovery, exact label curves, graph partitions and rank cases. Include brute-force checks for small examples to catch incorrect statements before proving them universally.
- A short formal-to-empirical correspondence table linking traversal serialization, access restrictions, delayed readout, and causal interventions. List mismatches with the actual Transformer experiment rather than hiding them.
- A manuscript-ready result ledger: `proved`, `partially formalized`, `open`, `counterexample found`, or `empirical only`. Never promote a target to `proved` because the natural-language proof seems plausible.

## 13. When to update the manuscript

Do not rewrite the existing 19-page protocol before the new results are established. After Order I and the core results of Order II are verified, select the strongest *proved* theorem family for the main paper, put detailed proofs and the formalization index in appendices or a companion theory paper, and report the remaining targets separately. Preserve the original motivation and the enrichment/selection/presentation distinctions. Do not let an unrelated generalization turn the RSE manuscript into a purely abstract graph-theory paper.

Suggested manuscript structure after proof and experiments:

1. RSE's deterministic data transformation and perceptual–linguistic motivation.
2. Information-equivalence theorem and an exact layout-to-transfer characterization.
3. Actual-traversal separation, with explicit assumptions; full-stream memory separation if proved.
4. Empirical tests of delayed diagnosis, label savings, selection and causal reuse in synthetic and ordinary-language environments.
5. Limitations, counterexamples, and implications for latent learning.

The mathematical and empirical results need not agree. A negative Transformer result can reveal that the restricted channel is not a useful model for the practical intervention. An empirical gain does not prove the proposed mechanism without separate validation.

## 14. The research ambition in one statement

> Two experiences can encode exactly the same information and yet differ in the resources required for a specified learner to acquire, preserve, and later use that information. Under explicit observation and memory restrictions, semantic layout can determine exact optimal supervision requirements or induce asymptotically growing separations. Under unrestricted access and free inversion, that advantage disappears.

Order I proves the concrete existence and correctness foundations. Order II attempts to characterize the phenomenon, relate it to the actual RSE traversal, broaden it to structured worlds, and establish its resource-dependent limits. This is the proposed research program; the finished claims must be determined by the verified proofs and experimental evidence.
