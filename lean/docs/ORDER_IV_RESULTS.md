# Order IV verification ledger

Order IV connects the exact public exposure curve of Order III to measurable predictive error on the same finite law. It proves a one-sided zero-label comparison and gives a nearest-posterior decoder followed by a legal top-k query policy at positive label budgets.

[Mathematical proofs](ORDER_IV_PROOFS.md) · [Exact Lean signatures](ORDER_IV_SIGNATURES.txt) · [Kernel axiom output](ORDER_IV_AXIOMS.txt) · [Empirical audit specification](ORDER_IV_EMPIRICAL_AUDIT.md)

## Flagships

Unless identified otherwise, declarations are in the RSE.Representation namespace. MainResults.lean exposes the proof modules through the project entry point, which also imports the exact fixtures.

| Priority | Verified declarations | Assumptions and scope |
|---|---|---|
| 1 | [Adaptive value](../RSE/Representation/AdaptiveRepresentation.lean), [TV and conditional KL](../RSE/Representation/ApproximateDecision.lean), [mutual-information difference](../RSE/Representation/ConditionalInformation.lean), [sufficiency](../RSE/Representation/Sufficiency.lean) | Common finite experiment and task, world-independent channel given the transcript, bounded reward and legal finite Order II strategy trees. The conditional TV bound also has a one-sided version for an arbitrary common joint law. For the Markov representation channel, conditional KL equals the loss of mutual information in nats. The operational decoder bound assumes that the summary achieves full transcript value. |
| 2 | [Brier identity, projection, argmax, margin and nearest-code bounds](../RSE/Representation/PredictiveRisk.lean) | Finite categorical outcomes and any real score vectors. Projection uses a world-independent channel. The decoder uses positive minimum squared code distance. |
| 3 | [Masked posterior, Bayes risk and order certificate](../RSE/Representation/MaskedPredictiveBridge.lean) | Actual Order III public draw, uniformly sampled finite additive library, independent fresh masks, and nonnegative normalized task weights for accuracy. The predictor sees the public draw and exposed values. The exact posterior applies on supported transcripts. The factor two is attained in a pointwise adverse binary tie. |
| 4 | [Nearest posterior code and decoded top-k transfer](../RSE/Representation/SummaryDecoder.lean) | Alphabet size greater than one and a legal fallback coordinate. The reference plan uses the proved Order II top-k acquisition rule. The error budget is the unweighted sum across coordinates, since a coordinate error can change the query schedule. Zero task weights are allowed. |
| 5 | [Full-rank nuisance witness](../RSE/Representation/CollapseAndIdentifiability.lean), [teacher recovery](../RSE/Representation/TeacherRecovery.lean) | Independent nuisance signs have zero means and identity covariance in every finite dimension, zero embedding prediction loss and exactly chance target accuracy. Teacher recovery pays separately for wrong semantic interpretation and nearest-code mismatch. |
| 6 | [First composition error, oracle routing and absorbing-prefix product](../RSE/Representation/PrimitiveComposition.lean) | Topological finite region closed under parents. The first-error bound uses local disagreement on reference inputs. The sequential theorem uses conditional success through prefixes. Includes perfect primitive recall with chance composed accuracy and a counterfactual uniqueness criterion. |
| 7 | [Recursive abstraction, weighted paths, discrete disagreement and sharp affine chain](../RSE/Representation/RobustAbstraction.lean) | A discrepancy satisfying the triangle inequality, local residual bounds, nonnegative parentwise Lipschitz coefficients and explicit intervention targets. A discrete discrepancy below one forces exact equality. |
| 8 | [IID Hoeffding and fixed-decoder confidence](../RSE/Representation/IIDHoeffding.lean), [finite-class training and masked winner](../RSE/Representation/RestrictedPredictiveLearning.lean), [hybrid objective](../RSE/Representation/HybridObjectiveAudit.lean) | Positive sample size, IID draws from the declared finite law, and uniformly bounded loss. The masked specialization samples fresh copies of the joint library and transcript, takes a finite nonempty class of simplex-valued predictors, and uses the specified empirical optimization deficit and population comparison margin. The hybrid result concerns forward loss values and independent shuffled targets. |
| 9 | [Pairwise certificates, abstention and finite regret](../RSE/Representation/WinnerCertificates.lean) | Bounds apply to a common comparison target and declared practical margin. The interval classifier only certifies a verdict supported by its full interval. The finite-layout bound uses the chosen layout's ideal and actual deficits. |

## Dependencies across the four orders

- Order I supplies finite expectation and probability, hidden libraries, exact label runs and recall semantics.
- Order II supplies finite laws, exact adaptive query trees, variational total variation, finite Pinsker, coverage optimization and the exact weighted query plan. RSE.Advanced.weighted_queryPlan_attains exports the explicit plan already used by the existing existential theorem. The previous interface is preserved.
- Order III supplies the fresh-share likelihood and posterior, posterior resampling, the recovered-set identity and the public exposure optimum. The zero-label theorem identifies the Brier floor on this exact law. The positive-label theorem executes the Order II plan on the nearest decoded summary.
- Order IV first proves the categorical decision inequalities and representation risk decomposition. The masked posterior instantiates them on the actual exposure outcomes. The finite-class decomposition supplies a sufficient predictor error budget, and the one-sided comparison converts the budget into a winner certificate. Composition and causal abstraction provide local-error propagation guarantees.

## Exact checks

[Examples.lean](../RSE/Representation/Examples.lean) checks the uniform and known binary floors and accuracies, the one-coordinate public exposure gap, the four-fifths readout and its \(17/50\) certificate arithmetic, the binary codebook minimum, abstention at an ideal tie, the two-step absorbing-success example, and chain intervention and coefficient checks. It also checks zero observations and zero labels, repeats of a legal fallback query, and the possibility of nonzero unweighted error at zero weighted error. A separate theorem proves the exact saturated accuracy for budgets at least the number of mechanisms. The four-fifths case combines a pointwise readout fixture with the independently checked actual exposure gap. A lossy transcript fixture discards a bit while preserving decision value for every finite reward. Other exact witnesses appear beside their corresponding theorems.

## Scope still open

- The DAG theorem bounds declared comparison trajectories. A general construction of abstraction maps from observational data remains open. The path expansion, discrete disagreement bound and affine sharpness are checked.
- EMA and stop-gradient training dynamics, a full neural refinement, independently tested external code and new Stage II empirical results are outside these declarations. The hybrid counterexample states abstract objective values. Applying the bounds to a real experiment requires measured budgets and evidence that its context, targets, label actions and audit sampling match the model.
- The fixtures use Lean's exact real or rational reasoning. Reference selection on arbitrary real scores uses classical finite optimization. A numerical runtime equivalence proof remains open.

The underlying tools are classical finite decision comparison, proper quadratic scoring, Pinsker, a union bound and finite empirical-risk analysis. The RSE-specific result connects these tools to the actual public masked-share exposure experiment, including the decoded top-k policy and the certified margin.

## Reproduction

The Orders I–III baseline is [GitHub commit af389680a1c3585e8248b8de296bd831606eaa49](https://github.com/oramada/rse-lean/tree/af389680a1c3585e8248b8de296bd831606eaa49). This baseline precedes the Order IV source. The toolchain is Lean v4.19.0 and the pinned mathlib revision is c44e0c8ee63ca166450922a373c7409c5d26b00b.

From the Order IV checkout, run the following in the Lean project directory.

~~~sh
lake clean rse
lake build
lake env lean RSE/Fixtures.lean
lake env lean RSE/Representation/AxiomAudit.lean
lake env lean RSE/Representation/Signatures.lean
~~~

The clean local build completed, all 10 legacy fixture checks passed, and the exact signature and kernel audit commands each checked 76 declarations. The reported axiom union is propext, Classical.choice and Quot.sound. The Lean workflow builds the pinned library and checks the legacy fixtures, signatures and axiom audit.
