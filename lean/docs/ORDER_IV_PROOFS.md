# Order IV mathematical proofs

All probability spaces and strategy classes below are finite. Let \(q\) be the size of the additive alphabet and \(c=1/q\). The masked experiment uses a uniformly sampled library, fresh independent masks and an independent public draw. All rewards and accuracies in the decision and transfer bounds are normalized to \([0,1]\).

## 1. Adaptive decisions under a representation channel

Let \(J\) be the law of the world, transcript and representation \((X,T,Z)\), with \(Z\) drawn from a channel at \(T\). A strategy of fixed budget is an entire decision tree. Each internal node issues a legal query and branches on its exact oracle reply in the world \(X\). A leaf answers the test query, whose law is fixed by the task. This defines a bounded reward \(r(x,a)\) for each world and tree. Each conditional optimal tree exists by finiteness. A randomized tree selector has the average reward of its possible choices, bounded above by the best tree reward.

A transcript observer can sample \(Z\) from its channel and run any \(Z\)-policy. The resulting tree and oracle queries have the original joint law. Conditional on the transcript, the mean reward of this simulation is bounded above by the best deterministic tree. Maximizing gives \(V(Z)\le V(T)\).

Define the comparison experiment
\[
J^*(x,t,z)=J_Z(z)J_{X\mid z}(x)J_{T\mid z}(t).
\]
Rows at zero-mass \(z\) contribute zero. For \(0\le f\le 1\),
\[
\mathbb E_P f-\mathbb E_Q f
=\sum_v(P(v)-Q(v))f(v)
\le \sum_v(P(v)-Q(v))_+=\operatorname{TV}(P,Q).
\]
The final expression is half the \(\ell^1\) distance because the signed masses sum to zero. Apply it to the reward of the optimal transcript policy in \(J\) and \(J^*\). Conditional on \(z\) in \(J^*\), the tree choice obtained by simulating \(t\) is independent of the world. Its reward is at most the best conditional reward based on \(z\). The common \((X,Z)\) marginal makes the expectation of that best reward equal to \(V(Z)\). Factoring \(J_Z(z)\) out of each positive part gives
\[
0\le V(T)-V(Z)\le D
=\mathbb E_Z\operatorname{TV}(J_{X,T\mid Z},J_{X\mid Z}J_{T\mid Z}).
\]
The product of the marginal rows is positive wherever the joint row is positive. Order II finite Pinsker therefore bounds the squared conditional TV by one half the row KL divergence in nats. The variance inequality yields \(D^2\le\mathbb E_Z[\operatorname{TV}^2]\le I(X;T\mid Z)/2\).

If the rows factor on the support, \(D=0\). If a sufficient summary is decoded with error probability \(\eta\), use the optimal summary policy on the decoded state. On correct decodes the two rules choose the same tree. Induction down the tree gives identical queries, replies and final reward. On an error their reward difference is at most one. Expectation gives the transfer loss \(\eta\). For an arbitrary representation readout, the additional readout deficit is its shortfall from the optimal \(Z\)-policy.

## 2. Brier projection and accuracy

In a cell with outcome posterior \(p\), the one-hot outcome \(e_Y\) satisfies \(\mathbb E[e_Y]=p\) and \(\|e_Y\|_2^2=1\). For any real score vector \(f\), expansion gives
\[
\mathbb E[\|f-e_Y\|_2^2]=\|f\|_2^2-2f\cdot p+1
=1-\|p\|_2^2+\|f-p\|_2^2.
\]
Thus the cell floor is attained at \(p\) and the squared distance is the excess. Average over the cells for the population identity. If a channel draws \(Z\) conditionally independently of \(Y\) given \(C\), the \((C,Z)\)-cell posterior is \(p_C\). Evaluating the \(Z\)-Bayes predictor \(p_Z\) with the same identity and averaging proves
\[
R_Z^*-R_C^*=\mathbb E\|p_Z-p_C\|_2^2.
\]

Fix an argmax tie rule, put \(a=\arg\max p\), \(b=\arg\max f\). If \(a=b\) the decision deficit is zero. Otherwise \(0\le p_a-p_b\le(p_a-f_a)+(f_b-p_b)\), since \(f_a\le f_b\). Squaring and using \((u+v)^2\le 2(u^2+v^2)\), the square is at most \(2\|f-p\|_2^2\), because both coordinates occur in that sum. Averaging and applying the variance inequality to the nonnegative deficit gives \(\sqrt{2(R(f)-R^*)}\). A wrong argmax at a cell with posterior gap at least \(m>0\) consequently costs at least \(m^2/2\).

For a codebook with minimum squared distance \(D>0\), a wrong nearest-code decision obeys
\[
D\le\|c_{\rm decoded}-c_{\rm true}\|^2
\le2(\|f-c_{\rm decoded}\|^2+\|f-c_{\rm true}\|^2)
\le4\|f-c_{\rm true}\|^2.
\]
The middle inequality follows from the same scalar square inequality coordinatewise. The final step is the choice of the nearest code. Divide by \(D\) to bound the error indicator, which is zero on a correct decode, and take expectations.

## 3. The Order III masked posterior and the one-sided certificate

For public sequence \(s\), let \(R(s)\) contain precisely the mechanisms whose full share set is exposed in some window. Summing those displayed shares gives \(\theta_i\) on \(R(s)\). For each incomplete share set, Order III's mask reindexing is a bijection between masks giving the displayed values for any two choices of the secret. Taking these bijections over the fresh independent masks gives equal transcript likelihood for all consistent libraries. Other libraries have likelihood zero because an exposed full share set fixes its secret. The prior is uniform, hence the posterior is uniform on the consistent fiber. On each coordinate the outcome code is \(e_{\theta_i}\) on \(R(s)\) and \(u=(1/q,\ldots,1/q)\) elsewhere.

The cell Brier floor is zero for a revealed coordinate and \(1-1/q\) otherwise. Its ideal accuracy is one or \(1/q\), respectively. Averaging with nonnegative weights summing to one gives the floor \(1-V_0\), with \(V_0\) the Order III zero-label public curve. The Brier excess is \(E=\sum_i w_i\mathbb E\|f_i-p_i\|^2\) by §2.

A uniform cell loses no accuracy under any argmax. If a revealed target \(a\) loses to \(b\), then \((1-f_a)+f_b\ge1\). Thus \(\|f-e_a\|^2\ge(1-f_a)^2+f_b^2\ge1/2\). A correct choice loses zero. Weighting and averaging proves \(0\le V_0-A(f)\le2E\). For two outcomes, predict \((1/2,1/2)\) on the known target rejected by the fixed tie rule. The pointwise deficit is one and squared error \(1/2\).

For two layouts write \(G=V_{0,1}-V_{0,2}\), \(\delta_j=V_{0,j}-A_j\). Their realized gap is \(G-\delta_1+\delta_2\). Using \(0\le\delta_j\le2E_j\) yields the interval \([G-2E_1,G+2E_2]\). A strictly positive lower endpoint or strictly negative upper endpoint certifies the corresponding winner.

## 4. Constructive transfer with delayed labels

The summary symbol is \(\mathrm{none}\) for an unrecovered coordinate and \(\mathrm{some}(a)\) for a recovered value. Its codes are \(u\) and the atoms \(e_a\). Distinct atoms are squared distance two apart. An atom and \(u\) are squared distance \((1-1/q)^2+(q-1)/q^2=1-1/q\), the minimum for \(q>1\).

Decode the nearest code independently on each coordinate. Let \(E_i=\mathbb E\|f_i-p_i\|^2\). By §2, the probability of a coordinate error is at most \(4E_i/(1-1/q)\). Whole-summary failure implies a coordinate error, so the sum of the coordinate indicators dominates its indicator. Taking expectations and capping at one bounds the failure probability by \(\min(1,4\sum_iE_i/(1-1/q))\).

From an input summary, the policy retains listed values, queries an optimal set of up to \(k\) missing coordinates by weight, stores the queried values and uses a fixed guess for the rest. Order II implements this rule via a finite query plan, with a legal fallback for extra slots. On the true summary, missing values are conditionally independent and uniform by §3. Each label reveals one coordinate. The exact attainment theorem for that query plan and conditional law gives the conditional optimum. Averaging gives the Order III public curve at \(k\). On a correct decode, the deployed plan matches the true-summary plan and sees the same oracle history. Coupling as in §1 gives the stated loss bound for the deployed plan. The public curve upper bounds the deployed accuracy because all its oracle actions are legal.

## 6. Local primitive error and composition

Take a topological order of the DAG and a predecessor-closed region containing the queried output. If the output differs, select the earliest node in the region where the approximate and reference executions differ. Its parents are all earlier in the region. Their outputs agree, so the approximate node received the reference inputs. The two primitives must disagree there on those inputs. Thus the output error indicator is bounded by the sum of local error indicators evaluated on the reference trace. Taking expectations and capping at one gives the union bound. If all local errors are zero and the route is correct, such a first discrepancy cannot exist.

For sequential execution let \(s_j\) be the probability that all of the first \(j\) steps are correct. A conditional failure probability at most \(\varepsilon\) on positive-mass successful prefixes gives \(s_{j+1}\ge(1-\varepsilon)s_j\). This also holds when \(s_j=0\). Because \(s_0=1\) and \(1-\varepsilon\ge0\), induction gives \(s_m\ge(1-\varepsilon)^m\). Two independent opportunities with success probability \(9/10\) and absorbing failure attain \(81/100\). Perfect recall can coexist with failed composition. On a uniform target \(x\), the primitive \(x+y\) composed as \((x+0)+0\) returns \(x\) with correct routing, whereas a constant executor succeeds only at chance.

## 7. Approximate causal abstraction

For topologically indexed values \(a_i,h_i\) and discrepancy \(d\), at a nonintervened node \(h_i=F_i(h_{\rm pa})\). The triangle inequality and local residual give
\[
d(a_i,h_i)\le d(a_i,F_i(a_{\rm pa}))+d(F_i(a_{\rm pa}),F_i(h_{\rm pa}))
\le\epsilon_i+\sum_{j<i}L_{ij}d(a_j,h_j).
\]
At a targeted node, \(h_i\) is fixed to the intervention target and the residual to that target directly gives \(d(a_i,h_i)\le\epsilon_i\). Define \(B_i\) to be \(\epsilon_i\) at such a cut and \(\epsilon_i+\sum_{j<i}L_{ij}B_j\) elsewhere. Strong induction proves \(d(a_i,h_i)\le B_i\), because \(L_{ij}\ge0\) allows each substitution of a parent bound. Nonparents have coefficient zero. Incoming error contributions stop at cuts, and the cut node's own residual can still propagate to its descendants.

For the path expansion, enumerate one zero-edge path at each node. At an uncut node, extend every enumerated predecessor path by its final edge into the node. Include these extensions with multiplicity. The new path weight is the predecessor path weight multiplied by the coefficient of the final edge. A cut node has just its zero-edge path. Each path contributes its start residual times its weight. Inductively summing paths ending at a predecessor gives that predecessor's bound, and the final edge partitions all nonzero-length paths. Therefore the path sum obeys exactly the defining recurrence for the bound, including cuts.

In the discrete model, suppose the approximate value differs at the first node in a predecessor-closed region. Every parent agrees there, so the realized approximate parent tuple equals the reference tuple. The local update evaluated on that tuple must disagree with the abstracted value, since the reference update gives the reference node value. Thus output disagreement implies a local residual event on the realized abstract trace. Taking expectations of the indicator inequality gives the upper bound by the corresponding sum of local probabilities, capped at one.

For a chain with coefficient \(L\) on each consecutive edge and uniform residual, induction expands the three-node error as \(\epsilon(1+L+L^2)\), and the general chain to the corresponding finite geometric sum. This includes \(L=0\) and \(L=1\). In the scalar affine chain \(h_i=0\), \(a_0=\epsilon\), \(a_{i+1}=2a_i+\epsilon\), the reference maps multiply by two and each residual is exactly \(\epsilon\) for \(\epsilon\ge0\). The third discrepancy attains \(7\epsilon\).

## 8. Mutual information lost by a representation channel

Let \(p\) be the joint law of \((X,T)\), \(E(z\mid t)\) the representation channel, \(J(x,t,z)=p(x,t)E(z\mid t)\) the joint experiment, and \(Q\) the \((X,Z)\) marginal. For any finite pair law \(P\) on \((X,A)\), its density-form mutual information can be written
\[
I_P(X;A)=\mathbb E_P[\log P(X\mid A)-\log P_X(X)].
\]
On a positive-mass pair, both marginals are positive and the quotient \(P(x,a)/(P_X(x)P_A(a))\) equals \(P(x\mid a)/P_X(x)\). Splitting the logarithm proves the formula term by term. Zero-mass pairs contribute zero regardless of the posterior chosen on a null fiber.

Apply the same identity inside every positive-mass conditional row at \(z\). The marginal of \(X\) in that row is the posterior \(Q(X\mid z)\), by summing over \(t\) and dividing by \(J_Z(z)\). For supported \((t,z)\), sum \(J(x,t,z)=p(x,t)E(z\mid t)\) over \(x\) to obtain \(J_{T,Z}(t,z)=p_T(t)E(z\mid t)>0\). Cancel \(E(z\mid t)>0\) in the conditional probability of \(x\) to obtain \(J(X\mid t,z)=p(X\mid t)\). Consequently the conditional KL is
\[
I_J(X;T\mid Z)=\mathbb E_J[\log p(X\mid T)-\log Q(X\mid Z)].
\]
The \((X,T)\) and \((X,Z)\) projections of \(J\) have the same world marginal. Subtracting their two expected log-gain expressions cancels the common log prior and gives \(I_J(X;T\mid Z)=I_p(X;T)-I_Q(X;Z)\). Substituting into the conditional Pinsker decision bound gives the information-drop form of the adaptive value bound.

## 9. IID Hoeffding and a finite-class winner

For \(Y\in[0,1]\) and \(t\ge 0\), convexity of the exponential gives \(e^{tY}\le 1-Y+Ye^t\). If \(u=\mathbb E Y\), then
\[
\mathbb E e^{t(Y-u)}\le e^{-tu}(1-u+ue^t).
\]
For \(M(t)=1-u+ue^t>0\), put \(r(t)=ue^t/M(t)\). The first and second derivatives of \(\log M(t)\) are \(r(t)\) and \(r(t)-r(t)^2\). The second is at most \(1/4\) since \((r(t)-1/2)^2\ge0\). The difference \(t^2/8+ut-\log M(t)\) and its first derivative vanish at zero. Its second derivative is nonnegative, so it is nonnegative for \(t\ge0\). This bounds the centered moment by \(e^{t^2/8}\). Rescaling \(Y=X/B\) gives the centered moment bound \(e^{t^2B^2/8}\) for a loss \(X\in[0,B]\).

For \(n>0\) independent copies, the moment of the centered sum factors into \(n\) single-draw moments by the product law. Write \(\bar X\) for the sample mean and \(\mu\) for the population mean. On the upper-tail event \(\bar X-\mu\ge\varepsilon\), the sum's exponential is at least \(e^{tn\varepsilon}\). The indicator times that threshold is bounded by the exponential everywhere. Taking expectations yields
\[
\Pr[\bar X-\mu\ge\varepsilon]\le e^{nt^2B^2/8-tn\varepsilon}.
\]
For \(B>0\) and \(\varepsilon>0\), choose \(t=4\varepsilon/B^2\) to get \(e^{-2n\varepsilon^2/B^2}\). Apply the upper tail to \(B-X\) for the lower tail. Summing the two bounds gives the two-sided result. Taking the union over a fixed finite class \(H\) and capping the probability at one bounds the chance that any empirical loss differs from its population loss by more than \(\varepsilon\) by
\[
\min\{1,2|H|e^{-2n\varepsilon^2/B^2}\}.
\]
The union concerns models evaluated on the same training sample. It needs independence between the sample draws.

For a fixed bounded audit observable, substitute \(\varepsilon=B\sqrt{\log(1/\alpha)/(2n)}\) into the lower tail, where \(0<\alpha<1\). The exponential is \(\alpha\). Since \(\mu\le B\), clipping the upper endpoint \(\bar X+\varepsilon\) at \(B\) retains confidence at least \(1-\alpha\). Taking \(B=1\) and \(X\) to be a fixed decoder's error indicator gives its upper confidence bound.

For a simplex-valued predictor \(f\) and a one-hot outcome \(e_y\), \(\|f-e_y\|^2=1-2f_y+\sum_a f_a^2\le2\), since each \(f_a\in[0,1]\) and \(\sum_a f_a=1\). Averaging with normalized nonnegative task weights preserves this range. Each training draw in the masked winner theorem consists of a full fresh library and transcript from the first layout's joint law, so the population expectation of this loss is exactly its masked risk. On the uniform generalization event, an approximate empirical minimizer pays at most \(2\varepsilon+\xi\) above the best population risk in its class, by comparing empirical and population losses once at each minimizer. Add the best-in-class excess over the Bayes floor. If twice that total budget is strictly smaller than the ideal gap, the one-sided masked certificate proves that the selected predictor beats the fixed comparator in population accuracy. The probability of this winner event is at least one minus the capped uniform failure bound with \(B=2\).
