# RSE mathematical appendix and verification ledger

Four proof orders connect acquisition, resources, layout choice, and approximate transfer. **Order I** gives an exact separation in downstream supervision under bounded observation. **Order II** gives a working-memory separation when both learners read every token. **Order III** gives an exact, pretraining-free winner rule for a specified exposure and task law. **Order IV** bounds what is lost through a representation channel and gives conditions under which a masked-exposure advantage survives prediction and decoding. The proofs below use finite probability spaces and state the observation, oracle, memory, or sampling assumptions where they are used.

Three further Order II theorems establish the effect of following semantic links under a matched budget cap, the cost of acquiring information before the task is known, and sufficient conditions for local causal agreement to compose across a directed acyclic computation.

The Lean blocks give source signatures or exact declaration-printer output. The surrounding namespaces and implicit parameters are stated where needed. The [commit-pinned Lean snapshot](#reproduce-the-verified-project) contains the proof bodies, supporting lemmas, audits, and build configuration.

## Common lemma — exact adaptive labels on a product posterior

Let $G$ be a finite set with $q$ elements, let $\theta=(\theta_i)_{i=0}^{d-1}\in G^d$, and fix a supported pretraining transcript $t$. Suppose the posterior at $t$ fixes $\theta_i$ on a known index set $R$ and is the independent uniform law on the remaining coordinates. A label request names an index and returns its exact value. The policy chooses its next request from $t$ and previous answers. A fresh test index $I$ with law $w_i\ge0$, $\sum_i w_i=1$, is drawn after all label requests. The reward is the indicator of correctly predicting $\theta_I$.

**Claim.** For $k$ label requests the maximal conditional success is
$$
B_k(R)=\frac1q+\left(1-\frac1q\right)
\left(\sum_{i\in R} w_i+\max_{\substack{U\subseteq R^\complement\\ |U|\le k}}\sum_{i\in U} w_i\right).
\tag{1}
$$

**Proof.** Fix the policy's independent random seed, if it uses one. For any achievable ordered label history $h=((i_1,b_1),\ldots,(i_k,b_k))$, let $Q(h)=\{i_1,\ldots,i_k\}$. A library yielding $h$ must satisfy $\theta_{i_\ell}=b_\ell$ for every $\ell$. Conversely, a library satisfying those constraints follows the same path. Its first request agrees because the pretraining transcript and seed are fixed. If the answers for the first $\ell$ requests agree, the next request is the same deterministic function of the same history and its answer agrees by the constraint at step $\ell+1$. Induction proves the converse, including histories with repeated queries. Thus the posterior given $h$ is the uniform product law on the unfixed coordinates outside $R\cup Q(h)$. To see the normalization directly, a compatible history fixes exactly the coordinates in $R\cup Q(h)$. All $q^{d-|R\cup Q(h)|}$ completions have the same prior conditional mass at $t$.

For a fixed test index in $R\cup Q(h)$, the correct value is available. For every other index, any guess has success $1/q$ since the marginal remains uniform. The test index is independent of the label history, so the optimal conditional success at this history is
$$
\sum_{i\in R\cup Q(h)}w_i+\frac1q\sum_{i\notin R\cup Q(h)}w_i
=\frac1q+\left(1-\frac1q\right)\sum_{i\in R\cup Q(h)}w_i .
$$
Since $|Q(h)\setminus R|\le k$, this is at most (1) for every achievable history and every fixed independent seed. Averaging preserves the bound. An attaining policy asks for the $\min(k,d-|R|)$ largest weights outside $R$ in a fixed tie order. This maximizes the sum because replacing any chosen smaller weight by an omitted larger weight increases it. The policy returns the known answer for covered test indices and a fixed guess for the others. If the protocol requires exactly $k$ calls, further calls can repeat a legal index. This case presumes $d\ge1$. ∎

Lean witnesses include [adaptive trace invariance](lean/RSE/DelayedTransfer.lean#L31), [posterior completions](lean/RSE/DelayedTransfer.lean#L212), and [weighted top-k optimality](lean/RSE/Advanced/AdaptiveLabels.lean#L274).

## 1. Order I — latent-learning separation

### Mathematical statement

Fix integers $q\ge2$, $d\ge1$, and $w\ge2$. Write $G=\mathbb Z/q\mathbb Z$. The hidden library $\Theta$ is uniform on $G^d$ and is shared by all observations. In each document draw a fresh independent uniform mask vector $X\in G^d$. For mechanism $i$, define the two tagged symbols $M_i=(\mathrm{mask},i,X_i)$ and $Y_i=(\mathrm{output},i,X_i+\Theta_i)$. Define the two length-$2d+w$ documents as follows:
$$
\begin{aligned}
D_{\mathrm{loc}}(\theta,x)
  &=(M_0,Y_0,\ldots,M_{d-1},Y_{d-1},\underbrace{\mathrm{pad},\ldots,\mathrm{pad}}_{w}),\\
D_{\mathrm{disp}}(\theta,x)
  &=(M_0,\ldots,M_{d-1},\underbrace{\mathrm{pad},\ldots,\mathrm{pad}}_{w},
     Y_0,\ldots,Y_{d-1}).
\end{aligned}
$$

An observation consists of an independent uniform public start $s\in\{0,\ldots,2d\}$ and the length-$w$ window from a fresh document. After any number of such observations the learner may request $k$ exact coordinates of $\Theta$. Its fresh test index is uniform on $\{0,\ldots,d-1\}$.

**Theorem.** The two complete documents are permutations of each other and each decodes the same library. For every target $a$ with $1/q<a<1$, the local arm reaches $a$ with zero labels for all sufficiently large observation counts. For every dispersed observation count $n$ and $0\le k\le d$, there exists a policy achieving accuracy at least $a$ if and only if
$$
k\ \ge\ K^*_{\mathrm{disp}}(a)=
\left\lceil\frac{d(a-1/q)}{1-1/q}\right\rceil.
\tag{2}
$$

### Proof

**Complete documents.** For fixed $(\theta,x)$, both lists contain each tagged mask and output once and exactly $w$ copies of the padding symbol. The tags identify the two entries for each index. The decoder subtracts the value in $M_i$ from the value in $Y_i$, recovering $\theta_i$. The two full documents also determine each other by reordering. With uniform $\Theta$, each full document therefore has mutual information $d\log q$ about the library, since the prior entropy is $d\log q$ and the posterior entropy is zero.

**Dispersed likelihood.** Number token positions from zero. In the dispersed document $M_i$ is at $i$ and $Y_i$ is at $d+w+i$. Their separation is $d+w>w-1$, the largest possible separation within one window. Fix a start $s$ and a secret vector $\theta$. Define a bijection on the mask vectors by
$$
x'_i=
\begin{cases}
x_i+\theta_i,&Y_i\text{ is in this window},\\
x_i,&Y_i\text{ is outside this window}.
\end{cases}
$$
If $Y_i$ is visible, $M_i$ is outside the window and the visible output under $(\theta,x)$ is the visible output under $(0,x')$. If $M_i$ is visible, $Y_i$ is outside the window and the visible mask is $x_i=x'_i$. The padding and tags are public. Thus the entire observed window at $(\theta,x)$ equals the observed window at $(0,x')$. Translation is invertible in $G$ even for composite $q$, so all window likelihoods agree for every $\theta$. For $n$ observations fix their starts and apply the map independently to each fresh mask vector. The product map is bijective, so the whole transcript likelihood is constant in $\theta$. Including the starts in the transcript multiplies by a factor independent of $\theta$. Consequently every supported dispersed transcript leaves the prior $G^d$ uniform.

**Dispersed supervision.** Apply (1) with $R=\varnothing$ and $w_i=1/d$. For each observation count $n$ the exact optimal accuracy for $0\le k\le d$ is $1/q+(1-1/q)k/d$. The upper bound holds after conditioning on any finite independent private seed. A deterministic policy attains it by asking for the first $k$ distinct coordinates, answering them exactly, and guessing one fixed value otherwise. Since $1-1/q>0$, solving the inequality against $a$ and taking the least integer gives (2). The condition $1/q<a<1$ places this threshold in $\{1,\ldots,d\}$.

**Local exposure and zero-label learner.** The local positions for a pair are $2i$ and $2i+1$. Both lie in the window iff $s\le 2i$ and $s+w-1\ge2i+1$. Thus the eligible starts comprise all integers in the interval
$$
[\max(0,2i+2-w),\,2i].
$$
The upper endpoint is always eligible because $w\ge2$. The first pair has exactly one eligible start, so the minimum hit probability is $p_{\min}=1/(2d+1)$. Let $p_i$ be the actual hit probability for index $i$. The probability of missing $i$ in all $m$ observations is $(1-p_i)^m$, by independence of their starts. When it has seen both shares in any one window, the local learner subtracts them. Otherwise it uses its uniform independent fallback guess in $G$. For each $i$ its accuracy is $1$ on a hit and $1/q$ on a miss. The resulting accuracy and bound are
$$
\begin{aligned}
A_{\mathrm{loc}}(m,0)
 &=\frac1d\sum_{i=0}^{d-1}\left[1-\left(1-\frac1q\right)(1-p_i)^m\right]\\
 &\ge 1-\left(1-\frac1q\right)\left(1-\frac1{2d+1}\right)^m .
\end{aligned}
$$
The last power decreases to zero. For $c=1/q$ and $\rho=1-1/(2d+1)\in(0,1)$, any
$$
n\ \ge\ \left\lceil
 \frac{\log((1-c)/(1-a))}{-\log\rho}
\right\rceil
$$
ensures $(1-c)\rho^m\le1-a$ for every $m\ge n$. This proves the zero-label assertion for the exhibited local policy and completes the separation. ∎

For example, $q=2$ and $a=3/4$ give $K^*_{\mathrm{disp}}=\lceil d/2\rceil$, whereas the local label budget eventually equals zero. Order I uses tagged abstract documents with padding. Order II separately realizes the same type of label separation on the reference selector's depth-two forest under $14\le W\le7d$. [Literal token traversal theorem](lean/RSE/Advanced/TraversalObservations.lean#L218)

### Exact Lean signature

The declaration below is in `RSE.Latent`. The type `Unit` on the dispersed side expresses deterministic attainment. The general upper bound in `dispersed_adaptive_upper` also allows independent finite seeds. [Flagship declaration](lean/RSE/SampleComplexity.lean#L329) · [Independent-seed bound](lean/RSE/SampleComplexity.lean#L19)

```lean
theorem information_equivalent_latent_label_separation
    (q d w : Nat) (hq : 2 ≤ q) (hd : 0 < d) (hw : 2 ≤ w)
    (a : ℝ) (ha : a < 1) (hchance : 1 / (q : ℝ) < a) :
    letI : NeZero q := ⟨by omega⟩

    (∀ θ x : Library d (ZMod q),
      (document .local w θ x).Perm (document .dispersed w θ x) ∧
      decodeLibrary (document .local w θ x) = θ ∧
      decodeLibrary (document .dispersed w θ x) = θ) ∧
    (∃ n, ∀ m ≥ n,
      a ≤ learnerAccuracy .local w (n := m) (localPolicy (A := ZMod q) hd w) 0) ∧
    (∀ n k, k ≤ d →
      ((∃ make : Transcript n d (ZMod q) → Unit → Policy d (ZMod q),
        a ≤ learnerAccuracy .dispersed w make k) ↔ labelThreshold d (1 / (q : ℝ)) a ≤ k))
```

The full-document permutation, public slice equivalence, likelihood reindexing, and minimum-hit lemma are independently named in the [Order I theorem index](lean/docs/THEOREMS.md).

## 2. Order II — information-equivalent full streams with different memory costs

### Mathematical statement

Fix $g\ge2$ groups and $d\ge0$ pairs per group. Let $X=(X_j)_{j<g}$ and $Y=(Y_j)_{j<g}$ be independent uniform elements of $(\mathbb F_2^d)^g$. The delayed task $J$ is independent and uniform on $\{0,\ldots,g-1\}$ and is revealed only after the stream has been read. The target is
$$
\langle X_J,Y_J\rangle=\sum_{i=0}^{d-1} X_{J,i}Y_{J,i}\quad\text{in }\mathbb F_2.
$$

Each pair is stored in one root record and its unique child under the reference RSE selector. A one-pass reader sees the entire serialized token stream, the public token position, and an independent finite seed. Its working memory is its finite internal state. A budget of $S$ bits means at most $2^S$ possible states. The reader cannot revisit the stream and receives no downstream labels.

**Theorem.** The tree and level streams contain the same complete tagged records and each determines $(X,Y)$. A tree reader with $2^{g+1}$ states answers every delayed task exactly for every input. If a level reader with at most $2^S$ states attains accuracy at least $a>1/2$, then
$$
(2a-1)^2\,2^d\le 2^S .
\tag{3}
$$
For fixed $g$ and fixed $a>1/2$, the tree upper bound is constant in $d$, and level needs at least $d+2\log_2(2a-1)$ bits. At $a=1$, the lower bound is $d$ bits.

### Proof

**Realizing the two orders with the selector.** Put $N=gd$ and flatten $(j,i)$ to $u=jd+i$. Fix an injective text encoding $\operatorname{enc}$ of the two bit values. For each $0\le u<N$ let $R_u$ be the string of $2u$ copies of `r` and $C_u$ the string of $2u+1$ copies. These IDs are distinct by length. The root record for $u$ has ID $R_u$, definition consisting of the one payload word $\operatorname{enc}(X_{j,i})$, and a single link to $C_u$. The child has ID $C_u$, definition consisting of $\operatorname{enc}(Y_{j,i})$ and the fixed word `pad`, and an empty link list. The tagged encodings are
$$
\begin{aligned}
L_u &= [\mathrm{start},R_u,\mathrm{definition},\operatorname{enc}(X_{j,i}),
       \mathrm{links},C_u,\mathrm{end}],\\
R'_u &= [\mathrm{start},C_u,\mathrm{definition},\operatorname{enc}(Y_{j,i}),
       \mathrm{pad},\mathrm{links},\mathrm{end}].
\end{aligned}
$$

Each block costs seven tokens. The resolver gives all roots in order, the tokenized source is empty, the depth cap is two, the auxiliary budget is $14N$, and the context cap is $14N+1$. In the first FIFO layer every root has an available, fresh ID. After $u$ accepts the remaining budget is $14N-7u$, so each of these records fits. Its child is appended to the next layer. That layer has the children in the corresponding root order. Their IDs are fresh, every child fits, and none emits a further candidate. Hence the acceptance log is all roots followed by all children. The path keys are $(u)$ for root $u$ and $(u,0)$ for its child. Lexicographic path order puts each root before its child and both before the next root. With the shared EOS delimiter, the serialized streams are exactly
$$
\begin{aligned}
D_{\mathrm{tree}}(X,Y)&=L_0R'_0\,L_1R'_1\,\cdots\,L_{N-1}R'_{N-1}\,\mathrm{EOS},\\
D_{\mathrm{level}}(X,Y)&=L_0\cdots L_{N-1}\,R'_0\cdots R'_{N-1}\,\mathrm{EOS}.
\end{aligned}
$$
Thus both have length $14N+1$ and permute identical blocks. Each payload is the fourth token of a known block and $\operatorname{enc}$ is injective, so either full stream determines $X$ and $Y$. The empty-pair case $d=0$ gives the EOS-only stream and an inner product of zero for every group.

**Explicit tree machine.** Use state $(P,B)\in\mathbb F_2^g\times\mathbb F_2$, initially all zero. At position $14u+3$ set $B$ to the decoded left bit. At position $14u+10$ add $B$ times the decoded right bit to $P_j$, where $j=\lfloor u/d\rfloor$ for the existing pair $u$. All other tokens leave the state unchanged. The group index is determined by the public position, so it consumes no stored state. No update uses this division when $d=0$ because there is no pair. After $m$ pairs,
$$
P_j=\sum_{\substack{0\le u<m\\ u=jd+i}}X_{j,i}Y_{j,i}.
$$
The invariant starts with the empty sum. Pair $m$ updates precisely the term for its group, so induction establishes it through the final EOS. Return $P_J$ after $J$ is revealed. The number of available states is exactly $2^g\cdot2=2^{g+1}$.

**Binary inner products with a one-way state.** Consider independent uniform $x,y\in V=\mathbb F_2^d$, with $D=|V|=2^d$, and a deterministic protocol $m=f(x)\in M$, $\widehat b=h(m,y)\in\mathbb F_2$. We prove its success $p$ obeys
$$
|2p-1|\le \sqrt{|M|/D}.
\tag{4}
$$
For $x\in V$ write $\chi_x(y)=(-1)^{\langle x,y\rangle}$. If $x=z$, the product $\chi_x(y)\chi_z(y)$ is one at every $y$. If $x\ne z$, choose a coordinate $\ell$ where they differ. The involution $y\mapsto y+e_\ell$ reverses the sign of $\chi_x(y)\chi_z(y)$, so the terms cancel in pairs. Therefore
$$
\sum_{y\in V}\chi_x(y)\chi_z(y)=D\,\mathbf 1_{\{x=z\}}.
$$
For each message $m$ let $C_m=f^{-1}(m)$ and $A_m(y)=\sum_{x\in C_m}\chi_x(y)$. Expanding the square and using orthogonality gives
$$
\sum_y A_m(y)^2
 =\sum_{x,z\in C_m}\sum_y\chi_x(y)\chi_z(y)
 =D|C_m|.
$$
Since the cells partition $V$, $\sum_{m,y}A_m(y)^2=D^2$. Put $B_m(y)=(-1)^{h(m,y)}$. The agreement indicator is $(1+\chi_x(y)B_{f(x)}(y))/2$, so
$$
2p-1=D^{-2}\sum_{m,y}A_m(y)B_m(y).
$$
Every $B_m(y)^2=1$, hence $\sum_{m,y}B_m(y)^2=|M|D$. The finite Cauchy–Schwarz inequality bounds the absolute value of the last normalized sum by $D^{-2}\sqrt{D^2|M|D}=\sqrt{|M|/D}$, proving (4).

**Reduction of the physical level reader.** Fix a value of the independent reader seed, a delayed group $J=j$, and all inputs in groups other than $j$. The unfixed pair $(X_j,Y_j)$ remains independent and uniform. The first $7N$ tokens of the level stream are all left blocks. After this prefix the reader's internal state is a function $f(X_j)$ into its existing state set $M$, with all fixed data treated as constants. Given that state, a decoder with $Y_j$ can form the rest of the stream and scan the right blocks and EOS, continuing at the public position $7N$. It then applies the reader's original post-scan answer rule at $j$. This is exactly a one-way protocol of the form used in (4). Thus conditional accuracy is at most $(1+\sqrt{|M|/2^d})/2$ for each choice of fixed data. Averaging over the other groups, seed, and delayed task yields the same bound for the reader's overall accuracy. If that accuracy is at least $a>1/2$, then $0<2a-1\le\sqrt{|M|/2^d}$. Squaring and using $|M|\le2^S$ proves (3). Positivity of $2a-1$ also justifies taking base-two logarithms for the bit bound. ∎

The lower bound holds for any independent law on the delayed group, since the conditional bound is uniform in $j$. The combined flagship below specializes to the uniform task. [General delayed task lower bound](lean/RSE/Advanced/GroupedStreaming.lean#L217) · [One-way bound](lean/RSE/Advanced/ResourceLimits.lean#L140)

### Exact Lean signature

The declaration is in `RSE.Advanced`, with implicit natural parameters `g` and `d` and implicit types `M` and `Seed`. Here `GroupBits g d` is `Fin g → (Fin d → ZMod 2)`, `mean` is the uniform finite average, and `expect seed` uses the specified independent seed law. Its assumption `h` is the achieved level accuracy. [Flagship declaration](lean/RSE/Advanced/GroupedStreaming.lean#L267)

```lean
theorem rse_full_stream_memory_separation [Fintype M] [Fintype Seed] (hg : 2 ≤ g)
    (enc : ZMod 2 → String) (hinj : Function.Injective enc) (seed : Law Seed)
    (step : Seed → Nat → M → Token → M) (initial : Seed → M)
    (answer : Seed → M → Fin g → ZMod 2) (S : Nat) (hs : Fintype.card M ≤ 2^S)
    (a : ℝ) (ha : 1/2 < a)
    (h : a ≤ expect seed (fun s => mean (Fin g) (fun j =>
      mean (GroupBits g d) (fun x => mean (GroupBits g d) (fun y =>
        bit (inner (x j) (y j) = answer s
          (scanTokens (step s) 0 (initial s) (groupedStream .level enc x y)) j)))))) :
    (∀ x y : GroupBits g d, (groupedStream .tree enc x y).Perm
      (groupedStream .level enc x y)) ∧
    (∃ localStep : Nat → ((Fin g → ZMod 2) × ZMod 2) → Token → ((Fin g → ZMod 2) × ZMod 2),
      Fintype.card ((Fin g → ZMod 2) × ZMod 2) = 2^(g+1) ∧
      ∀ (x y : GroupBits g d) (j : Fin g),
        (scanTokens localStep 0 (0,0) (groupedStream .tree enc x y)).1 j = inner (x j) (y j)) ∧
    (2*a-1)^2 * (2:ℝ)^d ≤ (2:ℝ)^S
```

The information-equivalence implication uses the additional [injectivity theorem for each physical stream](lean/RSE/Advanced/GroupedStreaming.lean#L25). A reader with random access, multiple passes, or storage outside the counted state is a different resource model.

## 3. Order III — exact predictive transfer before training

### Mathematical statement

Let $G$ be a finite additive abelian group with $q\ge2$ elements. There are $d\ge1$ independent uniform secrets $\Theta_i\in G$. Mechanism $i$ has $r_i$ ordinary masks and one residual share. In every observation fresh masks $X_{ij}$ are drawn independently and uniformly for every $i$ and $j<r_i$, and the complete shares of that observation are
$$
Z_{ij}=X_{ij}\quad(0\le j<r_i),\qquad
Z_{i,\star}=\Theta_i-\sum_{j<r_i}X_{ij}.
$$
Each admissible layout $\pi$ specifies a public finite exposure law: a draw $S$ specifies the subset of shares visible for each $i$. The draws are independent of the secrets and masks. Their labels and the visible shares are supplied to the learner. With $n$ IID draws, define
$$
p_i(\pi)=\Pr(\text{all shares of mechanism }i\text{ are visible in one draw}),\qquad
\Phi_n(\pi)=\sum_i w_i\left[1-(1-p_i(\pi))^n\right].
$$
The fresh downstream query has fixed law $w_i\ge0$, $\sum_i w_i=1$. It asks for the selected coordinate, after any exact adaptive coordinate labels have been collected.

**Theorem.** For zero labels the optimal success is
$$
A^*(\pi,n,0)=\frac1q+\left(1-\frac1q\right)\Phi_n(\pi).
\tag{5}
$$
For two layouts $\pi_1,\pi_2$, their optimal accuracy difference is
$$
A^*(\pi_1,n,0)-A^*(\pi_2,n,0)
=\left(1-\frac1q\right)\bigl(\Phi_n(\pi_1)-\Phi_n(\pi_2)\bigr).
\tag{6}
$$
The signs and ties coincide exactly. Thus given the public layout laws, task weights, and $n$, evaluating the scores before training identifies any maximizer over a finite candidate family. For $k>0$, the exact optimum is $\mathbb E[B_k(R)]$ from (1), where $R$ records which mechanisms were ever fully exposed. The positive-label assertion holds for an arbitrary joint public draw law independent of the secrets and fresh masks. Equation (5) uses IID draws to obtain the indicated powers.

### Proof

**One-observation likelihood by counting.** Fix a secret value $\theta_i$ and an exposed set $D$ of $m$ shares in one observation of mechanism $i$. If $D$ is proper and the residual share is absent, prescribing the values of $D$ fixes exactly $m$ ordinary masks. There are $q^{r_i-m}$ mask vectors with those values. If $D$ is proper and includes the residual, prescribing $D$ fixes $m-1$ ordinary masks and the residual. At least one ordinary mask is absent. Choose one absent mask. After choosing the other $r_i-m$ free ordinary masks, the single equation for the residual fixes the chosen missing mask uniquely by group subtraction. Thus there are again $q^{r_i-m}$ mask vectors, independently of the prescribed values and $\theta_i$. Dividing by $q^{r_i}$ gives probability $q^{-m}$ for every prescribed tuple on a proper set. If all shares are exposed, they sum to the secret. A tuple with sum unequal to $\theta_i$ has probability zero. A tuple with sum equal to $\theta_i$ fixes the entire mask vector and has probability $q^{-r_i}$.

**Joint posterior.** Fix an achievable full transcript $t$, including the public draw sequence and all observed share values, and let $R(t)$ be the set of mechanisms fully exposed in at least one draw. For $i\in R(t)$, the sum from any full exposure fixes a value $\widehat\theta_i(t)$. Different full exposures are consistent because $t$ is achievable. Conditioned on the public draw sequence and a library $\theta$, the mask choices are independent across observation and mechanism. The conditional likelihood is the product of the factors just computed. It is zero unless $\theta_i=\widehat\theta_i(t)$ for every $i\in R(t)$. For each compatible $\theta$, its value is the same positive product, since proper exposures contribute $q^{-|D|}$ and compatible full exposures contribute $q^{-r_i}$. The probability of the public draw sequence is independent of the library. Multiplying by the uniform prior and normalizing therefore yields
$$
\Pr(\Theta=\theta\mid t)=
\begin{cases}
q^{-(d-|R(t)|)},&\theta_i=\widehat\theta_i(t)\;\text{for every }i\in R(t),\\
0,&\text{otherwise}.
\end{cases}
\tag{7}
$$
All unfixed coordinates are consequently independent and uniform. The counting argument uses a separate mask vector on each observation. Its probabilities cannot be multiplied in this way for multiple views of the same mask vector.

**Optimal policy and the average.** Apply (1) to (7). At each supported $t$, all adaptive policies have conditional success at most $B_k(R(t))$. The policy that reads off the recovered values, queries the largest remaining weights, and predicts from the known coordinates attains this conditional bound at every $t$. Therefore averaging gives the exact optimal value, also when the public draws are correlated. In particular with zero labels,
$$
A^*(\pi,n,0)=\frac1q+\left(1-\frac1q\right)
\sum_i w_i\,\Pr(i\in R).
$$
The last equality is linearity of expectation over the recovered-coordinate indicators. It requires no independence between different mechanisms' visibility events. Under IID draws, the events of missing a fixed mechanism on successive observations are independent with the same probability $1-p_i(\pi)$. Thus $\Pr(i\in R)=1-(1-p_i(\pi))^n$, which gives (5). The zero-draw case uses the empty product equal to one and gives accuracy $1/q$. Subtract (5) for the two layouts to obtain (6). Since $q\ge2$, the coefficient is strictly positive, so it preserves strict comparisons and equality. ∎

**Computing the public hit law from token positions.** Suppose a document of length $L\ge1$ uses uniform length-$W$ windows, clipped to $w'=\min(W,L)$, and let $P\subseteq\{0,\ldots,L-1\}$ be the nonempty set of positions needed to see all relevant shares. A full hit occurs iff $\max(0,\max P-w'+1)\le s\le\min(\min P,L-w')$. Counting integers in this interval and dividing by the $L-w'+1$ valid starts gives
$$
p(P)=\frac{[\min(\min P,L-w')-\max(0,\max P-w'+1)+1]_+}{L-w'+1}.
$$
The fixed lexical scorer uses whole emitted record blocks as its required sets. Equation (5) applies when the exposure sets really reveal the declared mechanism shares under the specified law. The lexical score and the masked-mechanism score each have separate definitions and guarantees. [Token hit count](lean/RSE/Predictive/Accessibility.lean#L27) · [Bridge from geometry to full-share hits](lean/RSE/Predictive/PredictiveTransfer.lean#L110)

**Two exact checks.** The token fixture uses four seven-token records, a source token, and EOS. Subtree gives $(r_0,c_0,r_1,c_1)$ and level gives $(r_0,r_1,c_0,c_1)$. A 14-token window in this 30-token document has 17 starts. The first two blocks occupy positions $1$ through $14$ and are jointly visible at exactly one start. A dependence between the first and third blocks cannot fit. Hence the dependency $(r_0,c_0)$ has tree/level hit scores $(1/17,0)$, and $(r_0,r_1)$ has $(0,1/17)$. Equal weights yield $1/34$ in both orders. Also, the saturated exposure score can reverse the one-draw ranking. With equal weights and hit vectors $(1,0)$ and $(9/20,9/20)$, the first vector wins at $n=1$ by $1/2>9/20$. At $n=2$ the second wins by $279/400>1/2$. [Exact serialized fixture](lean/RSE/Predictive/Examples.lean#L41) · [Saturation reversal](lean/RSE/Predictive/NonIdentifiability.lean#L39)

### Exact Lean signatures

The declarations are in `RSE.Predictive` with `{d n : Nat}`, `{r : Fin d → Nat}`, and `{A S : Type*}` in the surrounding section. The first signature proves upper bound and attainment for `publicCurve` when `c = chance A`. The second makes the algebraic difference and order equivalence explicit for any `c < 1` and weights summing to one. The Bayes interpretation of that comparison uses the first signature with nonnegative weights, an available index, and the finite-group chance. [Public adaptive optimum](lean/RSE/Predictive/PublicExposure.lean#L25) · [IID comparison](lean/RSE/Predictive/PublicExposure.lean#L143)

```lean
theorem public_exposure_adaptive_topk_optimal [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype S]
    (draws : Law (Fin n → S)) (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (fallback : Fin d) (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : Nat) :
    (∀ policy : (Fin n → S) → ShareValues n r A → Policy d A,
      publicAccuracy draws expose w k policy ≤ publicCurve draws expose (chance A) w k) ∧
    ∃ policy : (Fin n → S) → ShareValues n r A → Policy d A,
      publicAccuracy draws expose w k policy = publicCurve draws expose (chance A) w k
```

```lean
theorem iid_public_predictive_order_sign_exact [Fintype S] (first second : Law S)
    (exposeFirst exposeSecond : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (c : ℝ) (hc : c < 1) (w : Fin d → ℝ) (ht : ∑ i, w i = 1) (n : Nat) :
    let a₁ := publicCurve (iidExposure first n) exposeFirst c w 0
    let a₂ := publicCurve (iidExposure second n) exposeSecond c w 0
    let φ₁ := saturatedScore (publicHit first (fullyVisible exposeFirst)) w n
    let φ₂ := saturatedScore (publicHit second (fullyVisible exposeSecond)) w n
    a₁ - a₂ = (1-c) * (φ₁ - φ₂) ∧ (a₂ < a₁ ↔ φ₂ < φ₁) ∧ (a₁ = a₂ ↔ φ₁ = φ₂)
```

## 4. Order II — recursion improves acquisition at a matched budget cap

### Mathematical statement

Use the paired depth-two forest from Section 2 with $d\ge1$ roots. Let $G$ be a finite additive abelian group of size $q$, and fix an injective value encoding $\operatorname{enc}:G\to\mathrm{String}$. Draw the library $\Theta$ uniformly from $G^d$. Root $j$ has a fixed definition $x_j$ and a link to its unique child. The child has definition $[\operatorname{enc}(\Theta_j),\mathrm{pad}]$ and no outgoing links. Every block costs seven tokens. The root definitions, IDs, and links are fixed independently of $\Theta$.

Compare the depth-one selector, which can retrieve only the roots, with the depth-two selector, which can follow their links. Both have auxiliary cap $14d$ and both serialize their selected blocks in level order with the same EOS. Call the resulting streams $D_{\mathrm{direct}}(\Theta)$ and $D_{\mathrm{recursive}}(\Theta)$.

**Theorem.** For every fixed $i\in\{0,\ldots,d-1\}$ and every direct predictor $f$, $\Pr[f(D_{\mathrm{direct}}(\Theta))=\Theta_i]=1/q$. There exists a recursive predictor $g$ with $\Pr[g(D_{\mathrm{recursive}}(\Theta))=\Theta_i]=1$.

### Proof

All $d$ root IDs are distinct and their lookups succeed. The initial cap covers all $14d$ tokens of the possible root and child blocks. In each arm the first layer therefore accepts all roots in order. The depth-one arm ends after that layer and spends $7d$. The depth-two arm still has $7d$ tokens of budget, and each root supplies a distinct fresh child ID. The second layer accepts all $d$ children in order and the selector spends exactly $14d$. Both arms use the same level serialization. The difference between their observable records is produced by selection.

The direct stream consists entirely of the fixed root blocks and EOS, so it is the same list $t_0$ for every library. For any $f$, the output $b=f(t_0)$ is fixed. Exactly $q^{d-1}$ of the $q^d$ possible libraries have $\Theta_i=b$, giving success $1/q$. Conditioning on any independent random seed gives the same bound for randomized predictors.

In the recursive stream, child $i$ follows the $d$ roots and $i$ earlier children. Its first definition word is at zero-based position $7(d+i)+3$. That word is $\operatorname{enc}(\Theta_i)$. Inverting $\operatorname{enc}$ on its image determines $\Theta_i$ for every possible library and yields success one. ∎

**Supervision consequence.** With a fixed target $i$ and access to the same exact coordinate labels as in (1), a target accuracy greater than $1/q$ requires one label in the direct arm and zero in the recursive arm. If instead a uniform test index is drawn after the label phase, the direct posterior has $R=\varnothing$. Equation (1) then gives optimal direct accuracy
$$
\frac1q+\left(1-\frac1q\right)\frac{\min(k,d)}{d}.
$$
For $q\ge2$ and $1/q<a\le1$, the direct minimum is $\lceil d(a-1/q)/(1-1/q)\rceil$, whereas the recursive minimum is zero because the full recursive stream determines all coordinates. These thresholds are mathematical corollaries of the zero-label Lean declaration and the product-posterior result in (1).

The matched resource is the auxiliary cap. The two arms spend different numbers of tokens. The conclusion concerns direct retrieval restricted to the resolved roots. A global retriever allowed to look up every root and child ID can emit the same recursive records in the same order within $14d$. [Depth-one acceptance](lean/RSE/Advanced/RecursiveSelection.lean#L6) · [Coverage separation](lean/RSE/Advanced/RecursiveSelection.lean#L19) · [Global retrieval witness](lean/RSE/Advanced/RecursiveSelection.lean#L36) · [Payload positions](lean/RSE/Advanced/TraversalBridge.lean#L412)

### Exact Lean signature

The declaration is in `RSE.Advanced` with the definitions from `RSE.Latent` in scope. `probability (Library d A)` uses the uniform law on the full library. [Zero-label separation](lean/RSE/Advanced/RecursiveSelection.lean#L53)

```lean
theorem recursive_selection_latent_transfer_gap [AddCommGroup A] [Fintype A] [DecidableEq A]
    (encode : A → String) (injective : Function.Injective encode) (x : Nat → String) (i : Fin d) :
    (∀ predict : List Token → A, probability (Library d A)
      (fun θ => θ i = predict (directTokens x (printValues encode θ) d)) = chance A) ∧
    ∃ predict : List Token → A, probability (Library d A)
      (fun θ => θ i = predict (referenceTokens .level x (printValues encode θ) d)) = 1
```

## 5. Order II — shared acquisition versus acquisition after task revelation

### Mathematical statement

Let $\Theta,T,U,Q,A,O$ be finite sets of worlds, pretraining transcripts, tasks, test queries, answers, and common acquisition actions, with $A$ nonempty. Draw a world $\theta$ from a prior $\mu$, a transcript $t$ from the law $K_\theta$, and a task $u$ from a fixed law $\nu$ independently of the world and transcript. After acquisition, draw the final query $q$ from the test law for $u$. The reward is one when the readout returns the target value $a^*(\theta,u,q)\in A$ and zero otherwise. A shared policy can choose up to $k$ actions using $t$ and the preceding answers, and its final readout can use both $u$ and $q$. A task-specific policy also knows $u$ during acquisition and may use its finite action set $D_u$.

For each $u$, there is a map $\ell_u:O\to D_u$. At every world, the task oracle's answer to $\ell_u(o)$ equals the common oracle's answer to $o$. Put $A(s,u)$ for the success of shared policy $s$ evaluated on task $u$, and $V_u$ for the optimum of the task-specific acquisition policy on that task at budget $k$.

**Theorem.** Both optima are attained, and
$$
V_{\mathrm{shared}}
=\max_s\sum_u\nu(u)A(s,u)
\quad\le\quad
\sum_u\nu(u)V_u
=V_{\mathrm{specific}}.
\tag{8}
$$
The exact gap satisfies
$$
V_{\mathrm{specific}}-V_{\mathrm{shared}}
=\min_s\sum_u\nu(u)\bigl[V_u-A(s,u)\bigr].
\tag{9}
$$
In particular, equality holds exactly when one shared acquisition policy is optimal on every task with positive probability.

### Proof

A bounded acquisition strategy is a finite tree. A leaf gives a readout. An action node chooses a legal action and has one continuation for each possible answer. The sets of trees at depth zero are finite and nonempty because the readout's arguments are finite and a constant answer exists. At depth $k+1$, the set is the union of leaves and action nodes whose continuations are drawn from finite sets of depth-$k$ trees. Induction gives finiteness. Choosing one tree for each $t$, or for each $(u,t)$ in the task-specific model, also gives finite nonempty policy sets. Consequently the shared optimum and each $V_u$ are attained.

Fix a shared tree and a task $u$. Replace every common action $o$ in the tree by $\ell_u(o)$, and substitute $u$ into each readout. This gives a legal task-specific tree of the same depth. A leaf returns exactly the shared answer for $(u,q)$. At an action node the two oracles return the same value by compatibility, so both runs continue on the corresponding branch. Induction on depth gives equality of predictions for every world, transcript, and query. Thus $A(s,u)\le V_u$ for each $s,u$. Averaging over $\nu$ and maximizing gives (8). A family of task-specific trees attaining every $V_u$ attains the average on the right.

To obtain (9), subtract the maximum defining $V_{\mathrm{shared}}$ from the constant $\sum_u\nu(u)V_u$. All summands of the minimizing deficit are nonnegative by the specialization argument. The finite minimum is zero exactly when its attaining policy has zero deficit for every $u$ with $\nu(u)>0$. This gives the equality criterion. ∎

Equations (9) and the equality criterion are mathematical consequences of the finite attainment and pointwise specialization in the checked results. They allow the general action sets to differ. The example below isolates task timing by giving both arms the same coordinate oracle. The Lean theorem concerns acquisition actions and task-aware readout. Using the same comparison for a layout decision requires specifying the layouts as admissible choices in an acquisition model. [Specialization identity](lean/RSE/Advanced/SharedAcquisition.lean#L22) · [Attained optima](lean/RSE/Advanced/SharedAcquisition.lean#L63)

### Exact strict example

Let the world be two independent fair bits $(B_0,B_1)$, the pretraining transcript be constant, and the task ask for $B_U$ for an independent uniform $U\in\{0,1\}$. Every action reveals one chosen bit exactly. With one action, a shared policy must either stop or fix its queried index $j$ before $U$ is known. Stopping gives accuracy $1/2$. Querying $j$ gives certainty on $U=j$. Conditional on the response, the other bit is still uniform, so every predictor has accuracy $1/2$ on $U\ne j$. Returning the acquired value for its own task and guessing zero for the other attains
$$
V_{\mathrm{shared}}=\tfrac12\cdot1+\tfrac12\cdot\tfrac12=\tfrac34.
$$
The task-specific policy queries $U$ and attains $V_{\mathrm{specific}}=1$, giving an exact gap of $1/4$. It follows that perfect accuracy needs two shared queries and one task-specific query in this example. Zero queries give only chance. [Strict example in Lean](lean/RSE/Advanced/SharedAcquisition.lean#L144)

### Exact Lean signatures

The declarations are in `RSE.Advanced`. The general theorem uses `{Θ T U Q A O : Type u}` and `{Act : U → Type u}`, where `Act u` is the mathematical $D_u$.

```lean
theorem shared_and_task_specific_optima [Fintype Θ] [Fintype T] [Fintype U]
    [Fintype Q] [Fintype A] [Nonempty A] [Fintype O] [∀ u, Fintype (Act u)]
    (problem : (u : U) → Problem Θ Unit Q A (Act u)) (common : Θ → O → A)
    (legal : ∀ u, O → Act u)
    (agree : ∀ u θ o, (problem u).oracle θ () (legal u o) = common θ o)
    (prior : Law Θ) (pretrain : Θ → Law T) (tasks : Law U) (k : Nat) :
    let shared := sharedAcquisitionScore (fun u => (problem u).test ())
      (fun θ u => (problem u).target θ ()) common prior pretrain tasks (k := k)
    ∃ (s : T → Strategy (U × Q) A O k) (p : ∀ u, T → Strategy Q A (Act u) k),
      (∀ r, shared r ≤ shared s) ∧
      (∀ r : ∀ u, T → Strategy Q A (Act u) k,
        expect tasks (fun u => score (problem u) prior pretrain () (r u)) ≤
          expect tasks (fun u => score (problem u) prior pretrain () (p u))) ∧
      shared s ≤ expect tasks (fun u => score (problem u) prior pretrain () (p u))
```

```lean
theorem shared_acquisition_strict_example :
    (∀ s : TwoBitShared, twoBitSharedScore s ≤ 3/4) ∧
    (∃ s : TwoBitShared, twoBitSharedScore s = 3/4) ∧
    (∃ policy : Fin 2 → Unit → Strategy Unit (ZMod 2) (Fin 2) 1,
      expect (Information.uniform (Fin 2)) (fun u =>
        score (twoBitTask u) (Information.uniform TwoBitWorld) (fun _ => point ()) () (policy u)) = 1) ∧
    (3/4 : ℝ) < 1
```

## 6. Order II — local causal commutation implies global agreement

### Mathematical statement

Index the nodes of a directed acyclic computation in topological order, so any parent of node $i$ has index $j<i$. Let $\ell_i\in L$ and $h_i\in H$ be the realized low- and high-level node values, $\alpha_i:L\to H$ the abstraction at $i$, and $F_i:H^{\{j:j<i\}}\to H$ the high-level update. Each $F_i$ may ignore earlier nodes that are outside its parent set. A surgical intervention assigns a common high-level value $\eta_i\in H$ at a targeted node and otherwise leaves that node's update in place.

Assume the high-level trace follows $F_i$ at untargeted nodes and equals $\eta_i$ at targeted nodes. Assume the low-level trace satisfies the corresponding equality after abstraction: $\alpha_i(\ell_i)=F_i((\alpha_j(\ell_j))_{j<i})$ at untargeted nodes and $\alpha_i(\ell_i)=\eta_i$ at targeted nodes. The untargeted equation is local commutation along the realized trace. The targeted equation is intervention compatibility.

**Theorem.** Under these assumptions, $\alpha_i(\ell_i)=h_i$ for every node $i$.

### Proof

Proceed by strong induction on $i$. At a targeted node both the abstracted low-level value and the high-level value equal the assigned value $\eta_i$. At an untargeted node, the induction hypothesis gives $\alpha_j(\ell_j)=h_j$ for every $j<i$. The two predecessor tuples are equal by equality in every coordinate. Applying the same $F_i$ to these equal tuples gives equal outputs. The assumptions identify those outputs with $\alpha_i(\ell_i)$ and $h_i$. At $i=0$ the predecessor tuple is empty and the same argument uses no prior equality. Induction proves agreement at every node, and hence any readout of the agreed abstracted values agrees as well. ∎

The theorem applies to each intervention for which the two realized traces satisfy the stated assumptions. A condition quantified over every allowed parent tuple and every compatible intervention is sufficient to apply it across an intervention family. The Lean theorem itself assumes the two realized step equations for the common intervention.

**Why single-site checks are insufficient.** Take baseline inputs $(a,b)=(\mathrm{false},\mathrm{false})$, low output $a\land b$, and high output always false. Replacing only $a$ leaves $b$ false, so both outputs are false for either replacement value. Replacing only $b$ has the same property. The joint intervention $(a,b)=(\mathrm{true},\mathrm{true})$ gives low output true and high output false. These single-site tests therefore fail to establish the local commutation premise at the jointly reached parent configuration. [Lean counterexample](lean/RSE/CausalComposition.lean#L18)

### Exact Lean signature

The declaration is in `RSE.Advanced` with implicit types `L` and `H`. `Fin i` indexes the earlier nodes, and `intervene i` is `some` at a surgically assigned node and `none` elsewhere. [Topological induction](lean/RSE/Advanced/AbstractionComposition.lean#L12)

```lean
theorem dag_local_commutation_implies_global (α : Nat → L → H)
    (low : Nat → L) (high : Nat → H)
    (equation : (i : Nat) → (Fin i → H) → H)
    (intervene : Nat → Option H)
    (highStep : ∀ i, high i = (intervene i).getD (equation i (fun j => high j.val)))
    (lowStep : ∀ i, α i (low i) =
      (intervene i).getD (equation i (fun j => α j.val (low j.val)))) :
    ∀ i, α i (low i) = high i
```

## 7. Order IV — predictive representation and approximate transfer

Let $\Theta$ be the finite latent world, $T$ the full observation transcript, and $Z$ the representation sampled from a channel $E(\,\cdot\mid T)$ with no additional dependence on $\Theta$. Fix a common task and a label budget. An action is a full legal adaptive strategy tree, including its response to the test query at each leaf. Let $V_T$ and $V_Z$ be the greatest attainable expected rewards using $T$ and $Z$, respectively. Both optima exist by finiteness. The reward of a fixed world and strategy is in $[0,1]$.

### Adaptive value and the information lost by the channel

For a joint law $J(\theta,t,z)$, form the comparison law
$$
J^*(\theta,t,z)=J_Z(z)J_{\Theta\mid Z}(\theta\mid z)J_{T\mid Z}(t\mid z).
$$
This law preserves the $(\Theta,Z)$ marginal. It also makes the transcript and world conditionally independent given the representation. Write $D=\mathbb E_Z\,\mathrm{TV}(J_{\Theta,T\mid Z},J_{\Theta\mid Z}J_{T\mid Z})$, with $\mathrm{TV}(P,Q)=\tfrac12\sum_x|P(x)-Q(x)|$. Factoring $J_Z(z)$ out of the inner sum gives $\mathrm{TV}(J,J^*)=D$.

A transcript policy can sample $Z$ through $E$ and run any representation strategy tree. For a fixed transcript, the average reward of that randomized tree cannot exceed the best available tree, so $V_T\ge V_Z$. For the reverse bound on the gap, run a transcript-optimal strategy under both $J$ and $J^*$. The expected rewards differ by at most $D$, since for $f\in[0,1]$, $\mathbb E_P f-\mathbb E_Q f\le\sum_x(P(x)-Q(x))_+$. Under $J^*$, conditional on $Z=z$, drawing a transcript selects a strategy independently of the world. Its average reward is at most the best strategy's reward at $z$, computed with the shared $(\Theta,Z)$ law. This proves $0\le V_T-V_Z\le D$.

For any finite joint law of $(\Theta,A)$, mutual information is $\mathbb E[\log P(\Theta\mid A)-\log P_\Theta(\Theta)]$. This is the density-ratio formula with $P(\theta,a)=P_A(a)P(\theta\mid a)$ substituted at each positive-mass pair. Terms with zero mass contribute zero. Apply the same formula in each supported conditional row at $Z=z$. For supported $(t,z)$, the factor $E(z\mid t)$ cancels in the posterior of $\Theta$, giving $J(\Theta\mid t,z)=J(\Theta\mid t)$. Therefore
$$
I(\Theta;T\mid Z)
=\mathbb E_J[\log J(\Theta\mid T)-\log J(\Theta\mid Z)]
=I(\Theta;T)-I(\Theta;Z).
$$
The last equality holds because the two projections have the same world prior, so its log term cancels. The product of the row marginals is positive on the support of the corresponding joint row. Finite Pinsker applies in each row, and $(\mathbb E X)^2\le\mathbb E X^2$ gives
$$
0\le V_T-V_Z\le D
\le \sqrt{\tfrac12\bigl(I(\Theta;T)-I(\Theta;Z)\bigr)}.
$$
If a sufficient summary is decoded correctly with probability $1-\eta$, the original and decoded policies run the same tree and encounter the same oracle replies on a correct decode in the same world. Their reward difference is at most one on a decoding error, so the implemented summary policy loses at most $\eta$. [Adaptive strategies](lean/RSE/Representation/AdaptiveRepresentation.lean) · [Conditional information](lean/RSE/Representation/ConditionalInformation.lean)

### From masked exposure to a certified accuracy gap

In the Order III experiment, a public draw independent of the uniformly sampled library and fresh masks specifies which shares are visible. Let $R(T)$ be the coordinates whose complete share sets are visible in some window. Summing visible complete shares recovers the values in $R(T)$. For missing shares the Order III mask reindexing bijection gives equal likelihood to all consistent libraries, so the posterior is uniform over the consistent fiber. If the alphabet has $q$ elements, the posterior vector $p_i(T)$ of coordinate $i$ is a one-hot vector $e_{\theta_i}$ for $i\in R(T)$ and the uniform vector $u=(1/q,\ldots,1/q)$ otherwise.

For a categorical target $Y$ with posterior $p$, any real score vector $f$ has conditional Brier risk
$$
\mathbb E\|f-e_Y\|_2^2=1-\|p\|_2^2+\|f-p\|_2^2.
$$
This follows by expanding the square and using $\mathbb E e_Y=p$ and $\|e_Y\|_2^2=1$. Averaging the first term over the task weights and transcripts gives the masked Bayes floor $1-V_0$, where $V_0$ is the Order III zero-label curve. The second term gives the excess $E=\sum_i w_i\,\mathbb E\|f_i-p_i(T)\|_2^2$, with the task weights $w_i\ge0$ summing to one.

Every deterministic prediction has accuracy $1/q$ at a uniform-posterior coordinate, so its deficit there is zero. At a revealed coordinate, a wrong argmax $b$ for the true value $a$ gives $f_b\ge f_a$. Then
$$
\|f-e_a\|_2^2\ge(1-f_a)^2+f_b^2
\ge \tfrac12((1-f_a)+f_b)^2\ge\tfrac12 .
$$
A wrong decision loses one and a correct decision loses zero. Averaging proves $0\le V_0-A\le2E$ for the realized argmax accuracy $A$. The coefficient two is sharp on the binary tie $(1/2,1/2)$ at a revealed value disfavored by the tie rule. For layouts $1,2$ with ideal gap $G=V_{0,1}-V_{0,2}$, subtract the two deficits to obtain
$$
G-2E_1 \le A_1-A_2\le G+2E_2 .
$$
A positive lower endpoint certifies layout 1 and a negative upper endpoint certifies layout 2. Practical equivalence at margin $\tau\ge0$ requires the entire interval to lie in $[-\tau,\tau]$. The binary fixture has $G=1/2$ and a first-layout pointwise excess of $2/25$ for scores $(4/5,1/5)$ on a known target, giving lower bound $17/50$. [Masked bridge](lean/RSE/Representation/MaskedPredictiveBridge.lean) · [Exact fixtures](lean/RSE/Representation/Examples.lean)

### A concrete policy for positive label budgets

The summary records either an unknown symbol or the recovered value at each coordinate. Decode to the nearest vector among $\{u,e_a:a\in G_q\}$ for each coordinate, where $G_q$ denotes the alphabet. For $q>1$ the minimum squared code distance is $\Delta=1-1/q$. Two distinct atoms are squared distance two apart, and the squared distance from $u$ to an atom is $(1-1/q)^2+(q-1)/q^2$. If the nearest decoder disagrees with the true code $p_i$, then
$$
\Delta
\le \|\widehat p_i-p_i\|_2^2
\le 2\bigl(\|\widehat p_i-f_i\|_2^2+\|f_i-p_i\|_2^2\bigr)
\le 4\|f_i-p_i\|_2^2.
$$
The middle step follows by expanding the square, and the last is nearest-code optimality. Thus the probability of any summary mismatch is at most $\min\{1,4\sum_i E_i/(1-1/q)\}$, where $E_i=\mathbb E\|f_i-p_i\|_2^2$ and the sum is unweighted. Use exactly the verified top-$k$ plan from (1) on the decoded summary. On a correct whole-summary decode this is the same plan as the ideal learner's, so its label history and reward agree. Every other case costs at most one in reward. Hence the stated mismatch bound also bounds the loss relative to the exact Order III curve at budget $k$. Zero task weights are permitted, and the bound uses the unweighted errors because an error can change which labels the plan requests. [Decoder and policy](lean/RSE/Representation/SummaryDecoder.lean)

### IID concentration, bounded optimization and the masked winner

For a bounded loss $X\in[0,B]$, $B>0$, normalize $Y=X/B$ and write $u=\mathbb E Y$. Convexity gives $e^{tY}\le1-Y+Ye^t$ for $t\ge0$. With $M(t)=1-u+ue^t>0$ and $r(t)=ue^t/M(t)$, the second derivative of $\log M(t)$ is $r(t)(1-r(t))\le1/4$. The function $t^2/8+ut-\log M(t)$ and its first derivative both vanish at zero, and its second derivative is nonnegative. Thus $\mathbb E e^{t(Y-u)}\le e^{t^2/8}$. After rescaling, $\mathbb E e^{t(X-\mathbb E X)}\le e^{t^2 B^2/8}$.

For $n>0$ IID samples the exponential moment of the centered sum factors into $n$ single-draw moments. On the event $\overline X-\mathbb E X\ge\varepsilon$, the exponential of $t$ times that sum is at least $e^{tn\varepsilon}$. Taking expectations and dividing by this threshold gives $\exp(nt^2B^2/8-tn\varepsilon)$. Choosing $t=4\varepsilon/B^2$ gives $e^{-2n\varepsilon^2/B^2}$. Using $B-X$ gives the other tail. The two-sided event and a union over a fixed finite class $H$ give a failure probability at most
$$
\min\{1,\,2|H|e^{-2n\varepsilon^2/B^2}\}.
$$
For a fixed decoder's IID error indicators, invert the one-sided tail at $\alpha\in(0,1)$ to obtain an upper confidence endpoint $\min\{1,\widehat e+\sqrt{\log(1/\alpha)/(2n)}\}$ with confidence at least $1-\alpha$.

On the uniform generalization event, an empirical $\xi$-minimizer $\hat h$ has $L(\hat h)\le\inf_{h\in H}L(h)+2\varepsilon+\xi$, by comparing the empirical and population losses at $\hat h$ and a population minimizer. A simplex-valued predictor has squared one-hot loss at most two, since $\sum_a f_a^2\le1$ and $\|f-e_y\|^2=1-2f_y+\sum_a f_a^2$. This applies to the weighted masked loss. With one fresh library and transcript per independent training draw, the theorem identifies the population loss with masked Brier risk. If the ideal gap exceeds twice the sum of the approximation error above the Bayes floor, $2\varepsilon$, and $\xi$, the one-sided accuracy certificate proves a winner with probability at least one minus the displayed failure bound for $B=2$. [Concentration](lean/RSE/Representation/IIDHoeffding.lean) · [Masked IID winner](lean/RSE/Representation/RestrictedPredictiveLearning.lean)

### Counterexamples and compositional scope

Independent nuisance signs give a predicted embedding with zero squared loss and identity covariance while every decoder's accuracy on an independent binary target is $1/2$. For composition, consider the earliest disagreement in the queried node's predecessor-closed region. At that node the parent inputs still agree, so the output error implies a local primitive error on the reference inputs. Taking probabilities gives the ancestor-local union bound. For sequential conditional failure at most $\varepsilon$, survival satisfies $s_{j+1}\ge(1-\varepsilon)s_j$, so $s_m\ge(1-\varepsilon)^m$. In the quantitative DAG theorem the triangle inequality bounds a node by $\epsilon_i+\sum_{j<i}L_{ij}B_j$. Strong induction with nonnegative $L_{ij}$ propagates this bound. A targeted intervention fixes the node's reference value and cuts incoming terms, leaving its own residual $\epsilon_i$. Expanding the recurrence yields the weighted path sum. [Nuisance witness](lean/RSE/Representation/CollapseAndIdentifiability.lean) · [Composition](lean/RSE/Representation/PrimitiveComposition.lean) · [DAG bounds](lean/RSE/Representation/RobustAbstraction.lean)

### Exact Lean signatures

The blocks below are generated by Lean's declaration printer. The audit lists additional definitions, sharpness examples, and scope conditions. [All Order IV signatures](lean/docs/ORDER_IV_SIGNATURES.txt) · [Order IV results and assumptions](lean/docs/ORDER_IV_RESULTS.md)

~~~lean
RSE.Representation.adaptive_value_gap_le_posterior_tv.{u_1, u_2, u_3, u_4} {X : Type u_1} {T : Type u_2} {Z : Type u_3}
  {D : Type u_4} [Fintype X] [Fintype T] [Fintype Z] [Nonempty (X × T)] [Fintype D] [Nonempty D] [Nonempty X]
  (J : RSE.Advanced.Law (X × T)) (E : T → RSE.Advanced.Law Z) (r : X → D → ℝ)
  (hr : ∀ (x : X) (a : D), 0 ≤ r x a ∧ r x a ≤ 1) :
  0 ≤ value J r - value (representationMarginal (represent J E)) r ∧
    value J r - value (representationMarginal (represent J E)) r ≤ posteriorDistortion (represent J E)
~~~

~~~lean
RSE.Representation.conditional_information_eq_mutual_information_difference.{u_1, u_2, u_3} {X : Type u_1}
  {T : Type u_2} {Z : Type u_3} [Fintype X] [Fintype T] [Fintype Z] [Nonempty X] [Nonempty (X × T)]
  (p : RSE.Advanced.Law (X × T)) (E : T → RSE.Advanced.Law Z) :
  conditionalInformation (represent p E) =
    RSE.Advanced.fullTranscriptMI p - RSE.Advanced.fullTranscriptMI (representationMarginal (represent p E))
~~~

~~~lean
RSE.Representation.masked_order_predictive_loss_certificate.{u_1, u_3} {d n : ℕ} {r : Fin d → ℕ} {A : Type u_1}
  [AddCommGroup A] [Fintype A] [DecidableEq A] {S : Type u_3} [Fintype S] (draw₁ draw₂ : RSE.Advanced.Law (Fin n → S))
  (exp₁ exp₂ : S → (i : Fin d) → Finset (RSE.Predictive.ShareIndex (r i))) (w : Fin d → ℝ) (hw : ∀ (i : Fin d), 0 ≤ w i)
  (ht : ∑ i, w i = 1) (f₁ f₂ : MaskedObs (Fin n → S) n r A → Fin d → A → ℝ) :
  let E₁ := fun s j => exp₁ (s j);
  let E₂ := fun s j => exp₂ (s j);
  let G :=
    RSE.Predictive.publicCurve draw₁ exp₁ (RSE.Latent.chance A) w 0 -
      RSE.Predictive.publicCurve draw₂ exp₂ (RSE.Latent.chance A) w 0;
  let e₁ := maskedRisk draw₁ E₁ w f₁ - maskedFloor draw₁ E₁ w;
  let e₂ := maskedRisk draw₂ E₂ w f₂ - maskedFloor draw₂ E₂ w;
  let actual := maskedAccuracy draw₁ E₁ w f₁ - maskedAccuracy draw₂ E₂ w f₂;
  G - 2 * e₁ ≤ actual ∧ actual ≤ G + 2 * e₂
~~~

~~~lean
RSE.Representation.masked_decoded_topk_transfer_bound.{u_1, u_2} {A : Type u_1} [AddCommGroup A] [Fintype A]
  [DecidableEq A] {d n : ℕ} {r : Fin d → ℕ} {S : Type u_2} [Fintype S] (draws : RSE.Advanced.Law (Fin n → S))
  (expose : S → (i : Fin d) → Finset (RSE.Predictive.ShareIndex (r i))) (fallback : Fin d) (w : Fin d → ℝ)
  (hw : ∀ (i : Fin d), 0 ≤ w i) (ht : ∑ i, w i = 1) (k : ℕ) (hq : 1 < Fintype.card A)
  (f : MaskedObs (Fin n → S) n r A → Fin d → A → ℝ) :
  let E := fun s j => expose (s j);
  let B := fun i => maskedExpect draws E fun x t => sqError (f t i) (code (summary (E t.1) t.2 i));
  let p := fun s t => topkSummaryPolicy fallback w k (decodeMasked (f (s, t)));
  0 ≤
      RSE.Predictive.publicCurve draws expose (RSE.Latent.chance A) w k -
        RSE.Predictive.publicAccuracy draws expose w k p ∧
    RSE.Predictive.publicCurve draws expose (RSE.Latent.chance A) w k -
        RSE.Predictive.publicAccuracy draws expose w k p ≤
      min 1 ((4 * ∑ i, B i) / (1 - RSE.Latent.chance A))
~~~

~~~lean
RSE.Representation.finite_class_uniform_bound.{u_1, u_2} {Ω : Type u_1} [Fintype Ω] {H : Type u_2} [Fintype H]
  (p : RSE.Advanced.Law Ω) (loss : H → Ω → ℝ) {n : ℕ} (hn : 0 < n) (B ε : ℝ) (hB : 0 < B) (hε : 0 < ε)
  (bounded : ∀ (h : H) (x : Ω), 0 ≤ loss h x ∧ loss h x ≤ B) :
  (finiteEventMass (RSE.Predictive.iidExposure p n) fun s =>
      ∃ h, ε < |iidSampleMean (loss h) s - RSE.Advanced.expect p (loss h)|) ≤
    min 1 (2 * ↑(Fintype.card H) * Real.exp (-2 * ↑n * ε ^ 2 / B ^ 2))
~~~

~~~lean
RSE.Representation.masked_finite_class_iid_winner.{u_1, u_2, u_3} {I : Type u_1} {S : Type u_2} {A : Type u_3}
  [Fintype I] [Nonempty I] [Fintype S] [AddCommGroup A] [Fintype A] [DecidableEq A] {d n m : ℕ} {r : Fin d → ℕ}
  (draw₁ draw₂ : RSE.Advanced.Law (Fin n → S))
  (expose₁ expose₂ : S → (i : Fin d) → Finset (RSE.Predictive.ShareIndex (r i))) (w : Fin d → ℝ)
  (hw : ∀ (i : Fin d), 0 ≤ w i) (ht : ∑ i, w i = 1) (first : I → MaskedObs (Fin n → S) n r A → Fin d → A → ℝ)
  (second : MaskedObs (Fin n → S) n r A → Fin d → A → ℝ)
  (nonneg : ∀ (h : I) (t : MaskedObs (Fin n → S) n r A) (i : Fin d) (a : A), 0 ≤ first h t i a)
  (total : ∀ (h : I) (t : MaskedObs (Fin n → S) n r A) (i : Fin d), ∑ a, first h t i a = 1) (hm : 0 < m) (ε ξ : ℝ)
  (hε : 0 < ε) (choose : (Fin m → RSE.Latent.Library d A × MaskedObs (Fin n → S) n r A) → I)
  (fit :
    ∀ (sample : Fin m → RSE.Latent.Library d A × MaskedObs (Fin n → S) n r A),
      let emp := fun h => iidSampleMean (maskedExampleLoss w (first h)) sample;
      emp (choose sample) ≤ emp (lossMinimizer emp) + ξ)
  (margin :
    let E := fun s j => expose₁ (s j);
    let L := fun h => maskedRisk draw₁ E w (first h);
    2 * (L (lossMinimizer L) - maskedFloor draw₁ E w + 2 * ε + ξ) <
      RSE.Predictive.publicCurve draw₁ expose₁ (RSE.Latent.chance A) w 0 -
        RSE.Predictive.publicCurve draw₂ expose₂ (RSE.Latent.chance A) w 0) :
  1 - min 1 (2 * ↑(Fintype.card I) * Real.exp (-2 * ↑m * ε ^ 2 / 2 ^ 2)) ≤
    finiteEventMass (RSE.Predictive.iidExposure (RSE.Predictive.hyperedgeJoint draw₁ fun s j => expose₁ (s j)) m)
      fun sample =>
      maskedAccuracy draw₂ (fun s j => expose₂ (s j)) w second <
        maskedAccuracy draw₁ (fun s j => expose₁ (s j)) w (first (choose sample))
~~~

## Theorem dependency map

An arrow records a mathematical dependency or a reuse of a verified construction. Each box names the corresponding part of the Lean project. The Lake entry point imports the four audited proof orders and the Order IV fixtures.

```mermaid
flowchart TD
  I1["I · Selection and Serialization<br/>budget, unique IDs, decoding"]
  I2["I · LatentWorld and AccessSeparation<br/>tagged windows and mask reindexing"]
  I3["I · DelayedTransfer<br/>adaptive trace fibers"]
  I4["I · SampleComplexity<br/>latent label separation"]
  I5["I · CausalComposition<br/>local transitions and joint-intervention counterexample"]
  II1["II · TraversalBridge and TraversalObservations<br/>literal RSE blocks and window equivalence"]
  II2["II · AdaptiveLabels and CoverageScaling<br/>weighted optimum and recovered sets"]
  II3["II · ResourceLimits<br/>Walsh orthogonality and one-way bound"]
  II4["II · GroupedStreaming<br/>physical full-stream memory gap"]
  II5["II · WindowGeometry<br/>exact boundary-clipped hit count"]
  II6["II · RecursiveSelection<br/>same-cap acquisition separation"]
  II7["II · SharedAcquisition<br/>timing of task revelation"]
  II8["II · AbstractionComposition<br/>topological causal agreement"]
  II9["II · ChannelOrder and Pinsker<br/>finite reward and information bounds"]
  III1["III · LayoutSpec and Accessibility<br/>legal layouts and hyperedge visibility"]
  III2["III · HyperedgePosterior<br/>proper shares and uniform fibers"]
  III3["III · PublicExposure<br/>optimal accuracy and exact winner"]
  III4["III · LocalOptimizer and ExactOracle<br/>legal score improvement and exact gap"]
  IV1["IV · ApproximateDecision and ConditionalInformation<br/>adaptive TV and mutual information lost"]
  IV2["IV · PredictiveRisk<br/>Brier excess and decoding error"]
  IV3["IV · MaskedPredictiveBridge and SummaryDecoder<br/>zero-label certificates and decoded top-k"]
  IV4["IV · IIDHoeffding and RestrictedPredictiveLearning<br/>bounded concentration and masked winner"]
  IV5["IV · PrimitiveComposition and RobustAbstraction<br/>first error, intervention cuts and weighted paths"]

  I2 --> I3
  I2 --> I4
  I3 --> I4
  I1 --> II1
  I2 --> II1
  I3 --> II2
  II5 --> II1
  II1 --> II4
  II3 --> II4
  II1 --> II6
  I3 --> II7
  I5 --> II8
  I1 --> III1
  II5 --> III1
  I2 --> III2
  II2 --> III3
  III2 --> III3
  III1 --> III3
  III1 --> III4
  II2 --> IV3
  III2 --> IV3
  III3 --> IV3
  I3 --> IV1
  II9 --> IV1
  IV1 --> IV3
  IV2 --> IV3
  IV3 --> IV4
  II8 --> IV5
```

The paired-record forest supports both the physical streaming result and the comparison of root-only selection with depth-two recursion. The adaptive label argument carries from independent pairs to weighted tasks and multi-share mechanisms. It also bounds the shared policy in the two-bit timing example. The causal branch carries the single-site counterexample into the analysis of topological composition. The geometry branch connects public window laws to computable exposure probabilities. Order IV calibrates Order III’s exact exposure curve with a predictive error budget and reuses Order II’s concrete query plan after decoding. Its IID theorem supplies a probabilistic bound on the estimation term. [Traversal bridge](lean/RSE/Advanced/TraversalBridge.lean#L143) · [Weighted posterior optimum](lean/RSE/Advanced/AdaptiveLabels.lean#L274) · [Mask-shift likelihood](lean/RSE/Predictive/HyperedgePosterior.lean#L183) · [Lean entry point](lean/RSE.lean)

## Formal verification ledger

Each **Proved** row identifies kernel-checked declarations and the hypotheses that delimit the result. The linked indexes give the complete branch-level record and the audits name the individual declarations checked.

| Order | Declaration or theorem family | Status | Assumptions and scope |
| --- | --- | --- | --- |
| I | `select_budget_safe`, `select_nodup`, `serialize_decode_records`, `rse_context_safe` | Proved | The FIFO-by-layer selector charges complete blocks. The tagged grammar decodes accepted records and successful output includes EOS within the cap. [Selector](lean/RSE/Selection.lean) · [Serializer](lean/RSE/Serialization.lean) |
| I | `information_equivalence`, `terminated_suffix_bayes` | Proved | Finite law and lossless encodings conditional on public information. The suffix law includes termination. Entropies and mutual information are in nats. [Information](lean/RSE/Information.lean) |
| I | `bounded_history_independent_leaves`, `bounded_history_random_offsets` | Proved | Two explicit finite worlds and a context of the last two values. The remaining losses are $(3\log q,4\log q)$ and $(\log q,0)$ for subtree and level, respectively. [Loss examples](lean/RSE/BoundedHistory.lean) |
| I | `information_equivalent_latent_label_separation`, `dispersed_adaptive_upper` | Proved | $q\ge2$, $d\ge1$, width $w\ge2$, one public window per independently masked document, exact labels, and a uniform fresh query. Deterministic attainment and a bound for independent finite random seeds. [Sample complexity](lean/RSE/SampleComplexity.lean) |
| I | `exact_interchange`, `approximate_interchange` | Proved | Bijective base responses and exact donor agreement for identification on observed activations. The approximate statement uses finite independent base and donor laws. [Causal interchange](lean/RSE/Interchange.lean) |
| II | `garbling_accuracy_dominance`, `weighted_topk_optimal`, `reference_token_label_gap` | Proved | World-independent garbling. For the label law, a uniform product posterior on the unrecovered coordinates, exact labels, and nonnegative query weights. The literal traversal theorem uses the explicit seven-token forest and $14\le W\le7d$. [Decision channels](lean/RSE/Advanced/ChannelOrder.lean) · [Weighted labels](lean/RSE/Advanced/AdaptiveLabels.lean) · [Token observations](lean/RSE/Advanced/TraversalObservations.lean) |
| II | `difference_information_exact`, `adaptive_merge_optimality`, `uniform_merge_largest_optimal` | Proved | Uniform vertex values and public secret-independent exposure. Fresh masks yield a posterior with one common shift per component. The largest-component policy uses the complete pair oracle and uniform distinct ordered test vertices. [Graph information](lean/RSE/Advanced/GraphInformation.lean) · [Adaptive graph policies](lean/RSE/Advanced/AdaptiveGraph.lean) · [Uniform merge](lean/RSE/Advanced/UniformGraphMerge.lean) |
| II | `linear_information_rank_law`, `graph_incidence_rank`, `rank_target_adaptive_label_complexity` | Proved | Finite-field adaptive measurements with fresh independent masks. Information counts the rank of the effective quotient maps along the realized transcript. The closed rank-to-label threshold uses a uniform nonzero test functional and a complete exact linear oracle. [Linear information](lean/RSE/Advanced/LinearInformation.lean) · [Incidence specialization](lean/RSE/Advanced/LinearSpecializations.lean) · [Optimal labels](lean/RSE/Advanced/LinearRankOptimality.lean) |
| II | `finite_pinsker`, `mutual_information_leakage_corollary` | Proved | Finite laws with the domination hypothesis for finite KL. Taking the independent product of the full transcript and library marginals gives the $\sqrt{I/2}$ accuracy perturbation. [Pinsker and leakage](lean/RSE/Advanced/Pinsker.lean) |
| II | `rse_full_stream_memory_separation`, `grouped_level_physical_memory` | Proved | One pass over the physical RSE stream, public token position, finite independent seed, no labels, independent uniform input bits, and a group supplied after the scan. The second declaration allows any independent distribution on the group. [Grouped streaming proof](lean/RSE/Advanced/GroupedStreaming.lean) |
| II | `recursive_vs_local_retrieval_coverage_gap`, `recursive_selection_latent_transfer_gap` | Proved | Depth one and depth two use the same auxiliary cap and level order in the explicit forest. Uniform independent child values give direct accuracy $1/q$ and recursive accuracy one at zero labels. The supervision thresholds in Section 4 follow by applying (1). [Coverage](lean/RSE/Advanced/RecursiveSelection.lean#L19) · [Zero-label separation](lean/RSE/Advanced/RecursiveSelection.lean#L53) |
| II | `shared_and_task_specific_optima`, `shared_acquisition_strict_example` | Proved | Finite bounded strategies and oracle-compatible common actions. Shared readout sees the task, which is independent of pretraining. The identical-oracle two-bit example has one-label accuracies $3/4$ and one, respectively. The equality criterion follows from attainment and specialization. [Attainment](lean/RSE/Advanced/SharedAcquisition.lean#L63) · [Strict example](lean/RSE/Advanced/SharedAcquisition.lean#L144) |
| II | `dag_local_commutation_implies_global`, `single_site_not_multi_site_counterexample` | Proved | Topological equations and matching surgical assignments on the realized traces imply nodewise agreement. Boolean conjunction exhibits a joint parent configuration that single-site tests at the baseline miss. [Compositional abstraction](lean/RSE/Advanced/AbstractionComposition.lean#L12) · [Joint-intervention counterexample](lean/RSE/Advanced/AbstractionComposition.lean#L87) |
| III | `proper_share_subset_uniform`, `fresh_hyperedge_transcript_posterior` | Proved | Uniform finite additive-group secrets, fresh independent masks across observations and mechanisms, and a public exposure law independent of secrets. Posterior equality applies at supported transcripts. [Share posterior](lean/RSE/Predictive/HyperedgePosterior.lean) |
| III | `public_exposure_adaptive_topk_optimal`, `iid_public_predictive_order_sign_exact`, `hyperedge_finite_label_requirement` | Proved | The exact label optimum averages over the joint recovered set. IID draws give the saturated comparison. The executable threshold uses an exact rational curve with an explicit unreachable result. [Public exposure](lean/RSE/Predictive/PublicExposure.lean) · [Executable threshold](lean/RSE/Predictive/FiniteLabelSearch.lean) |
| III | `hyperedge_hit_probability_exact`, `bounded_loss_excess_sum`, `xor_information_synergy` | Proved | Uniform windows count eligible starts. Directed loss conditions on actually reached positions and retained predecessors. The XOR example gives $\log 2$ joint information and zero individual information. [Geometry](lean/RSE/Predictive/Accessibility.lean) · [Directed loss](lean/RSE/Predictive/AutoregressiveAccess.lean) · [Counterexamples](lean/RSE/Predictive/NonIdentifiability.lean) |
| III | `certified_slot_layout_at_least_random` | Proved | Equal record slots, an exact combinatorial conditional expectation, and rational weights. The result guarantees the random-permutation mean for that objective. [Derandomized layout](lean/RSE/Predictive/Derandomize.lean) |
| III | `reference_organizer_preserves_document`, `optimizer_score_ge_each_seed`, `uncapped_optimizer_adjacent_local_optimum`, `optimizer_certified_surrogate_gap` | Proved | Optimize legal whole-block permutations after selection. The capped optimizer dominates its seeds in the declared score. The uncapped guarantee concerns adjacent swaps. Enumeration certifies the exact small-instance surrogate gap. [Lean organizer](lean/RSE/Predictive/LocalOptimizer.lean) · [Exact oracle](lean/RSE/Predictive/ExactOracle.lean) |
| III | `surrogate_regret_bound`, `compatible_mixture_stability`, `amortized_weak_break_even`, `restricted_resource_optimum` | Proved | Regret assumes a uniform affine calibration error. Mixture stability compares compatible feature spaces. Break-even uses declared cost and saving inputs. The resource optimum is over the explicit finite access grid. [Robust prediction](lean/RSE/Predictive/RobustPrediction.lean) · [Mixture stability](lean/RSE/Predictive/CrossCorpus.lean) · [Resource economics](lean/RSE/Predictive/ResourceEconomics.lean) |
| IV | `adaptive_value_gap_le_posterior_tv`, `conditional_information_eq_mutual_information_difference` | Proved | Finite common experiment, bounded rewards, legal adaptive strategy trees, and a Markov representation channel for the equality and the two-sided value comparison. The conditional-KL formula handles null events. [TV](lean/RSE/Representation/ApproximateDecision.lean) · [Information difference](lean/RSE/Representation/ConditionalInformation.lean) |
| IV | `brier_excess_risk_identity`, `brier_representation_loss_identity`, `argmax_accuracy_regret_le_sqrt_excess`, `nearest_code_decoder_error_bound` | Proved | Finite categorical outcomes and real score vectors. Projection uses a world-independent channel. Nearest-code calibration uses positive minimum squared separation. [Predictive risk](lean/RSE/Representation/PredictiveRisk.lean) |
| IV | `masked_brier_bayes_risk_exact`, `masked_order_predictive_loss_certificate`, `masked_decoded_topk_transfer_bound` | Proved | Uniform additive library, fresh independent masks, public exposure independent of the library, normalized nonnegative task weights, and exact queried labels. The positive-label bound assumes a legal fallback index and an alphabet of size greater than one. [Masked bridge](lean/RSE/Representation/MaskedPredictiveBridge.lean) · [Decoder](lean/RSE/Representation/SummaryDecoder.lean) |
| IV | `full_rank_nuisance_zero_loss_no_transfer`, `teacher_summary_error_composition_bound` | Proved | An independent binary target remains at chance despite an identity-covariance nuisance embedding and zero prediction loss. The teacher bound adds semantic interpretation error and prediction-induced code mismatch. [Nuisance](lean/RSE/Representation/CollapseAndIdentifiability.lean) · [Teacher recovery](lean/RSE/Representation/TeacherRecovery.lean) |
| IV | `composition_error_union_bound`, `conditional_step_success_product_bound`, `approximate_dag_abstraction_recursive_bound`, `causal_error_weighted_path_expansion` | Proved | First-error analysis requires a predecessor-closed region and a common routing graph. The sequential bound requires conditional success along correct prefixes. The DAG bound uses local residuals, nonnegative Lipschitz coefficients and surgical targets. [Composition](lean/RSE/Representation/PrimitiveComposition.lean) · [Abstraction](lean/RSE/Representation/RobustAbstraction.lean) |
| IV | `iid_hoeffding_two_sided`, `finite_class_uniform_bound`, `fixed_decoder_error_upper_confidence`, `masked_finite_class_iid_winner` | Proved | IID draws and uniformly bounded losses. The masked winner uses independent full library-and-transcript draws, a fixed finite nonempty class, simplex-valued predictions, a fit tolerance and a strict population margin. [Concentration](lean/RSE/Representation/IIDHoeffding.lean) · [Masked winner](lean/RSE/Representation/RestrictedPredictiveLearning.lean) |
| IV | `one_sided_pairwise_margin_certificate`, `certified_practical_equivalence_sound`, `finite_candidate_actual_regret_bound` | Proved | A common performance target, feasible policies and valid deficit bounds. The certificate can abstain, and practical equivalence requires the full interval to meet the margin. [Winner certificates](lean/RSE/Representation/WinnerCertificates.lean) |
| I–IV | Benefits in neural-network training, held-out transfer, and deployment | Empirical | Measure performance, error budgets, sampling assumptions and resource use on actual experiments. The Order IV masked experiment and the empirical Stage II protocol have separate evidence requirements. [Empirical audit specification](lean/docs/ORDER_IV_EMPIRICAL_AUDIT.md) |
| I–IV | External Python conformance, arbitrary learned abstraction maps, numerical runtime equivalence and optimizer dynamics | Outside the pinned Lean verification | The project supplies Lean reference algorithms and its own exact fixtures. [Verification scope](lean/docs/ORDER_IV_RESULTS.md) |

[Order I theorem index](lean/docs/THEOREMS.md) · [Order II ledger](lean/docs/ORDER_II_RESULTS.md) · [Order III ledger](lean/docs/ORDER_III_RESULTS.md) · [Order IV ledger](lean/docs/ORDER_IV_RESULTS.md) · [Fixture report](lean/docs/FIXTURES.md)

## Reproduce the verified project

Build the source snapshot at [GitHub commit e6db4a283a0bbed4878de72ffdf53f1771d83d4c](https://github.com/oramada/rse-lean/tree/e6db4a283a0bbed4878de72ffdf53f1771d83d4c). It contains all four proof orders, the Order IV signatures and axiom audit, and the pinned build configuration.

~~~sh
git clone https://github.com/oramada/rse-lean.git rse-lean-checkout
git -C rse-lean-checkout checkout --detach e6db4a283a0bbed4878de72ffdf53f1771d83d4c
cd rse-lean-checkout/lean
lake clean rse
lake build
lake env lean RSE/Fixtures.lean
lake env lean RSE/Representation/AxiomAudit.lean
lake env lean RSE/Representation/Signatures.lean
~~~

The toolchain is Lean v4.19.0 and mathlib is pinned at c44e0c8ee63ca166450922a373c7409c5d26b00b. The clean source-snapshot build and all 10 legacy fixture checks passed. The audits cover 23 Order I, 97 Order II, 72 Order III, and 76 Order IV declarations. Their union of reported axioms is propext, Classical.choice, and Quot.sound. [Build instructions](lean/README.md) · [Toolchain](lean/lean-toolchain) · [Lake manifest](lean/lake-manifest.json) · [Order I audit](lean/RSE/Results.lean) · [Order II audit](lean/docs/ORDER_II_AXIOMS.txt) · [Order III audit](lean/docs/ORDER_III_AXIOMS.txt) · [Order IV audit](lean/docs/ORDER_IV_AXIOMS.txt)

The historical Orders I–III [portable Git bundle](lean/reproducibility/rse-lean.bundle) pins [commit 7b453888484b6e0803fcdcf253055a472b3daadf](https://github.com/oramada/rse-lean/tree/7b453888484b6e0803fcdcf253055a472b3daadf), with bundle SHA-256 a3657d9ea4543311d03eb9ce16fb01fbb874087f0f2a72a9e83fa9e908b37112.

[Manuscript](main.tex) · [Order I specification](RSE_Lean_Proof_Order.md) · [Order II specification](RSE_Lean_Proof_Order_II_General_Theory.md) · [Order III specification](RSE_Lean_Proof_Order_III_Predictive_Organization.md) · [Order IV full proof notes](lean/docs/ORDER_IV_PROOFS.md)
