# RSE mathematical appendix and verification ledger

The three flagship results follow a progression. **Order I** gives an exact separation in downstream supervision under bounded observation. **Order II** gives a working-memory separation when both learners read every token. **Order III** gives an exact, pretraining-free winner rule for a specified exposure and task law. The proofs below use finite probability spaces and state the observation, oracle, or memory assumptions at the point where they are used.

The Lean blocks give source signatures for the corresponding declarations. The surrounding namespaces and implicit parameters are stated in prose. The [commit-pinned Lean snapshot](#reproduce-the-verified-project) contains the proof bodies, supporting lemmas, audits, and build configuration.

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

Lean witnesses include [adaptive trace invariance](lean/RSE/DelayedTransfer.lean#L31), [posterior completions](lean/RSE/DelayedTransfer.lean#L212), and [weighted top-k optimality](lean/RSE/Advanced/AdaptiveLabels.lean#L267).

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

## Theorem dependency map

An arrow records a mathematical dependency or a reuse of a verified construction. Each box names the corresponding part of the Lean project. The full Lake entry point imports the three audited result modules.

```mermaid
flowchart TD
  I1["I · Selection and Serialization<br/>budget, unique IDs, decoding"]
  I2["I · LatentWorld and AccessSeparation<br/>tagged windows and mask reindexing"]
  I3["I · DelayedTransfer<br/>adaptive trace fibers"]
  I4["I · SampleComplexity<br/>latent label separation"]
  II1["II · TraversalBridge and TraversalObservations<br/>literal RSE blocks and window equivalence"]
  II2["II · AdaptiveLabels and CoverageScaling<br/>weighted optimum and recovered sets"]
  II3["II · ResourceLimits<br/>Walsh orthogonality and one-way bound"]
  II4["II · GroupedStreaming<br/>physical full-stream memory gap"]
  II5["II · WindowGeometry<br/>exact boundary-clipped hit count"]
  III1["III · LayoutSpec and Accessibility<br/>legal layouts and hyperedge visibility"]
  III2["III · HyperedgePosterior<br/>proper shares and uniform fibers"]
  III3["III · PublicExposure<br/>optimal accuracy and exact winner"]
  III4["III · LocalOptimizer and ExactOracle<br/>legal score improvement and exact gap"]

  I2 --> I3
  I2 --> I4
  I3 --> I4
  I1 --> II1
  I2 --> II1
  I3 --> II2
  II5 --> II1
  II1 --> II4
  II3 --> II4
  I1 --> III1
  II5 --> III1
  I2 --> III2
  II2 --> III3
  III2 --> III3
  III1 --> III3
  III1 --> III4
```

The **physical traversal** arrows connect the Order I selector to the explicit Order II paired-record forest. The **posterior** arrows carry the adaptive label argument from independent pairs to weighted tasks and then to multi-share mechanisms. The **geometry** arrows connect a public window law to computable exposure probabilities. The full-stream separation also uses its own communication lower bound, and the exact optimizer certificates concern the declared score. [Traversal bridge](lean/RSE/Advanced/TraversalBridge.lean#L143) · [Weighted posterior optimum](lean/RSE/Advanced/AdaptiveLabels.lean#L267) · [Mask-shift likelihood](lean/RSE/Predictive/HyperedgePosterior.lean#L183) · [Lean entry point](lean/RSE.lean)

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
| II | `recursive_selection_latent_transfer_gap`, `shared_and_task_specific_optima`, `dag_local_commutation_implies_global` | Proved | Separate models for root-only versus recursive retrieval, shared versus task-specific acquisition, and topologically ordered compositional reuse under commuting updates. [Selection](lean/RSE/Advanced/RecursiveSelection.lean) · [Objective timing](lean/RSE/Advanced/SharedAcquisition.lean) · [Compositional abstraction](lean/RSE/Advanced/AbstractionComposition.lean) |
| III | `proper_share_subset_uniform`, `fresh_hyperedge_transcript_posterior` | Proved | Uniform finite additive-group secrets, fresh independent masks across observations and mechanisms, and a public exposure law independent of secrets. Posterior equality applies at supported transcripts. [Share posterior](lean/RSE/Predictive/HyperedgePosterior.lean) |
| III | `public_exposure_adaptive_topk_optimal`, `iid_public_predictive_order_sign_exact`, `hyperedge_finite_label_requirement` | Proved | The exact label optimum averages over the joint recovered set. IID draws give the saturated comparison. The executable threshold uses an exact rational curve with an explicit unreachable result. [Public exposure](lean/RSE/Predictive/PublicExposure.lean) · [Executable threshold](lean/RSE/Predictive/FiniteLabelSearch.lean) |
| III | `hyperedge_hit_probability_exact`, `bounded_loss_excess_sum`, `xor_information_synergy` | Proved | Uniform windows count eligible starts. Directed loss conditions on actually reached positions and retained predecessors. The XOR example gives $\log 2$ joint information and zero individual information. [Geometry](lean/RSE/Predictive/Accessibility.lean) · [Directed loss](lean/RSE/Predictive/AutoregressiveAccess.lean) · [Counterexamples](lean/RSE/Predictive/NonIdentifiability.lean) |
| III | `certified_slot_layout_at_least_random` | Proved | Equal record slots, an exact combinatorial conditional expectation, and rational weights. The result guarantees the random-permutation mean for that objective. [Derandomized layout](lean/RSE/Predictive/Derandomize.lean) |
| III | `reference_organizer_preserves_document`, `optimizer_score_ge_each_seed`, `uncapped_optimizer_adjacent_local_optimum`, `optimizer_certified_surrogate_gap` | Proved | Optimize legal whole-block permutations after selection. The capped optimizer dominates its seeds in the declared score. The uncapped guarantee concerns adjacent swaps. Enumeration certifies the exact small-instance surrogate gap. [Lean organizer](lean/RSE/Predictive/LocalOptimizer.lean) · [Exact oracle](lean/RSE/Predictive/ExactOracle.lean) |
| III | `surrogate_regret_bound`, `compatible_mixture_stability`, `amortized_weak_break_even`, `restricted_resource_optimum` | Proved | Regret assumes a uniform affine calibration error. Mixture stability compares compatible feature spaces. Break-even uses declared cost and saving inputs. The resource optimum is over the explicit finite access grid. [Robust prediction](lean/RSE/Predictive/RobustPrediction.lean) · [Mixture stability](lean/RSE/Predictive/CrossCorpus.lean) · [Resource economics](lean/RSE/Predictive/ResourceEconomics.lean) |
| I–III | Held-out Transformer transfer, calibration, and measured deployment savings | Empirical | These questions require data from actual training, evaluation, and resource measurements. The finite theorems supply precise hypotheses and evaluation targets. |
| I–III | Conformance against the original external Python fixture and optional stronger layout results | Outside the pinned Lean verification | The project supplies its own Lean fixtures and exact reference organizer. The independent Python fixture and the optional stronger claims are tracked separately in the source ledgers. |

Full indexes and audits. [Order I theorem index](lean/docs/THEOREMS.md) · [Order II ledger](lean/docs/ORDER_II_RESULTS.md) · [Order III ledger](lean/docs/ORDER_III_RESULTS.md) · [Fixture report](lean/docs/FIXTURES.md)

## Reproduce the verified project

The verified source is available at [GitHub commit `7b453888484b6e0803fcdcf253055a472b3daadf`](https://github.com/oramada/rse-lean/tree/7b453888484b6e0803fcdcf253055a472b3daadf). The repository is private. The [portable Git bundle](lean/reproducibility/rse-lean.bundle) contains the same pinned commit, including the full Lean project, audited declarations, documentation, manuscript, and three original proof-order specifications. This appendix is the companion narrative for that source snapshot.

**Bundle SHA-256** `a3657d9ea4543311d03eb9ce16fb01fbb874087f0f2a72a9e83fa9e908b37112`

Run the following with Git, Elan, and access to the GitHub repository.

```sh
git clone https://github.com/oramada/rse-lean.git rse-lean-checkout
git -C rse-lean-checkout checkout --detach 7b453888484b6e0803fcdcf253055a472b3daadf
cd rse-lean-checkout/lean
lake build
```

To clone the bundle locally, run `git clone lean/reproducibility/rse-lean.bundle rse-lean-checkout` from the directory containing this appendix and continue at the checkout command. A first build may fetch the dependencies pinned by the Lake manifest. The project uses Lean `v4.19.0` and mathlib commit `c44e0c8ee63ca166450922a373c7409c5d26b00b`. The [build instructions](lean/README.md) give the cache setup. To rebuild the project modules while retaining the installed dependencies, use `lake clean rse && lake build`. [Toolchain](lean/lean-toolchain) · [Lake manifest](lean/lake-manifest.json)

A clean build of the detached bundle commit passed with the pinned dependency cache. It rebuilt all project modules and ran 23 Order I, 97 Order II, and 72 Order III axiom checks. Across those 192 checks, the only reported axioms were `propext`, `Classical.choice`, and `Quot.sound`. [Order I audit](lean/RSE/Results.lean) · [Order II audit](lean/docs/ORDER_II_AXIOMS.txt) · [Order III audit](lean/docs/ORDER_III_AXIOMS.txt)

[Manuscript](main.tex) · [Order I specification](RSE_Lean_Proof_Order.md) · [Order II specification](RSE_Lean_Proof_Order_II_General_Theory.md) · [Order III specification](RSE_Lean_Proof_Order_III_Predictive_Organization.md)
