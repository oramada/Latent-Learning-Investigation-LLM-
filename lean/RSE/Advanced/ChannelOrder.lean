import RSE.Advanced.DecisionProblem

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

def Garbles [Fintype T] [Fintype V] (C : Θ → Law T) (D : Θ → Law V) : Prop :=
  ∃ K : T → Law V, ∀ θ, D θ = bind (C θ) K

-- On a normalized finite law this is the mass of the positive part of p-q.
def tv [Fintype A] (p q : Law A) : ℝ :=
  ∑ a, max (p.weight a - q.weight a) 0

theorem tv_variational [Fintype A] (p q : Law A) (f : A → ℝ)
    (hf : ∀ a, 0 ≤ f a ∧ f a ≤ 1) :
    expect p f ≤ expect q f + tv p q := by
  have h (a : A) : (p.weight a - q.weight a) * f a ≤ max (p.weight a - q.weight a) 0 := by
    by_cases h : 0 ≤ p.weight a - q.weight a
    · rw [max_eq_left h]
      simpa using mul_le_mul_of_nonneg_left (hf a).2 h
    · rw [max_eq_right (le_of_not_ge h)]
      exact mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge h) (hf a).1
  have hs := Finset.sum_le_sum (fun a _ => h a) (s := Finset.univ)
  simp only [sub_mul, Finset.sum_sub_distrib] at hs
  exact sub_le_iff_le_add'.mp hs

theorem tv_symmetric [Fintype A] (p q : Law A) : tv p q = tv q p := by
  have h (a : A) : max (p.weight a - q.weight a) 0 =
      max (q.weight a - p.weight a) 0 + (p.weight a - q.weight a) := by
    by_cases h : p.weight a ≤ q.weight a
    · rw [max_eq_right (sub_nonpos.mpr h), max_eq_left (sub_nonneg.mpr h)]
      ring
    · rw [max_eq_left (sub_nonneg.mpr (le_of_not_ge h)), max_eq_right (sub_nonpos.mpr (le_of_not_ge h))]
      ring
  simp only [tv, h, Finset.sum_add_distrib, Finset.sum_sub_distrib, p.total, q.total, sub_self, add_zero]

theorem tv_variational_attained [Fintype A] (p q : Law A) :
    ∃ f : A → ℝ, (∀ a, 0 ≤ f a ∧ f a ≤ 1) ∧ expect p f - expect q f = tv p q := by
  classical
  refine ⟨fun a => bit (q.weight a ≤ p.weight a), fun a => ⟨bit_nonneg _, bit_le_one _⟩, ?_⟩
  unfold expect tv
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro a _
  by_cases h : q.weight a ≤ p.weight a
  · simp [bit, h, max_eq_left (sub_nonneg.mpr h)]
  · simp [bit, h, max_eq_right (sub_nonpos.mpr (le_of_not_ge h))]

theorem tv_kernel_contraction [Fintype A] [Fintype B] (p q : Law A) (K : A → Law B) :
    tv (bind p K) (bind q K) ≤ tv p q := by
  obtain ⟨f, hf, hs⟩ := tv_variational_attained (bind p K) (bind q K)
  rw [← hs, expect_bind, expect_bind]
  apply sub_le_iff_le_add'.mpr
  apply tv_variational
  intro a
  exact ⟨(expect_const (K a) 0).symm.le.trans (expect_mono _ fun b => (hf b).1),
    (expect_mono _ fun b => (hf b).2).trans_eq (expect_const _ _)⟩

section Decisions
variable [Fintype Θ] [Fintype T] [Fintype V] [Fintype Q] [Fintype A] [Fintype O] [Nonempty A]

theorem simulated_policy_le (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T)
    (K : T → Law V) (u : U) {k : Nat} (s : V → Strategy Q A O k) :
    score p prior (fun θ => bind (C θ) K) u s ≤ bayes p prior C u k := by
  classical
  unfold bayes
  rw [score_by_transcript p prior C u]
  have hleft : score p prior (fun θ => bind (C θ) K) u s =
      ∑ t, ∑ θ, prior.weight θ * (C θ).weight t *
        expect (K t) (fun v => reward p θ u (s v)) := by
    unfold score
    simp only [expect_bind]
    simp only [expect, Finset.mul_sum, mul_assoc]
    exact Finset.sum_comm
  rw [hleft]
  apply Finset.sum_le_sum
  intro t _
  let f : Strategy Q A O k → ℝ := fun policy =>
    ∑ θ, prior.weight θ * (C θ).weight t * reward p θ u policy
  letI : Nonempty (Strategy Q A O k) := ⟨stop Q O k⟩
  have he : (∑ θ, prior.weight θ * (C θ).weight t *
        expect (K t) (fun v => reward p θ u (s v))) = expect (K t) (fun v => f (s v)) := by
    unfold expect f
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro v _
    apply Finset.sum_congr rfl
    intro θ _
    ring
  rw [he]
  change expect (K t) (fun v => f (s v)) ≤ f (best f)
  rw [← expect_const (K t) (f (best f))]
  exact expect_mono _ fun v => best_ge f (s v)

theorem garbling_accuracy_dominance (p : Problem Θ U Q A O) (prior : Law Θ)
    (C : Θ → Law T) (D : Θ → Law V) (h : Garbles C D) (u : U) (k : Nat) :
    bayes p prior D u k ≤ bayes p prior C u k := by
  obtain ⟨K, hK⟩ := h
  have he : D = fun θ => bind (C θ) K := funext hK
  change score p prior D u (bestPolicy p prior D u k) ≤ bayes p prior C u k
  rw [he]
  exact simulated_policy_le p prior C K u _

theorem garbling_label_dominance (p : Problem Θ U Q A O) (prior : Law Θ)
    (C : Θ → Law T) (D : Θ → Law V) (h : Garbles C D) (u : U) (a : ℝ) (k : Nat) :
    reaches (labelComplexity (bayes p prior D u) a) k →
      reaches (labelComplexity (bayes p prior C u) a) k := by
  rw [label_complexity_threshold_iff _ (accuracy_monotone_labels p prior D u),
    label_complexity_threshold_iff _ (accuracy_monotone_labels p prior C u)]
  exact fun hk => hk.trans (garbling_accuracy_dominance p prior C D h u k)

theorem mutual_simulation_decision_equivalence (p : Problem Θ U Q A O) (prior : Law Θ)
    (C : Θ → Law T) (D : Θ → Law V) (h₁ : Garbles C D) (h₂ : Garbles D C) (u : U) (k : Nat) :
    bayes p prior C u k = bayes p prior D u k :=
  le_antisymm (garbling_accuracy_dominance p prior D C h₂ u k)
    (garbling_accuracy_dominance p prior C D h₁ u k)

theorem accuracy_monotone_exposure_when_prefix_retained (p : Problem Θ U Q A O)
    (prior : Law Θ) (C : Θ → Law T) (more : Θ → T → Law V) (u : U) (k : Nat) :
    bayes p prior C u k ≤
      bayes p prior (fun θ => bind (C θ) (fun t => bind (more θ t) fun v => point (t,v))) u k := by
  apply garbling_accuracy_dominance
  refine ⟨fun v => point v.1, fun θ => ?_⟩
  classical
  have law_ext {p q : Law T} (h : p.weight = q.weight) : p = q := by
    cases p; cases q; cases h; rfl
  apply law_ext
  funext t
  change (C θ).weight t = expect
    (bind (C θ) (fun t => bind (more θ t) fun v => point (t,v)))
    (fun (v : T × V) => (point v.1).weight t)
  simp only [expect_bind, expect_point]
  simp_rw [expect_const]
  simp [expect, point, bit, mul_ite, eq_comm]

theorem approximate_simulation_risk_bound (p : Problem Θ U Q A O) (prior : Law Θ)
    (C : Θ → Law T) (D : Θ → Law V) (K : T → Law V) (δ : ℝ)
    (h : ∀ θ, tv (D θ) (bind (C θ) K) ≤ δ) (u : U) (k : Nat) :
    bayes p prior D u k ≤ bayes p prior C u k + δ := by
  let s := bestPolicy p prior D u k
  calc
    _ ≤ expect prior (fun θ => expect (bind (C θ) K) (fun v => reward p θ u (s v)) + δ) :=
      expect_mono _ fun θ => (tv_variational _ _ _ (fun v => reward_bounds p θ u (s v))).trans
        (add_le_add_left (h θ) _)
    _ = score p prior (fun θ => bind (C θ) K) u s + δ := by rw [expect_add, expect_const]; rfl
    _ ≤ _ := add_le_add_right (simulated_policy_le p prior C K u s) _

def maxSimulationError [Nonempty Θ] (C : Θ → Law T) (D : Θ → Law V)
    (K : T → Law V) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun θ => tv (D θ) (bind (C θ) K))

def directedSimulationError [Nonempty Θ] (C : Θ → Law T) (D : Θ → Law V) : ℝ :=
  sInf (Set.range (maxSimulationError C D))

theorem directed_simulation_accuracy_bound [Nonempty Θ] [Nonempty V]
    (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T) (D : Θ → Law V)
    (u : U) (k : Nat) :
    bayes p prior D u k ≤ bayes p prior C u k + directedSimulationError C D := by
  classical
  letI : Nonempty (T → Law V) := ⟨fun _ => point (Classical.choice ‹Nonempty V›)⟩
  apply sub_le_iff_le_add'.mp
  unfold directedSimulationError
  apply le_csInf (Set.range_nonempty _)
  rintro _ ⟨K,rfl⟩
  exact sub_le_iff_le_add'.mpr (approximate_simulation_risk_bound p prior C D K _
    (fun θ => Finset.le_sup' (fun θ => tv (D θ) (bind (C θ) K)) (Finset.mem_univ θ)) u k)

end Decisions
end
end RSE.Advanced
