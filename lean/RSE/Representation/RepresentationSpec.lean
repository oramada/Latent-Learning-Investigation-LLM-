import RSE.Advanced.ObservationInformation
import RSE.Advanced.RobustLeakage
import RSE.Advanced.Pinsker

open scoped BigOperators

namespace RSE.Representation
open Advanced
noncomputable section
attribute [local instance] Classical.propDecidable

variable {X Y T Z D : Type*} [Fintype X] [Fintype Y]

def mapLaw (p : Law X) (f : X → Y) : Law Y := bind p (fun x => point (f x))

@[simp] theorem expect_mapLaw (p : Law X) (f : X → Y) (g : Y → ℝ) :
    expect (mapLaw p f) g = expect p (g ∘ f) := by simp [mapLaw, Function.comp_def]

@[simp] theorem mapLaw_weight (p : Law X) (f : X → Y) (y : Y) :
    (mapLaw p f).weight y = ∑ x, if f x = y then p.weight x else 0 := by
  classical
  simp only [mapLaw, Advanced.bind, point, expect, bit, mul_ite, mul_one, mul_zero, eq_comm]

theorem expect_scale (p : Law X) (a : ℝ) (f : X → ℝ) :
    expect p (fun x => a * f x) = a * expect p f := by
  rw [expect, expect, Finset.mul_sum]; congr 1; funext x; ring

theorem expect_sub (p : Law X) (f g : X → ℝ) :
    expect p (fun x => f x - g x) = expect p f - expect p g := by
  simp only [expect, mul_sub, Finset.sum_sub_distrib]

theorem expect_sum [Fintype T] (p : Law X) (f : X → T → ℝ) :
    expect p (fun x => ∑ i, f x i) = ∑ i, expect p (fun x => f x i) := by
  simp only [expect, Finset.mul_sum]; exact Finset.sum_comm

theorem expect_ext (p : Law X) (f g : X → ℝ)
    (h : ∀ x, 0 < p.weight x → f x = g x) : expect p f = expect p g := by
  apply Finset.sum_congr rfl
  intro x _
  rcases (p.nonnegative x).eq_or_lt with h0 | hp
  · rw [← h0, zero_mul, zero_mul]
  · rw [h x hp]

/-- A joint experiment, written as observation marginal times conditional world law. -/
def jointOf [Fintype T] (obs : Law T) (post : T → Law X) : Law (X × T) :=
  bind obs (fun t => mapLaw (post t) (fun x => (x,t)))

@[simp] theorem expect_jointOf [Fintype T] (obs : Law T) (post : T → Law X) (f : X × T → ℝ) :
    expect (jointOf obs post) f = expect obs (fun t => expect (post t) (fun x => f (x,t))) := by
  simp [jointOf, Function.comp_def]

@[simp] theorem jointOf_weight [Fintype T] (obs : Law T) (post : T → Law X) (x : X) (t : T) :
    (jointOf obs post).weight (x,t) = obs.weight t * (post t).weight x := by
  classical
  simp [jointOf, Advanced.bind, expect, mapLaw_weight, Prod.mk.injEq, ite_and, Finset.sum_ite_irrel, mul_ite]

/-- The posterior at an observation of zero mass is arbitrary and never affects a score. -/
def posterior [Fintype T] [Nonempty X] (p : Law (X × T)) (t : T) : Law X :=
  if h : 0 < (rightMarginal p).weight t then
    ⟨fun x => p.weight (x,t) / (rightMarginal p).weight t,
      fun x => div_nonneg (p.nonnegative _) h.le,
      by
        simp only [div_eq_mul_inv, ← Finset.sum_mul]
        exact mul_inv_cancel₀ h.ne'⟩
  else point Classical.ofNonempty

theorem posterior_factor [Fintype T] [Nonempty X] (p : Law (X × T)) (x : X) (t : T) :
    (rightMarginal p).weight t * (posterior p t).weight x = p.weight (x,t) := by
  unfold posterior
  split
  · rename_i ht
    field_simp [ht.ne']
  · rename_i ht
    have hz := le_antisymm (le_of_not_gt ht) ((rightMarginal p).nonnegative t)
    have hx : p.weight (x,t) ≤ (rightMarginal p).weight t :=
      Finset.single_le_sum (fun y _ => p.nonnegative (y,t)) (Finset.mem_univ x)
    rw [hz, zero_mul, le_antisymm (hx.trans_eq hz) (p.nonnegative _)]

theorem law_ext {p q : Law X} (h : ∀ x, p.weight x = q.weight x) : p = q := by
  cases p; cases q; congr; exact funext h

theorem jointOf_posterior [Fintype T] [Nonempty X] (p : Law (X × T)) :
    jointOf (rightMarginal p) (posterior p) = p :=
  law_ext fun ⟨x,t⟩ => (jointOf_weight _ _ x t).trans (posterior_factor p x t)

@[simp] theorem rightMarginal_jointOf [Fintype T] (p : Law T) (K : T → Law X) :
    rightMarginal (jointOf p K) = p := by
  apply law_ext; intro t
  change ∑ x, (jointOf p K).weight (x,t) = _
  simp_rw [jointOf_weight, ← Finset.mul_sum, (K t).total, mul_one]

@[simp] theorem posterior_jointOf [Fintype T] [Nonempty X] (p : Law T) (K : T → Law X)
    (t : T) (h : 0 < p.weight t) : posterior (jointOf p K) t = K t := by
  apply law_ext; intro x
  have hf := posterior_factor (jointOf p K) x t
  rw [rightMarginal_jointOf, jointOf_weight] at hf
  exact mul_left_cancel₀ h.ne' hf

variable [Fintype T] [Fintype Z]

/-- Each reward action can be a whole Order II adaptive strategy, with the
task and future query averaged into its reward. -/
def decisionScore (p : Law (X × T)) (reward : X → D → ℝ) (s : T → D) : ℝ :=
  expect p (fun xt => reward xt.1 (s xt.2))

variable [Fintype D] [Nonempty D]

def bestDecision (p : Law (X × T)) (reward : X → D → ℝ) : T → D := by
  classical
  exact best (decisionScore p reward)

def value (p : Law (X × T)) (reward : X → D → ℝ) : ℝ :=
  decisionScore p reward (bestDecision p reward)

theorem finite_decision_value_attained (p : Law (X × T)) (r : X → D → ℝ) :
    (∃ s, decisionScore p r s = value p r) ∧ ∀ s, decisionScore p r s ≤ value p r :=
  by
    classical
    exact ⟨⟨_,rfl⟩, best_ge (decisionScore p r)⟩

theorem readout_deficit_nonnegative (p : Law (X × T)) (r : X → D → ℝ) (s : T → D) :
    0 ≤ value p r - decisionScore p r s := sub_nonneg.mpr ((finite_decision_value_attained p r).2 s)

theorem random_seed_no_improvement_over_optimum (p : Law (X × T)) (r : X → D → ℝ)
    (seed : Law Y) (s : Y → T → D) : expect seed (fun sel => decisionScore p r (s sel)) ≤ value p r :=
  (expect_mono _ fun _ => (finite_decision_value_attained p r).2 (s _)).trans_eq (expect_const _ _)

/-- World-independent representation kernel, retaining the original transcript. -/
def represent (p : Law (X × T)) (E : T → Law Z) : Law ((X × T) × Z) :=
  bind p fun xt => mapLaw (E xt.2) (fun z => (xt,z))

@[simp] theorem representation_channel_markov (p : Law (X × T)) (E : T → Law Z)
    (x : X) (t : T) (z : Z) : (represent p E).weight ((x,t),z) = p.weight (x,t) * (E t).weight z := by
  classical
  simp [represent, Advanced.bind, expect, mapLaw_weight, Prod.mk.injEq, Fintype.sum_prod_type,
    Finset.sum_ite_irrel, mul_ite, ite_and, and_assoc]

def representationMarginal (p : Law ((X × T) × Z)) : Law (X × Z) :=
  mapLaw p fun xtz => (xtz.1.1,xtz.2)

theorem simulate_policy_le [Nonempty X] (p : Law (X × T)) (E : T → Law Z)
    (r : X → D → ℝ) (s : Z → D) :
    decisionScore (representationMarginal (represent p E)) r s ≤ value p r := by
  let f (t : T) (d : D) := expect (posterior p t) (fun x => r x d)
  let opt : T → D := fun t => best (f t)
  apply le_trans _ ((finite_decision_value_attained p r).2 opt)
  unfold decisionScore representationMarginal represent
  rw [expect_mapLaw, expect_bind]
  simp only [expect_mapLaw, Function.comp_apply]
  conv_lhs => rw [← jointOf_posterior p]
  conv_rhs => rw [← jointOf_posterior p]
  rw [expect_jointOf, expect_jointOf]
  apply expect_mono
  intro t
  change expect (posterior p t) (fun x => expect (E t) (fun z => r x (s z))) ≤ f t (opt t)
  rw [expect_comm, ← expect_const (E t) (f t (opt t))]
  exact expect_mono _ fun z => best_ge (f t) (s z)

theorem representation_value_le_transcript_value [Nonempty X]
    (p : Law (X × T)) (E : T → Law Z) (r : X → D → ℝ) :
    value (representationMarginal (represent p E)) r ≤ value p r :=
  simulate_policy_le p E r _

end
end RSE.Representation
