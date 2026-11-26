import RSE.Advanced.Pinsker
import RSE.Advanced.PlanOptimality

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

variable {P Θ X T : Type*}
variable [Fintype P] [Fintype Θ] [Nonempty Θ] [Fintype X] [Nonempty X] [Fintype T]

/-- Probability with a fixed classical decision procedure. -/
def eventProbability (Y : Type*) [Fintype Y] (predicate : Y → Prop) : ℝ :=
  @probability Y _ predicate (fun _ => Classical.propDecidable _)

theorem event_probability_eq [Fintype Y] (predicate : Y → Prop) [DecidablePred predicate] :
    eventProbability Y predicate = probability Y predicate :=
  mean_congr fun _ => @bit_congr _ _ (Classical.propDecidable _) _ Iff.rfl

theorem event_probability_congr [Fintype Y] {p q : Y → Prop} (h : ∀ y, p y ↔ q y) :
    eventProbability Y p = eventProbability Y q :=
  congrArg (eventProbability Y) (funext fun y => propext (h y))

/-- The joint law includes the public draw and the whole observed transcript.
The hidden world and private masks are drawn uniformly and independently. -/
def observationJoint (seed : Law P) (observe : P → Θ → X → T) : Law (Θ × (P × T)) :=
  bind seed fun p => bind (Information.uniform Θ) fun θ =>
    bind (Information.uniform X) fun x => point (θ,p,observe p θ x)

theorem observation_joint_expect (seed : Law P) (observe : P → Θ → X → T)
    (f : Θ × (P × T) → ℝ) :
    expect (observationJoint seed observe) f =
      expect seed (fun p => mean Θ (fun θ => mean X (fun x => f (θ,p,observe p θ x)))) := by
  simp only [observationJoint, expect_bind, expect_point, uniform_expect_mean]

theorem observation_joint_weight (seed : Law P) (observe : P → Θ → X → T)
    (p : P) (θ : Θ) (t : T) :
    (observationJoint seed observe).weight (θ,p,t) =
      seed.weight p * (1 / Fintype.card Θ) *
        eventProbability X (fun x => observe p θ x = t) := by
  classical
  have he (u : Θ × (P × T)) :
      (point u).weight (θ,p,t) = if u.1 = θ ∧ u.2.1 = p then bit (u.2.2 = t) else 0 := by
    rcases u with ⟨w,s,y⟩
    simp only [point, bit, Prod.mk.injEq]
    split_ifs <;> aesop
  unfold observationJoint bind
  simp_rw [he]
  simp only [expect, Information.uniform, eventProbability, probability, mean]
  have hs (r : P) (w : Θ) : (∑ x, (1 / (Fintype.card X : ℝ)) *
      (if w = θ ∧ r = p then bit (observe r w x = t) else 0)) =
        if r = p then if w = θ then mean X (fun x => bit (observe r w x = t)) else 0 else 0 := by
    by_cases h₁ : w = θ <;> by_cases h₂ : r = p <;>
      simp [h₁,h₂,mean,← Finset.mul_sum,div_eq_mul_inv,mul_comm]
  simp_rw [hs]
  simp [mul_ite,Finset.sum_ite_irrel,mean,mul_assoc]

theorem expect_left_marginal [Fintype Y] [Fintype Z] (law : Law (Y × Z)) (f : Y → ℝ) :
    expect (leftMarginal law) f = expect law (f ∘ Prod.fst) := by
  simp [expect,leftMarginal,Fintype.sum_prod_type,Finset.sum_mul]

theorem expect_right_marginal [Fintype Y] [Fintype Z] (law : Law (Y × Z)) (f : Z → ℝ) :
    expect (rightMarginal law) f = expect law (f ∘ Prod.snd) := by
  simp only [expect,rightMarginal,Finset.sum_mul,Fintype.sum_prod_type, Function.comp_apply]
  rw [Finset.sum_comm]

theorem observation_left_uniform (seed : Law P) (observe : P → Θ → X → T) :
    leftMarginal (observationJoint seed observe) = Information.uniform Θ := by
  classical
  have hext (a b : Law Θ) (h : a.weight = b.weight) : a = b := by
    cases a; cases b; cases h; rfl
  apply hext
  funext θ
  have only (l : Law Θ) : expect l (fun y => bit (y = θ)) = l.weight θ := by
    simp [expect,bit,mul_ite]
  rw [← only,expect_left_marginal,observation_joint_expect,← only]
  change (expect seed fun _ => mean Θ fun y => mean X fun _ => bit (y = θ)) =
    expect (Information.uniform Θ) (fun y => bit (y = θ))
  simp_rw [mean_const, uniform_expect_mean, expect_const]

/-- Conditional probabilities from the joint law, with the same zero-mass
convention as the project's finite conditional entropy. -/
def jointPosterior [Fintype Y] [Fintype Z] (p : Law (Y × Z)) (t : Z) (y : Y) : ℝ :=
  p.weight (y,t) / (rightMarginal p).weight t

theorem observation_joint_supported (seed : Law P) (observe : P → Θ → X → T)
    {p : P} {θ : Θ} {t : T} (h : 0 < (observationJoint seed observe).weight (θ,p,t)) :
    0 < seed.weight p ∧ ∃ x, observe p θ x = t := by
  classical
  rw [observation_joint_weight] at h
  constructor
  · by_contra! hz
    rw [le_antisymm hz (seed.nonnegative p),zero_mul,zero_mul] at h
    exact (lt_irrefl _ h)
  · by_contra! hz
    have hzero : eventProbability X (fun x => observe p θ x = t) = 0 := by
      unfold eventProbability probability
      simp [bit,hz,mean_const]
    rw [hzero,mul_zero] at h
    exact (lt_irrefl _ h)

def compatibleWorlds [Fintype Y] (predicate : Y → Prop) : Finset Y := by
  classical exact Finset.univ.filter predicate

@[simp] theorem mem_compatibleWorlds [Fintype Y] (predicate : Y → Prop) (y : Y) :
    y ∈ compatibleWorlds predicate ↔ predicate y := by classical simp [compatibleWorlds]

theorem compatible_worlds_card [Fintype Y] (predicate : Y → Prop) :
    (compatibleWorlds predicate).card = Nat.card {y // predicate y} := by
  classical
  rw [← Fintype.card_coe,← Nat.card_eq_fintype_card]
  exact Nat.card_congr (Equiv.subtypeEquivRight (mem_compatibleWorlds predicate))

/-- A realized observation with constant compatible-world likelihood has the
uniform posterior on those worlds. The public draw must have positive mass. -/
theorem observation_posterior_uniform_fiber (seed : Law P) (observe : P → Θ → X → T)
    (p : P) (hp : 0 < seed.weight p) (base θ : Θ) (x : X) (compatible : Θ → Prop)
    (hb : compatible base)
    (hl : ∀ w, eventProbability X (fun z => observe p w z = observe p base x) =
      @ite ℝ (compatible w) (Classical.propDecidable _)
        (eventProbability X (fun z => observe p base z = observe p base x)) 0) :
    jointPosterior (observationJoint seed observe) (p,observe p base x) θ =
      @ite ℝ (compatible θ) (Classical.propDecidable _)
        (1 / ((compatibleWorlds compatible).card : ℝ)) 0 := by
  classical
  let hit := eventProbability X (fun z => observe p base z = observe p base x)
  let s := Finset.univ.filter compatible
  let weight := seed.weight p * (1 / Fintype.card Θ) * hit
  have hpos : 0 < hit := by
    rw [show hit = eventProbability X (fun z => observe p base z = observe p base x) from rfl,
      eventProbability,probability,mean_bit_count]
    apply div_pos _ (card_pos_real X)
    exact_mod_cast Finset.card_pos.mpr ⟨x,by simp⟩
  have hw : 0 < weight := mul_pos (mul_pos hp (one_div_pos.mpr (card_pos_real Θ))) hpos
  have hcard : 0 < (s.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr ⟨base,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hb⟩⟩
  have hj (w : Θ) : (observationJoint seed observe).weight (w,p,observe p base x) =
      if compatible w then weight else 0 := by
    rw [observation_joint_weight,hl]
    by_cases h : compatible w <;> simp [h,weight,hit]
  change _ = @ite ℝ (compatible θ) (Classical.propDecidable _) (1 / (s.card : ℝ)) 0
  have hm : (rightMarginal (observationJoint seed observe)).weight (p,observe p base x) =
      s.card * weight := by
    change ∑ w, (observationJoint seed observe).weight (w,p,observe p base x) = _
    simp_rw [hj]
    rw [← Finset.sum_filter]
    simp [s,nsmul_eq_mul]
  unfold jointPosterior
  rw [hj,hm]
  by_cases ht : compatible θ
  · rw [if_pos ht,if_pos ht]
    field_simp [hw.ne',hcard.ne']
    ring
  · simp [ht]

/-- Shannon entropy of the conditional law at a realized transcript. -/
def transcriptPosteriorEntropy [Fintype Y] [Fintype Z]
    (law : Law (Y × Z)) (t : Z) : ℝ :=
  ∑ y, jointPosterior law t y * (-Real.log (jointPosterior law t y))

theorem transcript_posterior_entropy_of_flat [Fintype Y] [Fintype Z]
    (law : Law (Y × Z)) (t : Z) (support : Finset Y) (hs : support.Nonempty)
    (h : ∀ y, jointPosterior law t y =
      @ite ℝ (y ∈ support) (Classical.propDecidable _) (1 / (support.card : ℝ)) 0) :
    transcriptPosteriorEntropy law t = Real.log (support.card : ℝ) := by
  classical
  have he (y : Y) : jointPosterior law t y * (-Real.log (jointPosterior law t y)) =
      if y ∈ support then (support.card : ℝ)⁻¹ * Real.log (support.card : ℝ) else 0 := by
    rw [h]
    by_cases hy : y ∈ support <;> simp [hy,one_div,Real.log_inv]
  unfold transcriptPosteriorEntropy
  simp_rw [he]
  rw [← Finset.sum_filter]
  have hf : Finset.univ.filter (fun y => y ∈ support) = support := by ext; simp
  rw [hf]
  have hn : (support.card : ℝ) ≠ 0 := by exact_mod_cast (Finset.card_ne_zero.mpr hs)
  simp only [Finset.sum_const,nsmul_eq_mul,← mul_assoc,mul_inv_cancel₀ hn,one_mul]

/-- A uniform prior and a flat posterior on each supported transcript fiber give
mutual information as prior log-cardinality minus expected posterior log-cardinality. -/
theorem uniform_posterior_information [Fintype Y] [Nonempty Y] [Fintype Z]
    (p : Law (Y × Z)) (hp : leftMarginal p = Information.uniform Y)
    (count : Z → Nat)
    (h : ∀ y t, 0 < p.weight (y,t) →
      0 < count t ∧ jointPosterior p t y = 1 / (count t : ℝ)) :
    fullTranscriptMI p = Real.log (Fintype.card Y) -
      expect (rightMarginal p) (fun t => Real.log (count t)) := by
  classical
  rw [expect_right_marginal, ← expect_const p (Real.log (Fintype.card Y))]
  unfold fullTranscriptMI expect
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  rintro ⟨y,t⟩ _
  by_cases hz : p.weight (y,t) = 0
  · simp [klTerm,hz]
  · have hy := lt_of_le_of_ne (p.nonnegative (y,t)) (Ne.symm hz)
    obtain ⟨hc,hr⟩ := h y t hy
    have ht : 0 < (rightMarginal p).weight t :=
      hy.trans_le (Finset.single_le_sum (fun w _ => p.nonnegative (w,t)) (Finset.mem_univ y))
    have hN := card_pos_real Y
    have hc' : 0 < (count t : ℝ) := by exact_mod_cast hc
    have he : p.weight (y,t) / ((leftMarginal p).weight y * (rightMarginal p).weight t) =
        (Fintype.card Y : ℝ) / count t := by
      rw [hp]
      change _ / ((1 / (Fintype.card Y : ℝ)) * _) = _
      unfold jointPosterior at hr
      field_simp [ht.ne',hN.ne',hc'.ne'] at hr ⊢
      linear_combination (Fintype.card Y : ℝ) * hr
    rw [klTerm,he,Real.log_div hN.ne' hc'.ne',mul_sub]
    rfl

end
end RSE.Advanced
