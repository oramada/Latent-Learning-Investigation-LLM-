import RSE.Predictive.HyperedgePosterior
import RSE.Advanced.WindowGeometry

open scoped BigOperators

namespace RSE.Predictive

open Information Advanced

def predecessorsVisible (W t : Nat) (required : Finset Nat) : Prop :=
  ∀ p ∈ required, p < t ∧ t-p ≤ W

theorem directed_witness_visible_iff (W t : Nat) (P : Finset Nat) (h : P.Nonempty) :
    predecessorsVisible W t P ↔ P.max' h < t ∧ t-W ≤ P.min' h := by
  constructor
  · intro hp
    have hl := hp (P.min' h) (Finset.min'_mem P h)
    exact ⟨(hp _ (Finset.max'_mem _ _)).1,by omega⟩
  · intro hbounds p hp
    have hl := (Finset.min'_le _ _ hp)
    have hr := (Finset.le_max' _ _ hp).trans_lt hbounds.1
    exact ⟨hr,by omega⟩

noncomputable section

def atPosition [Fintype Ω] (law : Law Ω) (reaches : Ω → Prop)
    (target : Ω → A) (ctx : Ω → C) : ℝ := by
  classical
  exact if h : 0 < mass law reaches then
    mass law reaches * conditionalEntropy (restrict law reaches h) target ctx else 0

theorem bounded_loss_excess_sum [Fintype Ω] [Fintype I] (law : Law Ω)
    (reaches : I → Ω → Prop) (target : I → Ω → A) (keep : I → Ω → C) (drop : I → Ω → D) :
    (∑ i, atPosition law (reaches i) (target i) (keep i)) -
      (∑ i, atPosition law (reaches i) (target i) (fun ω => (keep i ω,drop i ω))) =
      ∑ i, if h : 0 < mass law (reaches i) then mass law (reaches i) *
        conditionalMI (restrict law (reaches i) h) (target i) (drop i) (keep i) else 0 := by
  classical
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : 0 < mass law (reaches i) <;> simp [atPosition,h,conditionalMI,mul_sub]

def retainedMasks (seen : Finset (Fin r)) (x : Fin r → A) : Fin r → Option A :=
  fun i => if i ∈ seen then some (x i) else none

theorem sum_masks_conditional_entropy [AddCommGroup A] [Fintype A]
    (seen : Finset (Fin r)) :
    conditionalEntropy (Information.uniform (Fin r → A)) (fun x => ∑ i, x i)
      (retainedMasks seen) = if seen = Finset.univ then 0 else Real.log (Fintype.card A) := by
  classical
  by_cases h : seen = Finset.univ
  · rw [if_pos h]
    apply conditionalEntropy_determined
    intro x y he
    have hh : x = y := by
      funext i
      have hi := congrFun he i
      simpa [retainedMasks,h] using hi
    rw [hh]
  · rw [if_neg h]
    have hx : ∃ i, i ∉ seen := by
      by_contra! h'
      exact h (Finset.eq_univ_of_forall h')
    obtain ⟨i,hi⟩ := hx
    let shift (a : A) : (Fin r → A) ≃ (Fin r → A) :=
      Equiv.piCongrRight fun j => Equiv.addRight (if j = i then a else 0)
    refine conditionalEntropy_uniform_shift _ _ shift ?_ ?_
    · intro a x
      change (∑ j, (x j + if j = i then a else 0)) = _
      simp [Finset.sum_add_distrib]
    · intro a x
      funext j
      by_cases hj : j ∈ seen
      · have hn : j ≠ i := fun he => hi (he ▸ hj)
        simp [retainedMasks,shift,hj,hn]
      · simp [retainedMasks,hj]

theorem conditional_entropy_context_equiv [Fintype Ω] (law : Law Ω) (x : Ω → A)
    (b : Ω → B) (c : Ω → C) (h : ∀ v w, b v = b w ↔ c v = c w) :
    conditionalEntropy law x b = conditionalEntropy law x c := by
  unfold conditionalEntropy
  apply Finset.sum_congr rfl
  intro w _
  have h₁ : outcome law b w = outcome law c w := mass_congr _ (fun v => h v w)
  have h₂ : outcome law (fun v => (b v,x v)) w = outcome law (fun v => (c v,x v)) w :=
    mass_congr _ (fun v => by simp only [Prod.mk.injEq,h v w])
  rw [conditionalMass,conditionalMass,h₁,h₂]

def witnessLoss [Fintype I] (visible : I → Bool) (good bad : I → ℝ) : ℝ :=
  ∑ i, if visible i then good i else bad i

/-- The directed subclass requires its conditional-entropy law at each event. -/
theorem witness_class_loss_exact [Fintype Ω] [Fintype I] (law : Law Ω)
    (x : I → Ω → A) (ctx : I → Ω → C) (visible : I → Bool) (good bad : I → ℝ)
    (hgood : ∀ i, visible i = true → conditionalEntropy law (x i) (ctx i) = good i)
    (hbad : ∀ i, visible i = false → conditionalEntropy law (x i) (ctx i) = bad i) :
    (∑ i, conditionalEntropy law (x i) (ctx i)) = witnessLoss visible good bad := by
  apply Finset.sum_congr rfl
  intro i _
  cases h : visible i
  · simpa only [h,Bool.false_eq_true,if_false] using hbad i h
  · simpa only [h,if_true] using hgood i h

def witnessSavings [Fintype I] (visible : I → Bool) (good bad : I → ℝ) : ℝ :=
  ∑ i, if visible i then bad i-good i else 0

theorem witness_class_layout_sign_exact [Fintype I]
    (v w : I → Bool) (good bad : I → ℝ) :
    witnessLoss v good bad < witnessLoss w good bad ↔
      witnessSavings w good bad < witnessSavings v good bad := by
  have he (u : I → Bool) : witnessLoss u good bad =
      (∑ i, bad i) - witnessSavings u good bad := by
    unfold witnessLoss witnessSavings
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    cases h : u i <;> simp [h]
  rw [he,he,sub_lt_sub_iff_left]

end
end RSE.Predictive
