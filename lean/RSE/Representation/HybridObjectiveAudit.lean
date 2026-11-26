import RSE.Representation.PredictiveRisk
import RSE.Representation.PrimitiveComposition
import RSE.Representation.RestrictedPredictiveLearning

open scoped BigOperators
namespace RSE.Representation
open Advanced
noncomputable section
attribute [local instance] Classical.propDecidable

def hybridObjective (ntp pred variance predWeight varWeight : ℝ) : ℝ := ntp + predWeight * pred + varWeight * variance

theorem hybrid_zero_auxiliary_equals_ntp (ntp pred variance : ℝ) :
    hybridObjective ntp pred variance 0 0 = ntp := by simp [hybridObjective]

theorem ntp_le_hybrid (ntp pred variance predWeight varWeight : ℝ)
    (hp : 0 ≤ pred) (hv : 0 ≤ variance) (hl : 0 ≤ predWeight) (hb : 0 ≤ varWeight) :
    ntp ≤ hybridObjective ntp pred variance predWeight varWeight := by
  unfold hybridObjective
  linarith [mul_nonneg hl hp, mul_nonneg hb hv]

/-- Two allowable objective-value triples, with a zero variance penalty. -/
theorem hybrid_objective_not_transfer_monotone :
    ∃ ntp pred accuracy : Bool → ℝ,
      (∀ h, 0 ≤ ntp h ∧ 0 ≤ pred h ∧ 0 ≤ accuracy h ∧ accuracy h ≤ 1) ∧
      ntp false < ntp true ∧
      hybridObjective (ntp true) (pred true) 0 1 0 <
        hybridObjective (ntp false) (pred false) 0 1 0 ∧
      accuracy true < accuracy false := by
  refine ⟨fun h => if h then 1/4 else 0, fun h => if h then 0 else 1,
    fun h => if h then 1/2 else 1, ?_, ?_⟩
  · intro h
    cases h <;> norm_num
  · norm_num [hybridObjective]

theorem independent_target_shuffle_risk_floor {V C : Type*} [Fintype V] [Fintype C]
    (obs : Law C) (target : Law V) (value : V → ℝ) (predict : C → ℝ) :
    let m := expect target value
    expect obs (fun c => expect target (fun v => (predict c - value v)^2)) =
      expect target (fun v => (value v - m)^2) +
        expect obs (fun c => (predict c - m)^2) := by
  let m := expect target value
  have centered : expect target (fun v => value v - m) = 0 := by
    rw [expect_sub,expect_const,sub_self]
  have row (c : C) :
      expect target (fun v => (predict c - value v)^2) =
        expect target (fun v => (value v - m)^2) + (predict c - m)^2 := by
    simp_rw [show ∀ v, (predict c - value v)^2 =
      (value v - m)^2 + (predict c - m)^2 - (2 * (predict c - m)) * (value v - m)
        from fun _ => by ring]
    simp only [expect_sub,expect_add,expect_const,expect_scale,centered,mul_zero,sub_zero]
  simp only [row, expect_add, expect_const, m]

theorem independent_target_shuffle_bayes_optimal {V C : Type*} [Fintype V] [Fintype C]
    (obs : Law C) (target : Law V) (value : V → ℝ) (predict : C → ℝ) :
    let m := expect target value
    expect target (fun v => (value v - m)^2) ≤
      expect obs (fun c => expect target (fun v => (predict c - value v)^2)) := by
  rw [independent_target_shuffle_risk_floor]
  exact le_add_of_nonneg_right (expect_nonneg _ _ fun _ => sq_nonneg _)

end
end RSE.Representation
