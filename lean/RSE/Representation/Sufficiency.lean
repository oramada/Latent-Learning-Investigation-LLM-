import RSE.Representation.ApproximateDecision

namespace RSE.Representation
open Advanced
noncomputable section

variable {X T Z D : Type*} [Fintype X] [Fintype T] [Fintype Z] [Fintype D]
  [Nonempty X] [Nonempty T] [Nonempty D]

/-- Conditional independence of worlds and original transcripts given each
supported representation. -/
def Sufficient (J : Law ((X × T) × Z)) : Prop :=
  ∀ z, 0 < (rightMarginal J).weight z → posterior J z = comparedRow J z

theorem sufficient_zero_distortion (J : Law ((X × T) × Z)) (h : Sufficient J) :
    posteriorDistortion J = 0 := by
  rw [posteriorDistortion, ← expect_const (rightMarginal J) 0]
  apply expect_ext
  intro z hz
  rw [h z hz]
  simp [tv]

theorem posterior_sufficiency_preserves_all_decisions (J : Law (X × T))
    (E : T → Law Z) (hs : Sufficient (represent J E)) (r : X → D → ℝ)
    (hr : ∀ x a, 0 ≤ r x a ∧ r x a ≤ 1) :
    value J r = value (representationMarginal (represent J E)) r := by
  obtain ⟨lower,upper⟩ := adaptive_value_gap_le_posterior_tv J E r hr
  rw [sufficient_zero_distortion _ hs] at upper
  linarith

end
end RSE.Representation
