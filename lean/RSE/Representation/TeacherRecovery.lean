import RSE.Representation.PredictiveRisk

namespace RSE.Representation
open Advanced
noncomputable section
attribute [local instance] Classical.propDecidable

/-- The right-hand terms pay separately for imperfect teacher semantics and
for predicting the wrong teacher code. -/
theorem teacher_summary_error_composition_bound {Ω K Y S : Type*}
    [Fintype Ω] [Fintype K] [Nonempty K] [Fintype Y]
    (law : Law Ω) (code : K → Y → ℝ) (v : Ω → Y → ℝ)
    (teacher : Ω → K) (summary : Ω → S) (interpret : K → S) (D : ℝ)
    (positive : 0 < D) (separated : ∀ i j, i ≠ j → D ≤ sqError (code i) (code j)) :
    expect law (fun u => bit (interpret (nearest code (v u)) ≠ summary u)) ≤
      expect law (fun u => bit (interpret (teacher u) ≠ summary u)) +
        4 * expect law (fun u => sqError (v u) (code (teacher u))) / D := by
  calc
    _ ≤ expect law (fun u => bit (interpret (teacher u) ≠ summary u) +
        bit (nearest code (v u) ≠ teacher u)) := by
      apply expect_mono
      intro u
      by_cases h₁ : interpret (teacher u) = summary u <;>
        by_cases h₂ : nearest code (v u) = teacher u <;> simp [bit, h₁, h₂] <;>
        split <;> norm_num
    _ ≤ _ := by
      rw [expect_add]
      exact add_le_add_left (nearest_code_decoder_error_bound law code v teacher D positive separated) _

end
end RSE.Representation
