import RSE.Advanced.DecisionProblem

namespace RSE.Representation

theorem one_sided_pairwise_margin_certificate {V₁ V₂ A₁ A₂ b₁ b₂ : ℝ}
    (h₁ : 0 ≤ V₁ - A₁ ∧ V₁ - A₁ ≤ b₁) (h₂ : 0 ≤ V₂ - A₂ ∧ V₂ - A₂ ≤ b₂) :
    V₁ - V₂ - b₁ ≤ A₁ - A₂ ∧ A₁ - A₂ ≤ V₁ - V₂ + b₂ := by
  exact ⟨by linarith [h₁.2,h₂.1], by linarith [h₁.1,h₂.2]⟩

theorem absolute_error_pairwise_margin_certificate {V₁ V₂ A₁ A₂ b₁ b₂ : ℝ}
    (h₁ : |V₁ - A₁| ≤ b₁) (h₂ : |V₂ - A₂| ≤ b₂) :
    V₁ - V₂ - b₁ - b₂ ≤ A₁ - A₂ ∧ A₁ - A₂ ≤ V₁ - V₂ + b₁ + b₂ := by
  obtain ⟨l₁,u₁⟩ := abs_le.mp h₁
  obtain ⟨l₂,u₂⟩ := abs_le.mp h₂
  exact ⟨by linarith, by linarith⟩

theorem certified_practical_equivalence_sound {lo hi gap margin : ℝ}
    (bounds : lo ≤ gap ∧ gap ≤ hi) (inside : -margin ≤ lo ∧ hi ≤ margin) :
    |gap| ≤ margin :=
  abs_le.mpr ⟨inside.1.trans bounds.1, bounds.2.trans inside.2⟩

inductive Verdict where
  | first | second | equivalent | abstain
  deriving DecidableEq, Repr

noncomputable def certify (margin lo hi : ℝ) : Verdict :=
  if margin < lo then .first else if hi < -margin then .second
  else if -margin ≤ lo ∧ hi ≤ margin then .equivalent else .abstain

theorem certify_sound {margin lo hi gap : ℝ} (bounds : lo ≤ gap ∧ gap ≤ hi) :
    match certify margin lo hi with
    | .first => margin < gap
    | .second => gap < -margin
    | .equivalent => |gap| ≤ margin
    | .abstain => True := by
  by_cases h₁ : margin < lo
  · simpa [certify, h₁] using h₁.trans_le bounds.1
  by_cases h₂ : hi < -margin
  · simpa [certify, h₁, h₂] using bounds.2.trans_lt h₂
  by_cases h₃ : -margin ≤ lo ∧ hi ≤ margin
  · simpa [certify, h₁, h₂, h₃] using certified_practical_equivalence_sound bounds h₃
  · simp [certify, h₁, h₂, h₃]

theorem finite_candidate_actual_regret_bound {I : Type*} [Fintype I] [Nonempty I]
    (ideal actual : I → ℝ) (chosen : I) (gap budget : ℝ)
    (dom : ∀ i, actual i ≤ ideal i)
    (near : ideal (Advanced.best ideal) - ideal chosen ≤ gap)
    (deficit : ideal chosen - actual chosen ≤ budget) :
    actual (Advanced.best actual) - actual chosen ≤ gap + budget := by
  have h := dom (Advanced.best actual)
  have hm := Advanced.best_ge ideal (Advanced.best actual)
  linarith

end RSE.Representation
