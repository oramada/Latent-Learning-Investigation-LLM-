import RSE.Representation.PredictiveRisk

open scoped BigOperators
namespace RSE.Representation
open Advanced
noncomputable section

variable {X T Z D : Type*} [Fintype X] [Fintype T] [Fintype Z]

theorem bounded_reward_tv_bound (p q : Law X) (f : X → ℝ)
    (hf : ∀ x, 0 ≤ f x ∧ f x ≤ 1) :
    |expect p f - expect q f| ≤ tv p q :=
  joint_tv_policy_contraction p q _ le_rfl f hf

theorem tv_eq_half_l1 (p q : Law X) :
    tv p q = (∑ x, |p.weight x - q.weight x|) / 2 := by
  let d (x : X) := p.weight x - q.weight x
  have zeroSum : ∑ x, d x = 0 := by
    simp only [d,Finset.sum_sub_distrib,p.total,q.total,sub_self]
  have row (x : X) : |d x| = 2 * max (d x) 0 - d x := by
    rcases le_total (d x) 0 with h | h
    · rw [abs_of_nonpos h,max_eq_right h]
      ring
    · rw [abs_of_nonneg h,max_eq_left h]
      ring
  change (∑ x, max (d x) 0) = (∑ x, |d x|) / 2
  simp only [row,Finset.sum_sub_distrib,← Finset.mul_sum,zeroSum,sub_zero]
  ring

theorem joint_tv_as_expected_posterior_tv [Nonempty X] (p : Law (X × T)) :
    tv p (independentLaw (leftMarginal p) (rightMarginal p)) =
      expect (rightMarginal p) (fun t => tv (posterior p t) (leftMarginal p)) := by
  unfold tv expect
  rw [Fintype.sum_prod_type, Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro t _
  change _ = (rightMarginal p).weight t * ∑ x,
    max ((posterior p t).weight x - (leftMarginal p).weight x) 0
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro x _
  rw [← posterior_factor p x t, independentLaw_weight,
    mul_comm ((leftMarginal p).weight x), ← mul_sub,
    mul_max_of_nonneg _ _ ((rightMarginal p).nonnegative t), mul_zero]

def transcriptMarginal (p : Law ((X × T) × Z)) : Law (X × T) := mapLaw p Prod.fst

@[simp] theorem transcriptMarginal_represent (p : Law (X × T)) (E : T → Law Z) :
    transcriptMarginal (represent p E) = p := by
  apply law_ext
  intro xt
  classical
  have indicator (law : Law (X × T)) : expect law (fun xy => bit (xt = xy)) = law.weight xt := by
    simp [expect, bit, mul_ite, eq_comm]
  rw [← indicator, ← indicator p]
  simp only [transcriptMarginal, expect_mapLaw, represent, expect_bind, expect_point, Function.comp_apply]
  apply congrArg (expect p)
  funext a
  simp only [Function.comp_def]
  unfold expect
  dsimp only
  rw [← Finset.sum_mul, (E a.2).total, one_mul]

theorem expect_independent (p : Law X) (q : Law T) (f : X × T → ℝ) :
    expect (independentLaw p q) f = expect q (fun t => expect p (fun x => f (x,t))) := by
  simp [independentLaw]

variable [Nonempty (X × T)]

def comparedRow (J : Law ((X × T) × Z)) (z : Z) : Law (X × T) :=
  independentLaw (leftMarginal (posterior J z)) (rightMarginal (posterior J z))

def comparisonJoint (J : Law ((X × T) × Z)) : Law ((X × T) × Z) :=
  jointOf (rightMarginal J) (comparedRow J)

def posteriorDistortion (J : Law ((X × T) × Z)) : ℝ :=
  expect (rightMarginal J) (fun z => tv (posterior J z) (comparedRow J z))

theorem posterior_distortion_joint_tv_identity (J : Law ((X × T) × Z)) :
    tv J (comparisonJoint J) = posteriorDistortion J := by
  unfold tv posteriorDistortion expect comparisonJoint
  rw [Fintype.sum_prod_type, Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro z _
  change _ = (rightMarginal J).weight z *
    ∑ xt, max ((posterior J z).weight xt - (comparedRow J z).weight xt) 0
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro xt _
  rw [← posterior_factor J xt z, jointOf_weight, ← mul_sub,
    mul_max_of_nonneg _ _ ((rightMarginal J).nonnegative z), mul_zero]

theorem posterior_distortion_as_expected_posterior_tv [Nonempty X] (J : Law ((X × T) × Z)) :
    posteriorDistortion J = expect (rightMarginal J) (fun z =>
      expect (rightMarginal (posterior J z)) (fun t =>
        tv (posterior (posterior J z) t) (leftMarginal (posterior J z)))) := by
  simp only [posteriorDistortion,comparedRow,joint_tv_as_expected_posterior_tv]

/-- Conditional mutual information in nats as the expected conditional joint KL. -/
def conditionalInformation (J : Law ((X × T) × Z)) : ℝ :=
  expect (rightMarginal J) (fun z => fullTranscriptMI (posterior J z))

theorem conditional_information_distortion_bound (J : Law ((X × T) × Z)) :
    posteriorDistortion J ≤ Real.sqrt (conditionalInformation J / 2) := by
  apply Real.le_sqrt_of_sq_le
  calc
    _ ≤ expect (rightMarginal J) (fun z => tv (posterior J z) (comparedRow J z)^2) :=
      expected_square_lower _ _
    _ ≤ expect (rightMarginal J) (fun z => fullTranscriptMI (posterior J z) / 2) := by
      apply expect_mono; intro z
      have he := finite_pinsker_squared (posterior J z) _ (dominated_marginals (posterior J z))
      rw [relative_entropy_product_marginals] at he
      unfold comparedRow
      linarith
    _ = _ := by
      simp only [conditionalInformation, div_eq_mul_inv, mul_comm _ (2:ℝ)⁻¹, expect_scale]

theorem comparison_score_le [Fintype D] [Nonempty D] (J : Law ((X × T) × Z))
    (r : X → D → ℝ) (s : T → D) :
    expect (comparisonJoint J) (fun xtz => r xtz.1.1 (s xtz.1.2)) ≤
      value (representationMarginal J) r := by
  let gain (z : Z) (a : D) := expect (leftMarginal (posterior J z)) (fun x => r x a)
  let choose (z : Z) := best (gain z)
  apply le_trans _ ((finite_decision_value_attained _ r).2 choose)
  unfold decisionScore representationMarginal
  rw [expect_mapLaw]
  conv_rhs => rw [← jointOf_posterior J]
  simp only [comparisonJoint, expect_jointOf, comparedRow, expect_independent, Function.comp_apply]
  apply expect_mono
  intro z
  have hz : expect (leftMarginal (posterior J z)) (fun x => r x (choose z)) =
      expect (posterior J z) (fun x => r x.1 (choose z)) :=
    expect_left_marginal (posterior J z) (fun x => r x (choose z))
  rw [← hz]
  change expect (rightMarginal (posterior J z)) (fun t => gain z (s t)) ≤ gain z (choose z)
  rw [← expect_const (rightMarginal (posterior J z)) (gain z (choose z))]
  exact expect_mono _ fun t => best_ge (gain z) (s t)

/-- This direction uses only a common joint experiment. The reverse uses the
world-independent representation channel. Reward can evaluate an entire strategy. -/
theorem joint_adaptive_value_gap_le_posterior_tv [Fintype D] [Nonempty D]
    (J : Law ((X × T) × Z)) (r : X → D → ℝ) (hr : ∀ x a, 0 ≤ r x a ∧ r x a ≤ 1) :
    value (transcriptMarginal J) r - value (representationMarginal J) r ≤ posteriorDistortion J := by
  let s := bestDecision (transcriptMarginal J) r
  let f (u : (X × T) × Z) := r u.1.1 (s u.1.2)
  have h := tv_variational J (comparisonJoint J) f (fun u => hr _ _)
  rw [posterior_distortion_joint_tv_identity] at h
  have hle := comparison_score_le J r s
  change expect (comparisonJoint J) f ≤ _ at hle
  have he : value (transcriptMarginal J) r = expect J f := by simp [value,decisionScore,transcriptMarginal,f,s,Function.comp_def]
  rw [he]
  linarith

theorem adaptive_value_gap_le_posterior_tv [Fintype D] [Nonempty D] [Nonempty X]
    (J : Law (X × T)) (E : T → Law Z) (r : X → D → ℝ)
    (hr : ∀ x a, 0 ≤ r x a ∧ r x a ≤ 1) :
    0 ≤ value J r - value (representationMarginal (represent J E)) r ∧
    value J r - value (representationMarginal (represent J E)) r ≤ posteriorDistortion (represent J E) := by
  refine ⟨sub_nonneg.mpr (representation_value_le_transcript_value J E r), ?_⟩
  simpa only [transcriptMarginal_represent] using joint_adaptive_value_gap_le_posterior_tv (represent J E) r hr

theorem conditional_information_gap_bound [Fintype D] [Nonempty D] [Nonempty X]
    (J : Law (X × T)) (E : T → Law Z) (r : X → D → ℝ)
    (hr : ∀ x a, 0 ≤ r x a ∧ r x a ≤ 1) :
    value J r - value (representationMarginal (represent J E)) r ≤
      Real.sqrt (conditionalInformation (represent J E) / 2) :=
  (adaptive_value_gap_le_posterior_tv J E r hr).2.trans (conditional_information_distortion_bound _)

omit [Nonempty (X × T)] in
theorem actual_policy_gap_decomposition [Fintype D] [Nonempty D]
    (JT : Law (X × T)) (JZ : Law (X × Z)) (r : X → D → ℝ) (s : Z → D) :
    value JT r - decisionScore JZ r s =
      (value JT r - value JZ r) + (value JZ r - decisionScore JZ r s) := by ring

end
end RSE.Representation
