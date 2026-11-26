import RSE.Predictive.RobustPrediction

namespace RSE.Predictive

open Advanced

noncomputable section

/-- Each stage receives a compatible feature family. The outer law controls
only how often each family contributes. -/
theorem compatible_mixture_stability [Fintype F] [Fintype W] (p q : Law F)
    (w w' : F → Law W) (v : F → W → ℝ) (h : ∀ f i, 0 ≤ v f i ∧ v f i ≤ 1) :
    |expect p (fun f => expect (w f) (v f)) - expect q (fun f => expect (w' f) (v f))| ≤
      tv p q + expect q (fun f => tv (w f) (w' f)) := by
  have hf (f : F) : 0 ≤ expect (w f) (v f) ∧ expect (w f) (v f) ≤ 1 := by
    constructor
    · rw [← expect_const (w f) 0]
      exact expect_mono _ (fun i => (h f i).1)
    · rw [← expect_const (w f) 1]
      exact expect_mono _ (fun i => (h f i).2)
  apply (abs_sub_le _ (expect q (fun f => expect (w f) (v f))) _).trans
  apply add_le_add (weight_tv_visibility_stability p q _ hf)
  unfold expect
  rw [← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro f _
  rw [← mul_sub,abs_mul,abs_of_nonneg (q.nonnegative f)]
  exact mul_le_mul_of_nonneg_left (window_mixture_tv_stability (w f) (w' f) _ (h f))
    (q.nonnegative f)

inductive Outcome where
  | first | second | tie
  deriving DecidableEq, Repr

def realizedOutcome (deadZone gap : ℚ) : Outcome :=
  if deadZone < gap then .first else if deadZone < -gap then .second else .tie

/-- Predictions are functions of the frozen input and parameters. Measurements
are inputs only to evaluation. -/
structure FrozenPrediction (Features : Type*) where
  predict : Features → Recommendation
  tieTolerance : ℚ

def predictionOutcome (frozen : FrozenPrediction Features) (x : Features) (actualGap : ℚ) :
    Recommendation × Outcome :=
  (frozen.predict x,realizedOutcome frozen.tieTolerance actualGap)

theorem frozen_prediction_independent_of_measurement (f : FrozenPrediction Features)
    (x : Features) (a b : ℚ) :
    (predictionOutcome f x a).1 = (predictionOutcome f x b).1 := rfl

end
end RSE.Predictive
