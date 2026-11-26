import RSE.Representation.MaskedPredictiveBridge
import RSE.Representation.IIDHoeffding

namespace RSE.Representation
open Advanced Predictive Latent
open scoped BigOperators
noncomputable section

def lossMinimizer {I : Type*} [Fintype I] [Nonempty I] (loss : I → ℝ) : I :=
  best (fun i => -loss i)

theorem finite_predictor_class_minimizers_attained {I : Type*} [Fintype I] [Nonempty I]
    (population empirical : I → ℝ) :
    ∃ p e, (∀ i, population p ≤ population i) ∧ (∀ i, empirical e ≤ empirical i) :=
  ⟨lossMinimizer population, lossMinimizer empirical,
    fun i => neg_le_neg_iff.mp (best_ge (fun j => -population j) i),
    fun i => neg_le_neg_iff.mp (best_ge (fun j => -empirical j) i)⟩

theorem approximation_estimation_optimization_bound {I : Type*} [Fintype I] [Nonempty I]
    (population empirical : I → ℝ) (bayes ε ξ : ℝ) (chosen : I)
    (uniform : ∀ h, |empirical h - population h| ≤ ε)
    (fit : empirical chosen ≤ empirical (lossMinimizer empirical) + ξ) :
    population chosen - bayes ≤
      (population (lossMinimizer population) - bayes) + 2 * ε + ξ := by
  have h := neg_le_neg_iff.mp (best_ge (fun j => -empirical j) (lossMinimizer population))
  change empirical (lossMinimizer empirical) ≤ empirical (lossMinimizer population) at h
  linarith [(abs_le.mp (uniform chosen)).1,
    (abs_le.mp (uniform (lossMinimizer population))).2]

theorem simultaneous_certificate_union_bound {Ω I : Type*} [Fintype Ω]
    (law : Law Ω) (family : Finset I) (fail : Ω → I → Prop) (α : I → ℝ)
    (marginal : ∀ i ∈ family, expect law (fun x => @bit (fail x i) (Classical.propDecidable _)) ≤ α i) :
    expect law (fun x => @bit (∃ i ∈ family, fail x i)
      (@Finset.decidableExistsAndFinset I family (fail x) (fun _ => Classical.propDecidable _))) ≤
      min 1 (∑ i ∈ family, α i) :=
  (bounded_union law family fail).trans (min_le_min le_rfl (Finset.sum_le_sum marginal))

/-- Conditional on a uniform generalization event at the stated statistical
unit, the selected finite-class predictor wins in the masked experiment. -/
theorem masked_finite_class_winner_bound {I S A : Type*} [Fintype I] [Nonempty I] [Fintype S]
    [AddCommGroup A] [Fintype A] [DecidableEq A] {d n : ℕ} {r : Fin d → ℕ}
    (draw₁ draw₂ : Law (Fin n → S))
    (expose₁ expose₂ : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1)
    (first : I → MaskedObs (Fin n → S) n r A → Fin d → A → ℝ)
    (second : MaskedObs (Fin n → S) n r A → Fin d → A → ℝ)
    (empirical : I → ℝ) (chosen : I) (ε ξ : ℝ)
    (uniform : ∀ h, |empirical h - maskedRisk draw₁ (fun s j => expose₁ (s j)) w (first h)| ≤ ε)
    (fit : empirical chosen ≤ empirical (lossMinimizer empirical) + ξ)
    (margin :
      let E := fun s j => expose₁ (s j)
      let L := fun h => maskedRisk draw₁ E w (first h)
      2 * ((L (lossMinimizer L) - maskedFloor (A := A) draw₁ E w) + 2*ε + ξ) <
        publicCurve draw₁ expose₁ (chance A) w 0 - publicCurve draw₂ expose₂ (chance A) w 0) :
    maskedAccuracy draw₂ (fun s j => expose₂ (s j)) w second <
      maskedAccuracy draw₁ (fun s j => expose₁ (s j)) w (first chosen) := by
  have h := approximation_estimation_optimization_bound
    (fun h => maskedRisk draw₁ (fun s j => expose₁ (s j)) w (first h)) empirical
    (maskedFloor (A := A) draw₁ (fun s j => expose₁ (s j)) w) ε ξ chosen uniform fit
  have certificate := (masked_order_predictive_loss_certificate draw₁ draw₂ expose₁ expose₂
    w hw ht (first chosen) second).1
  dsimp only at margin certificate
  linarith

/-- The per-example weighted Brier loss evaluated on a fresh library and transcript. -/
def maskedExampleLoss {P A : Type*} [Fintype A] {d n : ℕ} {r : Fin d → ℕ}
    (w : Fin d → ℝ) (f : MaskedObs P n r A → Fin d → A → ℝ)
    (sample : Library d A × MaskedObs P n r A) : ℝ :=
  ∑ i, w i * sqError (f sample.2 i) (oneHot (sample.1 i))

theorem expect_maskedExampleLoss {P A : Type*} [Fintype P] [AddCommGroup A] [Fintype A]
    {d n : ℕ} {r : Fin d → ℕ} (draws : Law P) (E : P → ShareExposure n d r)
    (w : Fin d → ℝ) (f : MaskedObs P n r A → Fin d → A → ℝ) :
    expect (hyperedgeJoint draws E) (maskedExampleLoss w f) = maskedRisk draws E w f := by
  change expect (hyperedgeJoint draws E)
    (fun u => ∑ i, w i * sqError (f u.2 i) (oneHot (u.1 i))) = _
  simp only [expect_sum, expect_scale, maskedRisk, maskedExpect]

theorem maskedExampleLoss_bounded {P A : Type*} [Fintype A]
    {d n : ℕ} {r : Fin d → ℕ} (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i)
    (ht : ∑ i, w i = 1) (f : MaskedObs P n r A → Fin d → A → ℝ)
    (nonneg : ∀ t i a, 0 ≤ f t i a) (total : ∀ t i, ∑ a, f t i a = 1)
    (u : Library d A × MaskedObs P n r A) :
    0 ≤ maskedExampleLoss w f u ∧ maskedExampleLoss w f u ≤ 2 := by
  unfold maskedExampleLoss
  refine ⟨Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sqError_nonneg _ _)), ?_⟩
  calc
    _ ≤ ∑ i, w i * 2 := Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (brier_oneHot_le_two _ _ (nonneg u.2 i) (total u.2 i)) (hw i)
    _ = 2 := by rw [← Finset.sum_mul, ht, one_mul]

/-- An IID training sample consists of independent copies of the full first-layout
experiment. With the declared margin, approximate empirical minimization selects a
winner on the fixed population comparison with the stated probability. -/
theorem masked_finite_class_iid_winner {I S A : Type*} [Fintype I] [Nonempty I] [Fintype S]
    [AddCommGroup A] [Fintype A] [DecidableEq A] {d n m : ℕ} {r : Fin d → ℕ}
    (draw₁ draw₂ : Law (Fin n → S))
    (expose₁ expose₂ : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1)
    (first : I → MaskedObs (Fin n → S) n r A → Fin d → A → ℝ)
    (second : MaskedObs (Fin n → S) n r A → Fin d → A → ℝ)
    (nonneg : ∀ h t i a, 0 ≤ first h t i a) (total : ∀ h t i, ∑ a, first h t i a = 1)
    (hm : 0 < m) (ε ξ : ℝ) (hε : 0 < ε)
    (choose : (Fin m → Library d A × MaskedObs (Fin n → S) n r A) → I)
    (fit : ∀ sample,
      let emp := fun h => iidSampleMean (maskedExampleLoss w (first h)) sample
      emp (choose sample) ≤ emp (lossMinimizer emp) + ξ)
    (margin :
      let E := fun s j => expose₁ (s j)
      let L := fun h => maskedRisk draw₁ E w (first h)
      2 * ((L (lossMinimizer L) - maskedFloor (A := A) draw₁ E w) + 2*ε + ξ) <
        publicCurve draw₁ expose₁ (chance A) w 0 - publicCurve draw₂ expose₂ (chance A) w 0) :
    1 - min 1 (2 * (Fintype.card I : ℝ) * Real.exp (-2 * (m : ℝ) * ε^2 / 2^2)) ≤
      finiteEventMass (iidExposure (hyperedgeJoint draw₁ (fun s j => expose₁ (s j))) m)
        (fun sample => maskedAccuracy draw₂ (fun s j => expose₂ (s j)) w second <
          maskedAccuracy draw₁ (fun s j => expose₁ (s j)) w (first (choose sample))) := by
  let loss := fun h => maskedExampleLoss w (first h)
  let law := hyperedgeJoint (A := A) draw₁ (fun s j => expose₁ (s j))
  have hb : ∀ h u, 0 ≤ loss h u ∧ loss h u ≤ 2 :=
    fun h => maskedExampleLoss_bounded w hw ht (first h) (nonneg h) (total h)
  refine (finite_class_uniform_success law loss hm 2 ε (by norm_num) hε hb).trans ?_
  apply finiteEventMass_mono
  intro sample uniform
  have hr (h : I) : expect law (loss h) = maskedRisk draw₁ (fun s j => expose₁ (s j)) w (first h) :=
    expect_maskedExampleLoss draw₁ (fun s j => expose₁ (s j)) w (first h)
  simp only [hr] at uniform
  exact masked_finite_class_winner_bound draw₁ draw₂ expose₁ expose₂ w hw ht first second
    (fun h => iidSampleMean (loss h) sample) (choose sample) ε ξ uniform (fit sample) margin

end
end RSE.Representation
