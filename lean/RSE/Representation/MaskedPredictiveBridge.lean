import RSE.Representation.AdaptiveRepresentation
import RSE.Representation.WinnerCertificates

open scoped BigOperators
namespace RSE.Representation
open Advanced Latent Predictive
noncomputable section
attribute [local instance] Classical.propDecidable

variable {d n : ℕ} {r : Fin d → ℕ} {A P : Type*}
  [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype P]

abbrev MaskedObs (P : Type*) (n : ℕ) {d : ℕ} (r : Fin d → ℕ) (A : Type*) :=
  P × ShareValues n r A

def summary (E : ShareExposure n d r) (t : ShareValues n r A) (i : Fin d) : Option A :=
  if i ∈ shareRecovered E then some (recoverShares E t i) else none

def codeLaw (a : Option A) : Law A :=
  match a with
  | none => Information.uniform A
  | some x => point x

def code (a : Option A) : A → ℝ := (codeLaw a).weight

omit [DecidableEq A] in
@[simp] theorem code_none (a : A) : code (none : Option A) a = chance A := rfl
@[simp] theorem code_some (a : A) : code (some a) = oneHot a := by
  funext b
  simp [code,codeLaw,point,oneHot,bit,eq_comm]

/-- Expectation over actual Order III exposed values, with the public draw retained. -/
def maskedExpect (draws : Law P) (E : P → ShareExposure n d r)
    (f : Library d A → MaskedObs P n r A → ℝ) :=
  expect (hyperedgeJoint draws E) (fun pair => f pair.1 pair.2)

omit [DecidableEq A] in
theorem masked_expect_eq (draws : Law P) (E : P → ShareExposure n d r)
    (f : Library d A → MaskedObs P n r A → ℝ) :
    maskedExpect draws E f =
      expect draws (fun p => mean (Library d A) (fun θ => mean (ShareMasks n r A) fun x =>
        f θ (p, shareObserved (E p) θ x))) := by
  exact observation_joint_expect draws _ _

omit [DecidableEq A] in
theorem coordinate_mean (i : Fin d) (f : A → ℝ) :
    mean (Library d A) (fun θ => f (θ i)) = mean A f := by
  let F (θ : Library d A) := f (θ i)
  calc
    _ = mean A (fun a => mean (Library d A) (fun θ => F (changeAt i a θ))) := by
      simp_rw [fun a => mean_equiv (changeAt i a) F,mean_const]
      rfl
    _ = mean (Library d A) (fun θ => mean A (fun a => F (changeAt i a θ))) := mean_comm _
    _ = _ := by
      have h (θ : Library d A) : mean A (fun a => F (changeAt i a θ)) = mean A f := by
        simp only [F, changeAt_apply, if_pos rfl]
        exact mean_equiv (Equiv.addLeft (θ i)) f
      simp_rw [h,mean_const]

omit [DecidableEq A] in
/-- The exact conditional law of a single mechanism, expressed as the tower
identity for all tests of that coordinate and the observed transcript. -/
theorem masked_posterior_codebook_exact (draws : Law P) (E : P → ShareExposure n d r)
    (i : Fin d) (f : MaskedObs P n r A → A → ℝ) :
    maskedExpect draws E (fun θ t => f t (θ i)) =
      maskedExpect draws E (fun _ t => expect (codeLaw (summary (E t.1) t.2 i)) (f t)) := by
  simp only [masked_expect_eq]
  apply congrArg (expect draws)
  funext p
  rw [hyperedge_posterior_resampling (E p) (fun θ values => f (p,values) (θ i))]
  apply mean_congr
  intro θ
  apply mean_congr
  intro x
  by_cases hi : i ∈ shareRecovered (E p)
  · have h := recover_shares_correct (E p) θ x i hi
    simp [summary, hi, codeLaw, complete, mean_const,h]
  · simp only [summary, hi, if_false, codeLaw, complete]
    rw [coordinate_mean, uniform_expect_mean]

theorem masked_recovered_summary_sufficient (draws : Law P) (E : P → ShareExposure n d r)
    (p : P) (hp : 0 < draws.weight p) (base θ : Library d A) (x : ShareMasks n r A) :
    jointPosterior (hyperedgeJoint draws E) (p,shareObserved (E p) base x) θ =
      if ∀ i, (summary (E p) (shareObserved (E p) base x) i).isSome →
        θ i = (summary (E p) (shareObserved (E p) base x) i).getD 0 then
        1 / (Fintype.card A : ℝ) ^ (d-(shareRecovered (E p)).card) else 0 := by
  rw [fresh_hyperedge_transcript_posterior draws E p hp base θ x]
  have h (i : Fin d) (hi : i ∈ shareRecovered (E p)) := recover_shares_correct (E p) base x i hi
  congr 1
  apply propext
  constructor
  · intro hθ i hi
    by_cases hm : i ∈ shareRecovered (E p)
    · simp [summary, hm, h i hm, hθ i hm]
    · simp [summary, hm] at hi
  · intro hθ i hi
    have hh := hθ i (by simp [summary,hi])
    simpa [summary, hi,h i hi] using hh

def maskedRisk (draws : Law P) (E : P → ShareExposure n d r) (w : Fin d → ℝ)
    (f : MaskedObs P n r A → Fin d → A → ℝ) :=
  ∑ i, w i * maskedExpect draws E (fun θ t => sqError (f t i) (oneHot (θ i)))

def maskedFloor (draws : Law P) (E : P → ShareExposure n d r) (w : Fin d → ℝ) :=
  ∑ i, w i * maskedExpect draws E
    (fun (_ : Library d A) t => if i ∈ shareRecovered (E t.1) then 0 else 1-chance A)

def maskedExcess (draws : Law P) (E : P → ShareExposure n d r) (w : Fin d → ℝ)
    (f : MaskedObs P n r A → Fin d → A → ℝ) :=
  ∑ i, w i * maskedExpect draws E
    (fun (_ : Library d A) t => sqError (f t i) (code (summary (E t.1) t.2 i)))

def maskedAccuracy (draws : Law P) (E : P → ShareExposure n d r) (w : Fin d → ℝ)
    (f : MaskedObs P n r A → Fin d → A → ℝ) :=
  ∑ i, w i * maskedExpect draws E (fun θ t => bit (θ i = argmax (f t i)))

theorem code_floor (a : Option A) : 1 - (∑ y, code a y ^ 2) =
    if a.isSome then 0 else 1-chance A := by
  cases a with
  | some x =>
    simp [code_some,oneHot,ite_pow,eq_comm]
  | none =>
    have h : (Fintype.card A : ℝ) ≠ 0 := (card_pos_real A).ne'
    have he : (Fintype.card A : ℝ) * (chance A)^2 = chance A := by
      unfold chance; field_simp; ring
    simp [code_none,he]

theorem masked_brier_excess_identity (draws : Law P) (E : P → ShareExposure n d r)
    (w : Fin d → ℝ) (f : MaskedObs P n r A → Fin d → A → ℝ) :
    maskedRisk draws E w f = maskedFloor (A := A) draws E w + maskedExcess draws E w f := by
  unfold maskedRisk maskedFloor maskedExcess
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl; intro i _
  rw [← mul_add, masked_posterior_codebook_exact draws E i
    (fun t y => sqError (f t i) (oneHot y))]
  unfold maskedExpect
  rw [← expect_add]
  apply congrArg (w i * ·)
  apply congrArg (expect (hyperedgeJoint draws E))
  funext u
  dsimp only
  rw [brier_row]
  change (1 - ∑ y, code (summary (E u.2.1) u.2.2 i) y ^ 2) +
    sqError (f u.2 i) (code (summary (E u.2.1) u.2.2 i)) = _
  rw [code_floor]
  by_cases hi : i ∈ shareRecovered (E u.2.1) <;> simp [summary,hi]

theorem weighted_missing {A : Type*} [Fintype A] [Nonempty A] {d : ℕ} (w : Fin d → ℝ)
    (ht : ∑ i, w i = 1) (R : Finset (Fin d)) :
    (∑ i, w i * (if i ∈ R then 0 else 1-chance A)) =
      1 - weightedOpt (chance A) w R 0 := by
  unfold weightedOpt
  rw [topK_zero,add_zero]
  have hf (i : Fin d) : w i * (if i ∈ R then 0 else 1-chance A) =
      (if i ∈ Rᶜ then w i else 0) * (1-chance A) := by
    by_cases hi : i ∈ R <;> simp [hi]
  simp_rw [hf,← Finset.sum_mul,← Finset.sum_filter]
  have hsum : Finset.univ.filter (fun i => i ∈ Rᶜ) = Rᶜ := by ext i; simp
  rw [hsum]
  have he := coveredWeight_complement w ht R
  change coveredWeight w Rᶜ * _ = _
  linear_combination (1-chance A) * he

omit [DecidableEq A] in
theorem masked_brier_bayes_risk_exact [Fintype S]
    (draws : Law (Fin n → S)) (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (w : Fin d → ℝ) (ht : ∑ i, w i = 1) :
    maskedFloor (A := A) draws (fun s j => expose (s j)) w =
      1 - publicCurve draws expose (chance A) w 0 := by
  unfold maskedFloor publicCurve
  have hs : (∑ i, w i * expect draws (fun s =>
        if i ∈ shareRecovered (fun j => expose (s j)) then 0 else 1 - chance A)) =
      expect draws (fun s => ∑ i, w i *
        (if i ∈ shareRecovered (fun j => expose (s j)) then 0 else 1 - chance A)) := by
    simp only [expect_sum, expect_scale]
  have hm (i : Fin d) :
      maskedExpect (A := A) draws (fun s j => expose (s j))
        (fun _ t => if i ∈ shareRecovered (fun j => expose (t.1 j)) then 0 else 1 - chance A) =
      expect draws (fun s => if i ∈ shareRecovered (fun j => expose (s j)) then 0 else 1 - chance A) := by
    rw [masked_expect_eq]
    apply congrArg (expect draws)
    funext s
    let v : ℝ := if i ∈ shareRecovered (fun j => expose (s j)) then 0 else 1 - chance A
    change mean (Library d A) (fun _ => mean (ShareMasks n r A) (fun _ => v)) = v
    rw [mean_const, mean_const]
  change (∑ i, w i * maskedExpect (A := A) draws (fun s j => expose (s j))
        (fun _ t => if i ∈ shareRecovered (fun j => expose (t.1 j)) then 0 else 1 - chance A)) = _
  simp only [hm]
  rw [hs]
  simp_rw [weighted_missing (A := A) w ht, recovered_eq_hyperedge]
  rw [expect_sub, expect_const]

omit [DecidableEq A] in
theorem known_wrong_cost (y : A) (f : A → ℝ) (wrong : argmax f ≠ y) :
    1 ≤ 2 * sqError f (oneHot y) := by
  have hm : f y ≤ f (argmax f) := best_ge f y
  have hp := two_coordinate_bound (oneHot y) f y (argmax f) wrong.symm
  simp [oneHot, wrong.symm] at hp
  nlinarith [sq_nonneg (1-f y-f (argmax f))]

theorem masked_pointwise_regret (a : Option A) (f : A → ℝ) :
    let p := code a
    0 ≤ (if a.isSome then 1 else chance A) - p (argmax f) ∧
    (if a.isSome then 1 else chance A) - p (argmax f) ≤ 2 * sqError f p := by
  cases a with
  | none => simp [sqError_nonneg, mul_nonneg]
  | some y =>
    simp only [code_some, Option.isSome_some, if_true]
    by_cases h : argmax f = y
    · simp [oneHot,h,sqError_nonneg,mul_nonneg]
    · have hn : y ≠ argmax f := Ne.symm h
      simpa [oneHot,hn] using
        (show (0:ℝ) ≤ 1 ∧ 1 ≤ 2 * sqError f (oneHot y) from ⟨zero_le_one,known_wrong_cost y f h⟩)

def maskedIdeal (draws : Law P) (E : P → ShareExposure n d r) (w : Fin d → ℝ) :=
  ∑ i, w i * maskedExpect draws E
    (fun (_ : Library d A) t => if i ∈ shareRecovered (E t.1) then 1 else chance A)

omit [DecidableEq A] in
theorem masked_ideal_plus_floor (draws : Law P) (E : P → ShareExposure n d r)
    (w : Fin d → ℝ) (ht : ∑ i, w i = 1) :
    maskedIdeal (A := A) draws E w + maskedFloor (A := A) draws E w = 1 := by
  unfold maskedIdeal maskedFloor maskedExpect
  rw [← Finset.sum_add_distrib]
  calc
    _ = ∑ i, w i := by
      apply Finset.sum_congr rfl
      intro i _
      rw [← mul_add, ← expect_add]
      have h (u : Library d A × MaskedObs P n r A) :
          (if i ∈ shareRecovered (E u.2.1) then 1 else chance A) +
            (if i ∈ shareRecovered (E u.2.1) then 0 else 1-chance A) = 1 := by
        split <;> simp_all
      simp only [h,expect_const,mul_one]
    _ = _ := ht

theorem masked_accuracy_from_codes (draws : Law P) (E : P → ShareExposure n d r)
    (w : Fin d → ℝ) (f : MaskedObs P n r A → Fin d → A → ℝ) :
    maskedAccuracy draws E w f = ∑ i, w i * maskedExpect draws E
      (fun (_ : Library d A) t => code (summary (E t.1) t.2 i) (argmax (f t i))) := by
  unfold maskedAccuracy
  apply Finset.sum_congr rfl
  intro i _
  rw [masked_posterior_codebook_exact draws E i (fun t y => bit (y = argmax (f t i)))]
  apply congrArg (w i * ·)
  unfold maskedExpect
  apply congrArg (expect (hyperedgeJoint draws E))
  funext u
  simp [expect,bit,mul_ite,code]

theorem masked_argmax_regret_le_twice_excess (draws : Law P) (E : P → ShareExposure n d r)
    (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i)
    (f : MaskedObs P n r A → Fin d → A → ℝ) :
    0 ≤ maskedIdeal (A := A) draws E w - maskedAccuracy draws E w f ∧
    maskedIdeal (A := A) draws E w - maskedAccuracy draws E w f ≤ 2 * maskedExcess draws E w f := by
  rw [masked_accuracy_from_codes]
  unfold maskedIdeal maskedExcess maskedExpect
  simp only [← Finset.sum_sub_distrib,← mul_sub,← expect_sub,Finset.mul_sum]
  have hp (u : Library d A × MaskedObs P n r A) (i : Fin d) :
      0 ≤ (if i ∈ shareRecovered (E u.2.1) then 1 else chance A) -
        code (summary (E u.2.1) u.2.2 i) (argmax (f u.2 i)) ∧
      (if i ∈ shareRecovered (E u.2.1) then 1 else chance A) -
        code (summary (E u.2.1) u.2.2 i) (argmax (f u.2 i)) ≤
          2 * sqError (f u.2 i) (code (summary (E u.2.1) u.2.2 i)) := by
    have hh := masked_pointwise_regret (summary (E u.2.1) u.2.2 i) (f u.2 i)
    by_cases hi : i ∈ shareRecovered (E u.2.1) <;> simpa [summary,hi] using hh
  constructor
  · exact Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (expect_nonneg _ _ fun u => (hp u i).1)
  · apply Finset.sum_le_sum
    intro i _
    calc
      _ ≤ w i * expect (hyperedgeJoint draws E) (fun u =>
          2 * sqError (f u.2 i) (code (summary (E u.2.1) u.2.2 i))) :=
        mul_le_mul_of_nonneg_left (expect_mono _ fun u => (hp u i).2) (hw i)
      _ = _ := by rw [expect_scale]; ring

omit [DecidableEq A] in
theorem masked_ideal_eq_publicCurve [Fintype S] (draws : Law (Fin n → S))
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (w : Fin d → ℝ)
    (ht : ∑ i, w i = 1) :
    maskedIdeal (A := A) draws (fun s j => expose (s j)) w =
      publicCurve draws expose (chance A) w 0 := by
  have h := masked_ideal_plus_floor (A := A) draws (fun s j => expose (s j)) w ht
  rw [masked_brier_bayes_risk_exact draws expose w ht] at h
  linarith

/-- Realized predictors see only the exposed transcript. A deterministic
representation and its predictor can be composed to obtain either f below. -/
theorem masked_order_predictive_loss_certificate [Fintype S]
    (draw₁ draw₂ : Law (Fin n → S))
    (exp₁ exp₂ : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1)
    (f₁ f₂ : MaskedObs (Fin n → S) n r A → Fin d → A → ℝ) :
    let E₁ := fun s j => exp₁ (s j)
    let E₂ := fun s j => exp₂ (s j)
    let G := publicCurve draw₁ exp₁ (chance A) w 0 - publicCurve draw₂ exp₂ (chance A) w 0
    let e₁ := maskedRisk draw₁ E₁ w f₁ - maskedFloor (A := A) draw₁ E₁ w
    let e₂ := maskedRisk draw₂ E₂ w f₂ - maskedFloor (A := A) draw₂ E₂ w
    let actual := maskedAccuracy draw₁ E₁ w f₁ - maskedAccuracy draw₂ E₂ w f₂
    G - 2 * e₁ ≤ actual ∧ actual ≤ G + 2 * e₂ := by
  dsimp only
  rw [masked_brier_excess_identity,masked_brier_excess_identity,
    add_sub_cancel_left,add_sub_cancel_left]
  have h₁ := masked_argmax_regret_le_twice_excess draw₁ (fun s j => exp₁ (s j)) w hw f₁
  have h₂ := masked_argmax_regret_le_twice_excess draw₂ (fun s j => exp₂ (s j)) w hw f₂
  rw [masked_ideal_eq_publicCurve draw₁ exp₁ w ht] at h₁
  rw [masked_ideal_eq_publicCurve draw₂ exp₂ w ht] at h₂
  exact one_sided_pairwise_margin_certificate h₁ h₂

theorem masked_linear_coefficient_sharp :
    ∃ (y : Bool) (f : Bool → ℝ), argmax f ≠ y ∧
      sqError f (oneHot y) = 1/2 ∧ 1 - oneHot y (argmax f) = 1 := by
  let f : Bool → ℝ := fun _ => 1/2
  let y := !(argmax f)
  have hn : argmax f ≠ y := by
    dsimp only [y]
    cases argmax f <;> decide
  refine ⟨y,f,hn,?_,?_⟩
  · cases y <;> norm_num [sqError,Fintype.sum_bool,f,oneHot]
  · simp [oneHot,hn.symm]


end
end RSE.Representation
