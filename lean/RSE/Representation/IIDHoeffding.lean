import RSE.Representation.PrimitiveComposition
import RSE.Predictive.PublicExposure
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

open scoped BigOperators

namespace RSE.Representation
open Advanced Predictive
noncomputable section

/-- The centered Bernoulli exponential moment controls the moment of any
random variable in [0,1]. Its log has second derivative at most 1/4. -/
private theorem bernoulli_centered_moment_le (p t : ℝ)
    (hp : 0 ≤ p) (hp' : p ≤ 1) (ht : 0 ≤ t) :
    Real.exp (-(t*p)) * ((1-p) + p*Real.exp t) ≤ Real.exp (t^2/8) := by
  let m (x : ℝ) := (1-p) + p*Real.exp x
  let r (x : ℝ) := p*Real.exp x / m x
  let gap (x : ℝ) := x^2/8 + p*x - Real.log (m x)
  let slope (x : ℝ) := x/4 + p - r x
  have hm (x : ℝ) : 0 < m x := by
    rcases hp.eq_or_lt with hzero | hpos
    · simp [m, ← hzero]
    · exact add_pos_of_nonneg_of_pos (sub_nonneg.mpr hp') (mul_pos hpos (Real.exp_pos x))
  have hn (x : ℝ) : HasDerivAt (fun v => p*Real.exp v) (p*Real.exp x) x :=
    (Real.hasDerivAt_exp x).const_mul p
  have hm' (x : ℝ) : HasDerivAt m (p*Real.exp x) x := (hn x).const_add (1-p)
  have hr' (x : ℝ) : HasDerivAt r (r x - (r x)^2) x := by
    convert (hn x).div (hm' x) (hm x).ne' using 1
    dsimp only [r]
    field_simp [(hm x).ne']
    ring
  have hgap (x : ℝ) : HasDerivAt gap (slope x) x := by
    have hg := (((hasDerivAt_id x).pow 2).div_const 8).add
      ((hasDerivAt_id x).const_mul p)
    convert hg.sub ((Real.hasDerivAt_log (hm x).ne').comp x (hm' x)) using 1
    dsimp only [slope, r, id]
    ring
  have hslope (x : ℝ) : HasDerivAt slope (1/4 - (r x - (r x)^2)) x :=
    (((hasDerivAt_id x).div_const 4).add_const p).sub (hr' x)
  have hmon : Monotone slope :=
    monotone_of_deriv_nonneg (fun x => (hslope x).differentiableAt) (fun x => by
      rw [(hslope x).deriv]
      nlinarith [sq_nonneg (r x - 1/2)])
  have hs0 : slope 0 = 0 := by simp [slope, r, m]
  have hnonneg : ∀ x ∈ Set.Ici (0:ℝ), 0 ≤ deriv gap x := by
    intro x hx
    rw [(hgap x).deriv, ← hs0]
    exact hmon hx
  have hmonGap : MonotoneOn gap (Set.Ici 0) :=
    monotoneOn_of_deriv_nonneg (convex_Ici _) (fun x _ => (hgap x).continuousAt.continuousWithinAt)
      (fun x _ => (hgap x).differentiableAt.differentiableWithinAt)
      (fun x hx => hnonneg x (interior_subset hx))
  have h0 : gap 0 = 0 := by simp [gap, m]
  have hle := hmonGap (Set.mem_Ici.mpr (le_refl (0:ℝ))) (Set.mem_Ici.mpr ht) ht
  rw [h0] at hle
  have he : Real.log (m t) - t*p ≤ t^2/8 := by
    dsimp only [gap] at hle
    linarith
  rw [show (1-p) + p*Real.exp t = m t from rfl, ← Real.exp_log (hm t), ← Real.exp_add]
  exact Real.exp_le_exp.mpr (by linarith)

variable {Ω : Type*} [Fintype Ω]

private theorem unit_centered_moment_le (p : Law Ω) (f : Ω → ℝ) (t : ℝ)
    (hf : ∀ x, 0 ≤ f x ∧ f x ≤ 1) (ht : 0 ≤ t) :
    expect p (fun x => Real.exp (t*(f x - expect p f))) ≤ Real.exp (t^2/8) := by
  let μ := expect p f
  have hμ₀ : 0 ≤ μ := (expect_const p 0).symm.le.trans (expect_mono p (fun x => (hf x).1))
  have hμ₁ : μ ≤ 1 := (expect_mono p (fun x => (hf x).2)).trans_eq (expect_const p 1)
  have chord (x : Ω) : Real.exp (t*f x) ≤ (1-f x) + f x*Real.exp t := by
    have h := convexOn_exp.2 (Set.mem_univ (0:ℝ)) (Set.mem_univ t)
      (sub_nonneg.mpr (hf x).2) (hf x).1 (sub_add_cancel 1 (f x))
    simpa [smul_eq_mul, mul_comm (f x) t] using h
  have hm : expect p (fun x => Real.exp (t*f x)) ≤ (1-μ) + μ*Real.exp t := by
    refine (expect_mono p chord).trans_eq ?_
    simp only [expect_add, expect_sub, expect_const, mul_comm _ (Real.exp t), expect_scale, μ]
  have factor (x : Ω) : Real.exp (t*(f x-μ)) = Real.exp (-(t*μ))*Real.exp (t*f x) := by
    rw [← Real.exp_add]
    congr 1
    ring
  calc
    _ = Real.exp (-(t*μ)) * expect p (fun x => Real.exp (t*f x)) := by
      simp only [factor, expect_scale, μ]
    _ ≤ Real.exp (-(t*μ)) * ((1-μ) + μ*Real.exp t) :=
      mul_le_mul_of_nonneg_left hm (Real.exp_pos _).le
    _ ≤ _ := bernoulli_centered_moment_le μ t hμ₀ hμ₁ ht

/-- Hoeffding's exponential-moment lemma, directly for the repository's finite law. -/
theorem bounded_centered_moment_le (p : Law Ω) (f : Ω → ℝ) (B t : ℝ)
    (hB : 0 < B) (hf : ∀ x, 0 ≤ f x ∧ f x ≤ B) (ht : 0 ≤ t) :
    expect p (fun x => Real.exp (t*(f x - expect p f))) ≤ Real.exp ((t*B)^2/8) := by
  have h := unit_centered_moment_le p (fun x => f x / B) (t*B)
    (fun x => ⟨div_nonneg (hf x).1 hB.le, (div_le_one hB).mpr (hf x).2⟩)
    (mul_nonneg ht hB.le)
  have mean_scaled : expect p (fun x => f x / B) = expect p f / B := by
    simp only [div_eq_mul_inv, mul_comm _ B⁻¹, expect_scale]
  rw [mean_scaled] at h
  have arg (x : Ω) : t*B*(f x/B - expect p f/B) = t*(f x-expect p f) := by
    field_simp [hB.ne']
    ring
  simpa only [arg] using h

/-- Probability of an event in a finite law, using a canonical classical indicator. -/
def finiteEventMass (p : Law Ω) (event : Ω → Prop) : ℝ :=
  expect p (fun x => @bit (event x) (Classical.propDecidable _))

theorem finiteEventMass_eq_mass (p : Law Ω) (event : Ω → Prop) :
    finiteEventMass p event = Information.mass p event := by
  classical
  simp [finiteEventMass, expect, Information.mass, bit, mul_ite]

theorem finiteEventMass_mono (p : Law Ω) {a b : Ω → Prop}
    (h : ∀ x, a x → b x) : finiteEventMass p a ≤ finiteEventMass p b := by
  classical
  apply expect_mono
  intro x
  by_cases ha : a x
  · simp [bit, ha, h x ha]
  · simp only [bit, ha, if_false]
    split <;> norm_num

/-- Arithmetic mean of the losses on an ordered sample of the given size. -/
def iidSampleMean {n : ℕ} (f : Ω → ℝ) (sample : Fin n → Ω) : ℝ :=
  (∑ i, f (sample i)) / n

private theorem iid_centered_sum_moment (p : Law Ω) (f : Ω → ℝ) (t : ℝ) (n : ℕ) :
    expect (iidExposure p n) (fun sample =>
      Real.exp (t * ∑ i, (f (sample i) - expect p f))) =
      (expect p (fun x => Real.exp (t * (f x - expect p f)))) ^ n := by
  induction n with
  | zero => simp [iidExposure]
  | succ n ih =>
    simp only [iidExposure, expect_bind, expect_point]
    simp_rw [Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ, mul_add, Real.exp_add]
    simp_rw [expect_scale, ih, mul_comm _ (_ ^ n), expect_scale, pow_succ]

omit [Fintype Ω] in
private theorem iidSampleMean_centered {n : ℕ} (hn : 0 < n) (f : Ω → ℝ)
    (m : ℝ) (sample : Fin n → Ω) :
    iidSampleMean f sample - m = (∑ i, (f (sample i) - m)) / n := by
  have h : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp only [iidSampleMean, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- Upper tail for a finite IID sample and a loss bounded in [0,B]. -/
theorem iid_hoeffding_upper_tail (p : Law Ω) (f : Ω → ℝ) {n : ℕ} (hn : 0 < n)
    (B ε : ℝ) (hB : 0 < B) (hε : 0 < ε) (hf : ∀ x, 0 ≤ f x ∧ f x ≤ B) :
    finiteEventMass (iidExposure p n) (fun s => ε ≤ iidSampleMean f s - expect p f) ≤
      Real.exp (-2 * (n : ℝ) * ε^2 / B^2) := by
  let tilt : ℝ := 4*ε/B^2
  let threshold := Real.exp (tilt * ((n : ℝ) * ε))
  let tail (s : Fin n → Ω) := ε ≤ iidSampleMean f s - expect p f
  let S (s : Fin n → Ω) := ∑ i, (f (s i) - expect p f)
  have htilt : 0 ≤ tilt := by positivity
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hrow (s : Fin n → Ω) : threshold * @bit (tail s) (Classical.propDecidable _) ≤
      Real.exp (tilt * S s) := by
    by_cases h : tail s
    · have hsum : (n : ℝ)*ε ≤ S s := by
        have hh : ε ≤ iidSampleMean f s - expect p f := h
        rw [iidSampleMean_centered hn] at hh
        exact (mul_comm (n : ℝ) ε).trans_le ((le_div_iff₀ hn').mp hh)
      rw [show @bit (tail s) (Classical.propDecidable _) = 1 from if_pos h, mul_one]
      exact Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hsum htilt)
    · rw [show @bit (tail s) (Classical.propDecidable _) = 0 from if_neg h, mul_zero]
      exact (Real.exp_pos _).le
  have hmoment : expect (iidExposure p n) (fun s => Real.exp (tilt*S s)) ≤
      Real.exp ((n : ℝ) * ((tilt*B)^2/8)) := by
    rw [show (fun s => Real.exp (tilt*S s)) =
      (fun s => Real.exp (tilt * ∑ i, (f (s i) - expect p f))) from rfl, iid_centered_sum_moment]
    rw [Real.exp_nat_mul]
    apply pow_le_pow_left₀ _ (bounded_centered_moment_le p f B tilt hB hf htilt)
    exact Finset.sum_nonneg fun x _ => mul_nonneg (p.nonnegative x) (Real.exp_pos _).le
  have ht : 0 < threshold := Real.exp_pos _
  have htail : threshold * finiteEventMass (iidExposure p n) tail ≤
      Real.exp ((n : ℝ) * ((tilt*B)^2/8)) := by
    unfold finiteEventMass
    rw [← expect_scale]
    exact (expect_mono _ hrow).trans hmoment
  calc
    _ ≤ Real.exp ((n : ℝ) * ((tilt*B)^2/8)) / threshold :=
      (le_div_iff₀ ht).mpr (by simpa only [mul_comm] using htail)
    _ = _ := by
      rw [show threshold = Real.exp (tilt*((n : ℝ)*ε)) from rfl, ← Real.exp_sub]
      congr 1
      dsimp only [tilt]
      field_simp [hB.ne']
      ring

/-- Lower tail on the same IID law, obtained by reflecting the bounded loss. -/
theorem iid_hoeffding_lower_tail (p : Law Ω) (f : Ω → ℝ) {n : ℕ} (hn : 0 < n)
    (B ε : ℝ) (hB : 0 < B) (hε : 0 < ε) (hf : ∀ x, 0 ≤ f x ∧ f x ≤ B) :
    finiteEventMass (iidExposure p n) (fun s => ε ≤ expect p f - iidSampleMean f s) ≤
      Real.exp (-2 * (n : ℝ) * ε^2 / B^2) := by
  let g : Ω → ℝ := fun x => B - f x
  have hg : ∀ x, 0 ≤ g x ∧ g x ≤ B := fun x =>
    ⟨sub_nonneg.mpr (hf x).2, sub_le_self B (hf x).1⟩
  refine (finiteEventMass_mono _ (b := fun s => ε ≤ iidSampleMean g s - expect p g) ?_).trans
    (iid_hoeffding_upper_tail p g hn B ε hB hε hg)
  intro s hs
  have h : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have reflected : iidSampleMean g s = B - iidSampleMean f s := by
    simp only [g, iidSampleMean, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  rw [reflected, show expect p g = B - expect p f by simp [g, expect_sub, expect_const]]
  linarith

/-- Two-sided Hoeffding tail when the observations are sampled IID. -/
theorem iid_hoeffding_two_sided (p : Law Ω) (f : Ω → ℝ) {n : ℕ} (hn : 0 < n)
    (B ε : ℝ) (hB : 0 < B) (hε : 0 < ε) (hf : ∀ x, 0 ≤ f x ∧ f x ≤ B) :
    finiteEventMass (iidExposure p n) (fun s => ε ≤ |iidSampleMean f s - expect p f|) ≤
      min 1 (2 * Real.exp (-2 * (n : ℝ) * ε^2 / B^2)) := by
  classical
  let law := iidExposure p n
  let high (s : Fin n → Ω) := ε ≤ iidSampleMean f s - expect p f
  let low (s : Fin n → Ω) := ε ≤ expect p f - iidSampleMean f s
  apply le_min
  · exact (expect_mono _ fun s => @bit_le_one _ (Classical.propDecidable _)).trans_eq (expect_const _ 1)
  · have hrow (s : Fin n → Ω) :
        @bit (ε ≤ |iidSampleMean f s - expect p f|) (Classical.propDecidable _) ≤
          @bit (high s) (Classical.propDecidable _) + @bit (low s) (Classical.propDecidable _) := by
      rcases le_total (expect p f) (iidSampleMean f s) with hh | hh
      · rw [abs_of_nonneg (sub_nonneg.mpr hh)]
        exact le_add_of_nonneg_right (@bit_nonneg _ (Classical.propDecidable _))
      · rw [abs_of_nonpos (sub_nonpos.mpr hh), neg_sub]
        exact le_add_of_nonneg_left (@bit_nonneg _ (Classical.propDecidable _))
    calc
      _ ≤ finiteEventMass law high + finiteEventMass law low := by
        unfold finiteEventMass
        rw [← expect_add]
        exact expect_mono _ hrow
      _ ≤ _ := by
        have h := add_le_add (iid_hoeffding_upper_tail p f hn B ε hB hε hf)
          (iid_hoeffding_lower_tail p f hn B ε hB hε hf)
        simpa only [two_mul] using h


theorem finiteEventMass_complement (p : Law Ω) (event : Ω → Prop) :
    finiteEventMass p (fun x => ¬event x) = 1 - finiteEventMass p event := by
  unfold finiteEventMass
  rw [← expect_const p 1, ← expect_sub]
  apply congrArg (expect p)
  funext x
  by_cases h : event x <;> simp [bit, h]

/-- Uniform IID generalization bound over a fixed finite predictor class. -/
theorem finite_class_uniform_bound {H : Type*} [Fintype H]
    (p : Law Ω) (loss : H → Ω → ℝ) {n : ℕ} (hn : 0 < n)
    (B ε : ℝ) (hB : 0 < B) (hε : 0 < ε)
    (bounded : ∀ h x, 0 ≤ loss h x ∧ loss h x ≤ B) :
    finiteEventMass (iidExposure p n)
      (fun s => ∃ h, ε < |iidSampleMean (loss h) s - expect p (loss h)|) ≤
      min 1 (2 * (Fintype.card H : ℝ) * Real.exp (-2 * (n : ℝ) * ε^2 / B^2)) := by
  let law := iidExposure p n
  let bad (s : Fin n → Ω) (h : H) := ε < |iidSampleMean (loss h) s - expect p (loss h)|
  let family : Finset H := Finset.univ
  have prob_le (h : H) : finiteEventMass law (fun s => bad s h) ≤
      2 * Real.exp (-2 * (n : ℝ) * ε^2 / B^2) :=
    (finiteEventMass_mono law (fun _ hb => hb.le)).trans
      ((iid_hoeffding_two_sided p (loss h) hn B ε hB hε (bounded h)).trans (min_le_right _ _))
  have hUnion := bounded_union law family bad
  calc
    _ ≤ min 1 (∑ h ∈ family, finiteEventMass law (fun s => bad s h)) := by
      refine le_trans ?_ hUnion
      apply expect_mono
      intro s
      have equiv : (∃ h, bad s h) ↔ (∃ h ∈ family, bad s h) := by simp [family]
      exact (@bit_congr _ _ (Classical.propDecidable _)
        (@Finset.decidableExistsAndFinset H family (bad s) (fun _ => Classical.propDecidable _)) equiv).le
    _ ≤ _ := by
      apply min_le_min le_rfl
      calc
        _ ≤ ∑ _ ∈ family, 2 * Real.exp (-2 * (n : ℝ) * ε^2 / B^2) :=
          Finset.sum_le_sum (fun h _ => prob_le h)
        _ = _ := by
          simp [family, nsmul_eq_mul]
          ring

theorem finite_class_uniform_success {H : Type*} [Fintype H]
    (p : Law Ω) (loss : H → Ω → ℝ) {n : ℕ} (hn : 0 < n)
    (B ε : ℝ) (hB : 0 < B) (hε : 0 < ε)
    (bounded : ∀ h x, 0 ≤ loss h x ∧ loss h x ≤ B) :
    1 - min 1 (2 * (Fintype.card H : ℝ) * Real.exp (-2 * (n : ℝ) * ε^2 / B^2)) ≤
      finiteEventMass (iidExposure p n)
        (fun s => ∀ h, |iidSampleMean (loss h) s - expect p (loss h)| ≤ ε) := by
  let good (s : Fin n → Ω) := ∀ h, |iidSampleMean (loss h) s - expect p (loss h)| ≤ ε
  have h := finite_class_uniform_bound p loss hn B ε hB hε bounded
  have he := finiteEventMass_mono (iidExposure p n)
    (a := fun s => ¬ good s)
    (b := fun s => ∃ h, ε < |iidSampleMean (loss h) s - expect p (loss h)|) (by
      classical
      intro s hs
      simpa only [good, not_forall, not_le] using hs)
  rw [finiteEventMass_complement] at he
  change _ ≤ finiteEventMass (iidExposure p n) good
  linarith [he.trans h]

def iidConfidenceRadius (B α : ℝ) (n : ℕ) : ℝ :=
  B * Real.sqrt (Real.log (1/α) / (2 * (n : ℝ)))

/-- One-sided population upper confidence bound for a fixed bounded diagnostic. -/
theorem fixed_bounded_loss_upper_confidence (p : Law Ω) (f : Ω → ℝ) {n : ℕ} (hn : 0 < n)
    (B α : ℝ) (hB : 0 < B) (hα : 0 < α) (hα' : α < 1)
    (hf : ∀ x, 0 ≤ f x ∧ f x ≤ B) :
    1 - α ≤ finiteEventMass (iidExposure p n) (fun s =>
      expect p f ≤ min B (iidSampleMean f s + iidConfidenceRadius B α n)) := by
  let radius := iidConfidenceRadius B α n
  have hlog : 0 < Real.log (1/α) := Real.log_pos ((one_lt_div hα).mpr hα')
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hrad : 0 < radius := mul_pos hB (Real.sqrt_pos_of_pos (div_pos hlog (by positivity)))
  have hexp : Real.exp (-2 * (n : ℝ) * radius^2 / B^2) = α := by
    have exponent : -2 * (n : ℝ) * radius^2 / B^2 = -Real.log (1/α) := by
      dsimp only [radius, iidConfidenceRadius]
      rw [mul_pow, Real.sq_sqrt (div_nonneg hlog.le (by positivity))]
      field_simp [hB.ne', hn'.ne']
      ring
    rw [exponent, Real.exp_neg, Real.exp_log (one_div_pos.mpr hα)]
    simp [one_div]
  let good (s : Fin n → Ω) := expect p f ≤ min B (iidSampleMean f s + radius)
  have hPop : expect p f ≤ B := (expect_mono _ fun x => (hf x).2).trans_eq (expect_const _ _)
  have he := finiteEventMass_mono (iidExposure p n) (a := fun s => ¬ good s)
    (b := fun s => radius ≤ expect p f - iidSampleMean f s) (by
      intro s hs
      have hbad : iidSampleMean f s + radius < expect p f := by
        apply lt_of_not_ge
        intro hc
        exact hs (le_min hPop hc)
      linarith)
  have h := iid_hoeffding_lower_tail p f hn B radius hB hrad hf
  rw [hexp] at h
  rw [finiteEventMass_complement] at he
  change _ ≤ finiteEventMass (iidExposure p n) good
  linarith [he.trans h]

/-- For a fixed decoder, instantiate the upper confidence bound with its error indicator. -/
theorem fixed_decoder_error_upper_confidence (p : Law Ω) (error : Ω → Prop) {n : ℕ} (hn : 0 < n)
    (α : ℝ) (hα : 0 < α) (hα' : α < 1) :
    1 - α ≤ finiteEventMass (iidExposure p n) (fun s => finiteEventMass p error ≤
      min 1 (iidSampleMean (fun x => @bit (error x) (Classical.propDecidable _)) s +
        Real.sqrt (Real.log (1/α) / (2 * (n : ℝ))))) := by
  have h := fixed_bounded_loss_upper_confidence p
    (fun x => @bit (error x) (Classical.propDecidable _)) hn 1 α one_pos hα hα'
    (fun x => ⟨@bit_nonneg _ (Classical.propDecidable _), @bit_le_one _ (Classical.propDecidable _)⟩)
  simpa only [finiteEventMass, iidConfidenceRadius, one_mul] using h

end
end RSE.Representation
