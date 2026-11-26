import RSE.Representation.ApproximateDecision

open scoped BigOperators

namespace RSE.Representation
open Advanced
noncomputable section

variable {X T Z : Type*} [Fintype X] [Fintype T] [Fintype Z] [Nonempty X]

omit [Nonempty X] in
private theorem left_weight_pos {p : Law (X × T)} {x : X} {t : T}
    (h : 0 < p.weight (x,t)) : 0 < (leftMarginal p).weight x :=
  h.trans_le (Finset.single_le_sum (fun s _ => p.nonnegative (x,s)) (Finset.mem_univ t))

omit [Nonempty X] in
private theorem right_weight_pos {p : Law (X × T)} {x : X} {t : T}
    (h : 0 < p.weight (x,t)) : 0 < (rightMarginal p).weight t :=
  h.trans_le (Finset.single_le_sum (fun y _ => p.nonnegative (y,t)) (Finset.mem_univ x))

/-- The finite joint-density definition is an expected posterior-to-prior log gain.
Zero-mass pairs contribute zero for any choice of posterior on a null fiber. -/
theorem fullTranscriptMI_eq_expected_log_gain (p : Law (X × T)) :
    fullTranscriptMI p = expect p (fun xt =>
      Real.log ((posterior p xt.2).weight xt.1) - Real.log ((leftMarginal p).weight xt.1)) := by
  unfold fullTranscriptMI expect
  apply Finset.sum_congr rfl
  rintro ⟨x,t⟩ _
  rcases (p.nonnegative (x,t)).eq_or_lt with h | h
  · simp [← h, klTerm]
  · have ht := right_weight_pos h
    have hx := left_weight_pos h
    have hpost : 0 < (posterior p t).weight x := by
      by_contra! hn
      have hm := mul_nonpos_of_nonneg_of_nonpos ht.le hn
      rw [posterior_factor] at hm
      exact (not_lt_of_ge hm) h
    change klTerm (p.weight (x,t)) ((leftMarginal p).weight x * (rightMarginal p).weight t) = _
    rw [klTerm]
    congr 1
    have ratio : p.weight (x,t) / ((leftMarginal p).weight x * (rightMarginal p).weight t) =
        (posterior p t).weight x / (leftMarginal p).weight x := by
      rw [← posterior_factor p x t, mul_comm ((leftMarginal p).weight x),
        mul_div_mul_left _ _ ht.ne']
    rw [ratio, Real.log_div hpost.ne' hx.ne']

omit [Nonempty X] in
private theorem representation_marginal_weight (J : Law ((X × T) × Z)) (x : X) (z : Z) :
    (representationMarginal J).weight (x,z) = ∑ t, J.weight ((x,t),z) := by
  classical
  simp only [representationMarginal, mapLaw_weight, Fintype.sum_prod_type,
    Prod.mk.injEq, ite_and, Finset.sum_ite_irrel, Finset.sum_const_zero]
  rw [Finset.sum_comm]
  simp

omit [Nonempty X] in
private theorem transcript_marginal_weight (J : Law ((X × T) × Z)) (xt : X × T) :
    (transcriptMarginal J).weight xt = ∑ z, J.weight (xt,z) := by
  classical
  unfold transcriptMarginal
  rw [mapLaw_weight, Fintype.sum_prod_type, Finset.sum_comm]
  simp [Finset.sum_ite_eq', eq_comm]

omit [Nonempty X] in
private theorem representation_right_marginal (J : Law ((X × T) × Z)) :
    rightMarginal (representationMarginal J) = rightMarginal J := by
  apply law_ext
  intro z
  change ∑ x, (representationMarginal J).weight (x,z) = ∑ xt, J.weight (xt,z)
  simp only [representation_marginal_weight, Fintype.sum_prod_type]

omit [Nonempty X] in
private theorem representation_left_marginal (J : Law ((X × T) × Z)) :
    leftMarginal (representationMarginal J) = leftMarginal (transcriptMarginal J) := by
  apply law_ext
  intro x
  change ∑ z, (representationMarginal J).weight (x,z) =
    ∑ t, (transcriptMarginal J).weight (x,t)
  simp only [representation_marginal_weight, transcript_marginal_weight]
  exact Finset.sum_comm

private theorem posterior_left_eq [Nonempty (X × T)] (J : Law ((X × T) × Z)) (z : Z)
    (hz : 0 < (rightMarginal J).weight z) :
    leftMarginal (posterior J z) = posterior (representationMarginal J) z := by
  apply law_ext
  intro x
  apply mul_left_cancel₀ hz.ne'
  change (rightMarginal J).weight z * (∑ t, (posterior J z).weight (x,t)) =
    (rightMarginal J).weight z * (posterior (representationMarginal J) z).weight x
  rw [Finset.mul_sum]
  simp_rw [posterior_factor]
  rw [← representation_marginal_weight J x z]
  have he := posterior_factor (representationMarginal J) x z
  rw [representation_right_marginal] at he
  exact he.symm

/-- Conditioning also on a generated representation leaves the transcript
posterior unchanged whenever the transcript-representation pair has mass. -/
theorem markov_posterior_on_support [Nonempty (X × T)] (p : Law (X × T)) (E : T → Law Z)
    (t : T) (z : Z) (ht : 0 < (rightMarginal (posterior (represent p E) z)).weight t)
    (hz : 0 < (rightMarginal (represent p E)).weight z) :
    posterior (posterior (represent p E) z) t = posterior p t := by
  let J := represent p E
  let row := posterior J z
  have hmass : (rightMarginal J).weight z * (rightMarginal row).weight t =
      (rightMarginal p).weight t * (E t).weight z := by
    change (rightMarginal J).weight z * (∑ x, (posterior J z).weight (x,t)) =
      (∑ x, p.weight (x,t)) * (E t).weight z
    rw [Finset.mul_sum, Finset.sum_mul]
    simp only [posterior_factor, J, representation_channel_markov]
  apply law_ext
  intro x
  apply mul_left_cancel₀ ht.ne'
  rw [posterior_factor]
  apply mul_left_cancel₀ hz.ne'
  change (rightMarginal J).weight z * (row.weight (x,t)) =
    (rightMarginal J).weight z * ((rightMarginal row).weight t * (posterior p t).weight x)
  rw [← mul_assoc, hmass]
  change (rightMarginal J).weight z * (posterior J z).weight (x,t) = _
  rw [posterior_factor, show J = represent p E from rfl, representation_channel_markov]
  rw [← posterior_factor p x t]
  ring

/-- The conditional KL on the actual Markov experiment is the mutual
information lost by the representation channel, in nats. -/
theorem conditional_information_eq_mutual_information_difference [Nonempty (X × T)]
    (p : Law (X × T)) (E : T → Law Z) :
    conditionalInformation (represent p E) =
      fullTranscriptMI p - fullTranscriptMI (representationMarginal (represent p E)) := by
  let J := represent p E
  let Q := representationMarginal J
  let transcriptGain (xt : X × T) :=
    Real.log ((posterior p xt.2).weight xt.1) - Real.log ((leftMarginal p).weight xt.1)
  let representationGain (xz : X × Z) :=
    Real.log ((posterior Q xz.2).weight xz.1) - Real.log ((leftMarginal Q).weight xz.1)
  have hprior : leftMarginal Q = leftMarginal p := by
    rw [show Q = representationMarginal (represent p E) from rfl,
      representation_left_marginal, transcriptMarginal_represent]
  have hT : fullTranscriptMI p = expect J (fun u => transcriptGain u.1) := by
    calc
      _ = expect p transcriptGain := fullTranscriptMI_eq_expected_log_gain p
      _ = expect (transcriptMarginal J) transcriptGain := by rw [show transcriptMarginal J = p from
        transcriptMarginal_represent p E]
      _ = _ := expect_mapLaw J _ transcriptGain
  have hZ : fullTranscriptMI Q = expect J (fun u => representationGain (u.1.1,u.2)) :=
    (fullTranscriptMI_eq_expected_log_gain Q).trans (expect_mapLaw J _ representationGain)
  change conditionalInformation J = fullTranscriptMI p - fullTranscriptMI Q
  rw [hT, hZ, ← expect_sub]
  calc
    _ = expect J (fun u =>
        Real.log ((posterior (posterior J u.2) u.1.2).weight u.1.1) -
          Real.log ((leftMarginal (posterior J u.2)).weight u.1.1)) := by
        conv_rhs =>
          arg 1
          rw [← jointOf_posterior J]
        simp only [conditionalInformation, fullTranscriptMI_eq_expected_log_gain, expect_jointOf]
    _ = _ := by
      apply expect_ext
      rintro ⟨⟨x,t⟩,z⟩ h
      have hz := right_weight_pos h
      have hrow : 0 < (posterior J z).weight (x,t) := by
        rw [← posterior_factor] at h
        exact pos_of_mul_pos_right h hz.le
      have ht := right_weight_pos hrow
      change Real.log ((posterior (posterior J z) t).weight x) -
        Real.log ((leftMarginal (posterior J z)).weight x) = _
      rw [markov_posterior_on_support p E t z ht hz, posterior_left_eq J z hz]
      simp only [transcriptGain, representationGain, ← hprior]
      ring

theorem adaptive_value_gap_le_mutual_information_drop {D : Type*} [Fintype D] [Nonempty D]
    [Nonempty (X × T)] (p : Law (X × T)) (E : T → Law Z) (r : X → D → ℝ)
    (hr : ∀ x a, 0 ≤ r x a ∧ r x a ≤ 1) :
    value p r - value (representationMarginal (represent p E)) r ≤
      Real.sqrt ((fullTranscriptMI p - fullTranscriptMI (representationMarginal (represent p E))) / 2) := by
  rw [← conditional_information_eq_mutual_information_difference]
  exact conditional_information_gap_bound p E r hr

end
end RSE.Representation
