import RSE.Representation.Sufficiency
import RSE.Predictive.PublicExposure

namespace RSE.Representation
open Advanced
noncomputable section
attribute [local instance] Classical.propDecidable

universe u
variable {X T Z Q A O : Type u} [Fintype X] [Fintype T] [Fintype Z]
  [Fintype Q] [Fintype A] [Fintype O] [Nonempty X] [Nonempty T] [Nonempty A]

/-- A finite strategy is a tree of legal exact queries. Its leaf sees the
future test query, so the same value model covers every adaptive budget. -/
theorem posterior_sufficiency_preserves_adaptive_value {U : Type*} (p : Problem X U Q A O)
    (J : Law (X × T)) (E : T → Law Z) (hs : Sufficient (represent J E))
    (task : U) (k : Nat) :
    letI : Nonempty (Strategy Q A O k) := ⟨stop Q O k⟩
    value J (fun x (s : Strategy Q A O k) => reward p x task s) =
      value (representationMarginal (represent J E)) (fun x (s : Strategy Q A O k) => reward p x task s) := by
  letI : Nonempty (Strategy Q A O k) := ⟨stop Q O k⟩
  exact posterior_sufficiency_preserves_all_decisions J E hs _ (fun x s => reward_bounds p x task s)

/-- Finite-world TV and information bounds for legal adaptive oracle strategies. -/
theorem adaptive_oracle_value_gap {U : Type*} (p : Problem X U Q A O)
    (J : Law (X × T)) (E : T → Law Z) (task : U) (k : ℕ) :
    letI : Nonempty (Strategy Q A O k) := ⟨stop Q O k⟩
    let r := fun x (s : Strategy Q A O k) => reward p x task s
    let gap := value J r - value (representationMarginal (represent J E)) r
    0 ≤ gap ∧ gap ≤ posteriorDistortion (represent J E) ∧
      gap ≤ Real.sqrt (conditionalInformation (represent J E) / 2) := by
  letI : Nonempty (Strategy Q A O k) := ⟨stop Q O k⟩
  have h := adaptive_value_gap_le_posterior_tv J E
    (fun x (s : Strategy Q A O k) => reward p x task s) (fun x s => reward_bounds p x task s)
  exact ⟨h.1, h.2, h.2.trans (conditional_information_distortion_bound _)⟩

theorem simulate_summary_with_decoder {Ω S D : Type*} [Fintype Ω] (law : Law Ω)
    (truth decoded : Ω → S) (policy : S → D) (score : Ω → D → ℝ)
    (h : ∀ x a, 0 ≤ score x a ∧ score x a ≤ 1) :
    expect law (fun x => score x (policy (truth x))) -
      expect law (fun x => score x (policy (decoded x))) ≤
      expect law (fun x => bit (decoded x ≠ truth x)) := by
  rw [← expect_sub]
  apply expect_mono
  intro x
  by_cases he : decoded x = truth x
  · simp [he,bit]
  · unfold bit
    split
    · linarith [(h x (policy (truth x))).2,(h x (policy (decoded x))).1]
    · rename_i hm
      exact (hm he).elim

variable {S D : Type*} [Fintype S] [Fintype D] [Nonempty D]

def summaryMarginal (J : Law ((X × T) × Z)) (summary : T → S) : Law (X × S) :=
  mapLaw J (fun v => (v.1.1,summary v.1.2))

omit [Nonempty X] [Nonempty T] in
/-- The returned policy explicitly runs the optimal summary strategy on the
decoded state. Nothing requires the decoder to recover raw transcripts. -/
theorem summary_decoder_adaptive_transfer_bound (J : Law ((X × T) × Z))
    (summary : T → S) (decoder : Z → S)
    (r : X → D → ℝ) (hr : ∀ x a, 0 ≤ r x a ∧ r x a ≤ 1)
    (suff : value (summaryMarginal J summary) r = value (transcriptMarginal J) r) :
    value (transcriptMarginal J) r -
      decisionScore (representationMarginal J) r (bestDecision (summaryMarginal J summary) r ∘ decoder) ≤
      expect J (fun v => bit (decoder v.2 ≠ summary v.1.2)) := by
  rw [← suff]
  simpa [value, decisionScore, summaryMarginal, representationMarginal, Function.comp_def] using
    simulate_summary_with_decoder J (fun v => summary v.1.2) (fun v => decoder v.2)
      (bestDecision (summaryMarginal J summary) r) (fun v => r v.1.1) (fun v => hr v.1.1)

omit [Nonempty T] in
theorem summary_recovery_preserves_value (J : Law (X × T)) (E : T → Law Z)
    (summary : T → S) (decoder : Z → S) (r : X → D → ℝ)
    (hr : ∀ x a, 0 ≤ r x a ∧ r x a ≤ 1)
    (suff : value (summaryMarginal (represent J E) summary) r = value J r)
    (decode : expect (represent J E) (fun v => bit (decoder v.2 ≠ summary v.1.2)) = 0) :
    value (representationMarginal (represent J E)) r = value J r := by
  have h := summary_decoder_adaptive_transfer_bound (represent J E) summary decoder r hr
    (suff.trans (congrArg (fun J => value J r) (transcriptMarginal_represent J E).symm))
  rw [transcriptMarginal_represent, decode] at h
  refine le_antisymm (representation_value_le_transcript_value J E r) ?_
  exact (sub_nonpos.mp h).trans ((finite_decision_value_attained _ _).2 _)

end
end RSE.Representation
