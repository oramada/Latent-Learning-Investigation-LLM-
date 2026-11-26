import RSE.Advanced.DecisionProblem
import RSE.DelayedTransfer
import Mathlib.Data.Fintype.Card

open scoped BigOperators

namespace RSE.Advanced

open Latent

abbrev Exposure (n d : Nat) := Fin n → Fin d → Bool × Bool
abbrev Masks (n d : Nat) (A : Type*) := Fin n → Library d A
abbrev MaskedValues (n d : Nat) (A : Type*) := Fin n → Fin d → Option A × Option A

def observed [Add A] (E : Exposure n d) (θ : Library d A)
    (x : Masks n d A) : MaskedValues n d A :=
  fun j i => (if (E j i).1 then some (x j i) else none,
    if (E j i).2 then some (x j i + θ i) else none)

def revealed (E : Exposure n d) : Finset (Fin d) :=
  Finset.univ.filter fun i => ∃ j, (E j i).1 = true ∧ (E j i).2 = true

theorem mem_revealed (E : Exposure n d) (i : Fin d) :
    i ∈ revealed E ↔ ∃ j, (E j i).1 = true ∧ (E j i).2 = true := by simp [revealed]

def Compatible (S : Finset (Fin d)) (θ φ : Library d A) : Prop :=
  ∀ i ∈ S, θ i = φ i

instance [DecidableEq A] (S : Finset (Fin d)) (θ φ : Library d A) :
    Decidable (Compatible S θ φ) := by unfold Compatible; infer_instance

theorem equal_observations_compatible [AddGroup A] (E : Exposure n d)
    (θ φ : Library d A) (x y : Masks n d A) (h : observed E θ x = observed E φ y) :
    Compatible (revealed E) θ φ := by
  intro i hi
  obtain ⟨j, hm, ho⟩ := (mem_revealed E i).mp hi
  have he := congrFun (congrFun h j) i
  have h₁ : x j i = y j i := by simpa [observed, hm] using congrArg Prod.fst he
  have h₂ : x j i + θ i = y j i + φ i := by
    simpa [observed, ho] using congrArg Prod.snd he
  rw [h₁] at h₂
  exact add_left_cancel h₂

def reindexMasks [AddCommGroup A] (E : Exposure n d) (θ φ : Library d A) :
    Masks n d A ≃ Masks n d A :=
  Equiv.piCongrRight fun j => Equiv.piCongrRight fun i =>
    if (E j i).2 && !(E j i).1 then Equiv.addRight (θ i - φ i) else Equiv.refl A

theorem observed_reindex [AddCommGroup A] (E : Exposure n d)
    (θ φ : Library d A) (h : Compatible (revealed E) θ φ) (x : Masks n d A) :
    observed E θ x = observed E φ (reindexMasks E θ φ x) := by
  funext j i
  by_cases hm : (E j i).1 = true <;> by_cases ho : (E j i).2 = true
  · have he := h i ((mem_revealed E i).mpr ⟨j, hm, ho⟩)
    simp [observed, reindexMasks, hm, ho, he]
  · simp [observed, reindexMasks, hm, ho]
  · simp [observed, reindexMasks, hm, ho]
    abel
  · simp [observed, reindexMasks, hm, ho]

noncomputable section

def likelihood [Add A] [Fintype A] [DecidableEq A] (E : Exposure n d)
    (θ : Library d A) (t : MaskedValues n d A) : ℝ :=
  probability (Masks n d A) (fun x => observed E θ x = t)

theorem masked_transcript_likelihood [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (θ base : Library d A) (x : Masks n d A) :
    likelihood E θ (observed E base x) =
      if Compatible (revealed E) θ base then likelihood E base (observed E base x) else 0 := by
  classical
  by_cases hc : Compatible (revealed E) θ base
  · rw [if_pos hc]
    unfold likelihood probability
    rw [← mean_equiv (reindexMasks E θ base) (fun y => bit (observed E base y = observed E base x))]
    apply mean_congr
    intro y
    apply bit_congr
    change observed E θ y = observed E base x ↔ _
    rw [observed_reindex E θ base hc y]
  · rw [if_neg hc]
    unfold likelihood probability
    trans mean (Masks n d A) (fun _ => 0)
    · apply mean_congr
      exact fun y => if_neg (fun h => hc (equal_observations_compatible E θ base y x h))
    · exact mean_const _ _

theorem realized_likelihood_positive [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (θ : Library d A) (x : Masks n d A) :
    0 < likelihood E θ (observed E θ x) := by
  unfold likelihood probability
  rw [mean_bit_count]
  apply div_pos _ (card_pos_real _)
  have h : 0 < (Finset.univ.filter (fun y => observed E θ y = observed E θ x)).card :=
    Finset.card_pos.mpr ⟨x, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩⟩
  exact_mod_cast h

-- Explicit product coordinates for the posterior fiber.
def unknown_coordinates_uniform (S : Finset (Fin d)) (base : Library d A) :
    {θ : Library d A // Compatible S θ base} ≃ ({i : Fin d // i ∉ S} → A) where
  toFun := fun θ i => θ.val i.val
  invFun := fun x => ⟨fun i => if h : i ∉ S then x ⟨i,h⟩ else base i,
    by intro i hi; simp [hi]⟩
  left_inv := by
    intro θ
    apply Subtype.ext
    funext i
    by_cases hi : i ∈ S
    · simpa only [dif_neg (not_not_intro hi)] using (θ.property i hi).symm
    · simp [hi]
  right_inv := by
    intro x
    funext i
    simp [i.property]

theorem masked_posterior_factorization [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (base : Library d A) (x : Masks n d A) (θ : Library d A) :
    (if Compatible (revealed E) θ base then (1 : ℝ) else 0) =
      likelihood E θ (observed E base x) / likelihood E base (observed E base x) := by
  classical
  rw [masked_transcript_likelihood]
  split
  · exact (div_self (realized_likelihood_positive E base x).ne').symm
  · exact (zero_div _).symm

theorem posterior_support_count [Fintype A] [DecidableEq A]
    (S : Finset (Fin d)) (base : Library d A) :
    (Finset.univ.filter (fun θ => Compatible S θ base)).card =
      Fintype.card A ^ (d-S.card) := by
  classical
  let f := Finset.univ.filter (fun θ => Compatible S θ base)
  let e : {θ // θ ∈ f} ≃ ({i : Fin d // i ∉ S} → A) :=
    (Equiv.setCongr (show {θ | θ ∈ f} = {θ | Compatible S θ base} by ext; simp [f])).trans
      (unknown_coordinates_uniform S base)
  have h := Fintype.card_congr e
  change Fintype.card {θ // θ ∈ f} = _ at h
  rw [Fintype.card_coe, Fintype.card_fun] at h
  have hsub : Fintype.card {i : Fin d // i ∉ S} = d-S.card := by
    rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_coe]
  rw [hsub] at h
  exact h

def posteriorMass [Add A] [Fintype A] [DecidableEq A] (E : Exposure n d)
    (t : MaskedValues n d A) (θ : Library d A) : ℝ :=
  likelihood E θ t / ∑ φ, likelihood E φ t

theorem masked_posterior_normalized [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (base θ : Library d A) (mask : Masks n d A) :
    posteriorMass E (observed E base mask) θ =
      if Compatible (revealed E) θ base then
        1 / (Fintype.card A : ℝ)^(d-(revealed E).card) else 0 := by
  classical
  let m := likelihood E base (observed E base mask)
  have hm := (realized_likelihood_positive E base mask).ne'
  have hs : (∑ φ, likelihood E φ (observed E base mask)) =
      (Fintype.card A : ℝ)^(d-(revealed E).card)*m := by
    calc
      _ = ∑ φ, if Compatible (revealed E) φ base then m else 0 := by
        apply Finset.sum_congr rfl
        intro φ _
        exact masked_transcript_likelihood E φ base mask
      _ = _ := by
        rw [← Finset.sum_filter]
        simp only [Finset.sum_const,nsmul_eq_mul,posterior_support_count,Nat.cast_pow]
  unfold posteriorMass
  rw [hs,masked_transcript_likelihood]
  split
  · have hcount : (Fintype.card A : ℝ) ≠ 0 := (card_pos_real A).ne'
    change m / ((Fintype.card A : ℝ)^(d-(revealed E).card)*m) = _
    field_simp [hm,hcount]
    ring
  · exact zero_div _

theorem masked_posterior_surprisal [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (base : Library d A) (mask : Masks n d A) :
    -Real.log (posteriorMass E (observed E base mask) base) =
      (↑(d-(revealed E).card) : ℝ) * Real.log (Fintype.card A) := by
  rw [masked_posterior_normalized, if_pos (by intro i hi; rfl)]
  simp [Real.log_div, (card_pos_real A).ne', Real.log_pow]

-- Mutual information is the expected log-posterior minus log-prior.
-- The exposure draw is public and independent of the hidden library.
def maskedAccessInformation [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype Public]
    (law : Law Public) (exposure : Public → Exposure n d) : ℝ :=
  expect law (fun publicDraw => mean (Library d A) (fun θ => mean (Masks n d A) (fun x =>
    (d : ℝ) * Real.log (Fintype.card A) +
      Real.log (posteriorMass (exposure publicDraw) (observed (exposure publicDraw) θ x) θ))))

theorem masked_access_information_exact [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype Public]
    (law : Law Public) (exposure : Public → Exposure n d) :
    maskedAccessInformation (A := A) law exposure =
      expect law (fun p => ((revealed (exposure p)).card : ℝ)) * Real.log (Fintype.card A) := by
  unfold maskedAccessInformation
  rw [← show expect law (fun p => ((revealed (exposure p)).card : ℝ) * Real.log (Fintype.card A)) =
      expect law (fun p => ((revealed (exposure p)).card : ℝ)) * Real.log (Fintype.card A) by
    simp only [expect,← mul_assoc,Finset.sum_mul]]
  congr 1
  funext p
  have hs : (revealed (exposure p)).card ≤ d := by
    simpa using Finset.card_le_univ (revealed (exposure p))
  have h (θ : Library d A) (x : Masks n d A) :
      (d : ℝ) * Real.log (Fintype.card A) +
        Real.log (posteriorMass (exposure p) (observed (exposure p) θ x) θ) =
      ((revealed (exposure p)).card : ℝ) * Real.log (Fintype.card A) := by
    have he := masked_posterior_surprisal (exposure p) θ x
    rw [Nat.cast_sub hs] at he
    linarith
  simp_rw [h,mean_const]

end
end RSE.Advanced
