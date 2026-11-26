import RSE.LatentWorld
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecificLimits.Basic

open scoped BigOperators

namespace RSE.Latent

noncomputable section

def maskShift [AddCommGroup A] (w : Nat) (s : Start d) (θ : Library d A) :
    Library d A ≃ Library d A :=
  Equiv.piCongrRight fun i =>
    if hit .dispersed w s i .output then Equiv.addRight (θ i) else Equiv.refl A

theorem dispersed_window_uniform [AddCommGroup A] (w : Nat) (s : Start d)
    (θ x : Library d A) :
    window .dispersed w s θ x = window .dispersed w s (fun _ => 0) (maskShift w s θ x) := by
  funext i
  by_cases hy : hit .dispersed w s i .output
  · have hx : ¬ hit .dispersed w s i .mask :=
      fun h => dispersed_no_pair w s i ⟨h, hy⟩
    simp [window, maskShift, Equiv.piCongrRight, hx, hy]
  · simp [window, maskShift, Equiv.piCongrRight, hy]

theorem dispersed_slice_uniform [AddCommGroup A] (w : Nat) (s : Start d)
    (θ x : Library d A) :
    slice .dispersed w s θ x = slice .dispersed w s (fun _ => 0) (maskShift w s θ x) :=
  slice_eq_of_window_eq .dispersed w s _ _ _ _ (dispersed_window_uniform w s θ x)

abbrev Transcript (n d : Nat) (A : Type*) :=
  Fin n → Start d × (Fin d → Option A × Option A)

def transcript [Add A] (arm : Arm) (w : Nat) (θ : Library d A)
    {n : Nat} (s : Fin n → Start d) (x : Fin n → Library d A) : Transcript n d A :=
  fun j => (s j, window arm w (s j) θ (x j))

-- Reindex the Cartesian product of fresh masks, separately for each document.
theorem dispersed_transcript_independent [AddCommGroup A] [Fintype A] [DecidableEq A]
    (w : Nat) (θ : Library d A) (s : Fin n → Start d)
    (f : Transcript n d A → ℝ) :
    mean (Fin n → Library d A) (fun x => f (transcript .dispersed w θ s x)) =
      mean (Fin n → Library d A) (fun x => f (transcript .dispersed w 0 s x)) := by
  let e : (Fin n → Library d A) ≃ (Fin n → Library d A) :=
    Equiv.piCongrRight fun j => maskShift w (s j) θ
  rw [← mean_equiv e (fun x => f (transcript .dispersed w 0 s x))]
  apply mean_congr
  intro x
  congr 1
  funext j
  exact Prod.ext rfl (dispersed_window_uniform w (s j) θ (x j))

-- This is posterior uniformity in an unnormalized form, valid even
-- for zero-probability events. Division gives the conditional law on support.
theorem dispersed_posterior_uniform [AddCommGroup A] [Fintype A] [DecidableEq A]
    (w : Nat) (s : Fin n → Start d)
    (f : Transcript n d A → ℝ) (g : Library d A → ℝ) :
    mean (Library d A) (fun θ => mean (Fin n → Library d A)
      (fun x => g θ * f (transcript .dispersed w θ s x))) =
      mean (Library d A) g *
        mean (Fin n → Library d A) (fun x => f (transcript .dispersed w 0 s x)) := by
  simp_rw [mean_const_mul, dispersed_transcript_independent]
  exact mean_mul_const _ _

def pairHit (w : Nat) (s : Start d) (i : Fin d) : Prop :=
  hit .local w s i .mask ∧ hit .local w s i .output

instance (w : Nat) (s : Start d) (i : Fin d) : Decidable (pairHit w s i) := by
  unfold pairHit; infer_instance

theorem pairHit_iff (w : Nat) (s : Start d) (i : Fin d) :
    pairHit w s i ↔ 2*i.val + 2 - w ≤ s.val ∧ s.val ≤ 2*i.val := by
  simp only [pairHit, hit, position]
  omega

def pHit (w : Nat) (i : Fin d) : ℝ := probability (Start d) (fun s => pairHit w s i)

theorem pHit_count (w : Nat) (i : Fin d) :
    pHit w i = ((Finset.univ.filter (fun s : Start d =>
      2*i.val + 2 - w ≤ s.val ∧ s.val ≤ 2*i.val)).card : ℝ) / (2*d+1) := by
  unfold pHit probability
  rw [mean_bit_count]
  have h : Finset.univ.filter (fun s => pairHit w s i) =
      Finset.univ.filter (fun s : Start d => 2*i.val + 2 - w ≤ s.val ∧ s.val ≤ 2*i.val) := by
    ext s
    simp [pairHit_iff]
  rw [h]
  simp

theorem local_pair_hit_positive (w : Nat) (hw : 2 ≤ w) (i : Fin d) :
    0 < pHit w i := by
  rw [pHit, probability, mean_bit_count]
  have h : 0 < (Finset.univ.filter (fun s => pairHit w s i)).card :=
    Finset.card_pos.mpr ⟨pairStart i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, local_pair_hit w hw i⟩⟩
  exact div_pos (by exact_mod_cast h) (card_pos_real (Start d))

theorem miss_probability (w : Nat) (i : Fin d) :
    probability (Start d) (fun s => ¬ pairHit w s i) = 1 - pHit w i := by
  have hb : ∀ s : Start d, bit (¬ pairHit w s i) + bit (pairHit w s i) = 1 := by
    intro s
    by_cases h : pairHit w s i <;> simp [bit, h]
  have h := mean_congr hb
  rw [mean_add, mean_const] at h
  exact eq_sub_of_add_eq h

def missed (w : Nat) (s : Fin n → Start d) (i : Fin d) : Prop :=
  ∀ j, ¬ pairHit w (s j) i

instance (w : Nat) (s : Fin n → Start d) (i : Fin d) : Decidable (missed w s i) := by
  unfold missed; infer_instance

theorem iid_missed (w : Nat) (i : Fin d) (n : Nat) :
    probability (Fin n → Start d) (fun s => missed w s i) = (1 - pHit w i)^n := by
  simpa only [missed, miss_probability] using
    (probability_iid_all (fun s : Start d => ¬ pairHit w s i) n)

theorem local_all_recovered_bound (w : Nat) (d n : Nat) :
    probability (Fin n → Start d) (fun s => ∃ i, missed w s i) ≤
      ∑ i : Fin d, (1 - pHit w i)^n := by
  calc
    _ ≤ mean (Fin n → Start d) (fun s => ∑ i : Fin d, bit (missed w s i)) := by
      apply mean_mono
      intro s
      by_cases h : ∃ i, missed w s i
      · obtain ⟨i, hi⟩ := h
        rw [show bit (∃ i, missed w s i) = 1 by exact if_pos ⟨i, hi⟩]
        calc
          1 = bit (missed w s i) := by simp [bit, hi]
          _ ≤ ∑ j : Fin d, bit (missed w s j) :=
            Finset.single_le_sum (f := fun j => bit (missed w s j))
              (fun j _ => bit_nonneg (missed w s j)) (Finset.mem_univ i)
      · rw [show bit (∃ i, missed w s i) = 0 from if_neg h]
        exact Finset.sum_nonneg fun i _ => bit_nonneg (missed w s i)
    _ = _ := by
      rw [mean_sum]
      exact Finset.sum_congr rfl fun i _ => iid_missed w i n

theorem pHit_le_one (w : Nat) (i : Fin d) : pHit w i ≤ 1 :=
  (mean_mono (fun s => bit_le_one (pairHit w s i))).trans_eq (mean_const _ _)

def minHit (w : Nat) (d : Nat) (hd : 0 < d) : ℝ :=
  (Finset.univ.image (fun i : Fin d => pHit w i)).min'
    ⟨pHit w ⟨0, hd⟩, Finset.mem_image.mpr ⟨_, Finset.mem_univ _, rfl⟩⟩

theorem minHit_le (w : Nat) (d : Nat) (hd : 0 < d) (i : Fin d) :
    minHit w d hd ≤ pHit w i :=
  Finset.min'_le _ _ (Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩)

theorem minHit_pos (w : Nat) (hw : 2 ≤ w) (d : Nat) (hd : 0 < d) :
    0 < minHit w d hd := by
  have hm := Finset.min'_mem (Finset.univ.image (fun i : Fin d => pHit w i))
    (show (Finset.univ.image (fun i : Fin d => pHit w i)).Nonempty from
      ⟨pHit w ⟨0, hd⟩, Finset.mem_image.mpr ⟨_, Finset.mem_univ _, rfl⟩⟩)
  obtain ⟨i, _, hi⟩ := Finset.mem_image.mp hm
  change pHit w i = minHit w d hd at hi
  rw [← hi]
  exact local_pair_hit_positive w hw i

theorem local_all_recovered_bound_min (w : Nat) (d n : Nat) (hd : 0 < d) :
    probability (Fin n → Start d) (fun s => ∃ i, missed w s i) ≤
      d * (1 - minHit w d hd)^n := by
  apply (local_all_recovered_bound w d n).trans
  calc
    _ ≤ ∑ _ : Fin d, (1 - minHit w d hd)^n :=
      Finset.sum_le_sum fun i _ => pow_le_pow_left₀
        (sub_nonneg.mpr (pHit_le_one w i)) (sub_le_sub_left (minHit_le w d hd i) 1) _
    _ = _ := by simp

end
end RSE.Latent
