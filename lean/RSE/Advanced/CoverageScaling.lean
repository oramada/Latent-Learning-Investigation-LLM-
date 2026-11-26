import RSE.Advanced.GraphLayout

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

def recovered (visible : Start → Finset (Fin d)) (s : Fin n → Start) : Finset (Fin d) :=
  Finset.univ.biUnion fun j => visible (s j)

theorem mem_recovered (visible : Start → Finset (Fin d)) (s : Fin n → Start) (i : Fin d) :
    i ∈ recovered visible s ↔ ∃ j, i ∈ visible (s j) := by
  classical
  simp [recovered]

def exactCoverageLaw [Fintype Start] (visible : Start → Finset (Fin d))
    (n : Nat) (S : Finset (Fin d)) : ℝ :=
  probability (Fin n → Start) (fun s => recovered visible s = S)

def oneHit [Fintype Start] (visible : Start → Finset (Fin d)) (i : Fin d) : ℝ :=
  probability Start (fun s => i ∈ visible s)

theorem unseen_subset_probability [Fintype Start] [Nonempty Start]
    (visible : Start → Finset (Fin d)) (T : Finset (Fin d)) (n : Nat) :
    probability (Fin n → Start) (fun s => Disjoint T (recovered visible s)) =
      probability Start (fun s => Disjoint T (visible s)) ^ n := by
  rw [← probability_iid_all (fun s => Disjoint T (visible s)) n]
  apply mean_congr
  intro s
  apply bit_congr
  change Disjoint T (recovered visible s) ↔ ∀ j, Disjoint T (visible (s j))
  simp only [Finset.disjoint_left, mem_recovered]
  constructor
  · intro h j i hi hv
    exact h hi ⟨j,hv⟩
  · rintro h i hi ⟨j,hj⟩
    exact h j hi hj

theorem miss_identity [Fintype Start] [Nonempty Start] (visible : Start → Finset (Fin d))
    (i : Fin d) :
    probability Start (fun s => i ∉ visible s) = 1 - oneHit visible i := by
  have he (s : Start) : bit (i ∉ visible s) + bit (i ∈ visible s) = 1 := by
    by_cases hi : i ∈ visible s <;> simp [bit, hi]
  have h := mean_congr he
  rw [mean_add, mean_const] at h
  exact eq_sub_of_add_eq h

theorem missed_coordinate [Fintype Start] [Nonempty Start] (visible : Start → Finset (Fin d))
    (i : Fin d) (n : Nat) :
    probability (Fin n → Start) (fun s => i ∉ recovered visible s) =
      (1 - oneHit visible i)^n := by
  rw [← miss_identity, ← probability_iid_all (fun s => i ∉ visible s) n]
  apply mean_congr
  intro s
  apply bit_congr
  change (i ∉ recovered visible s) ↔ ∀ j, i ∉ visible (s j)
  simp [mem_recovered]

theorem coveredWeight_complement (w : Fin d → ℝ) (ht : ∑ i, w i = 1)
    (S : Finset (Fin d)) : coveredWeight w S + coveredWeight w Sᶜ = 1 := by
  unfold coveredWeight
  have hd : Disjoint S Sᶜ := Finset.disjoint_left.mpr (by intro i hi hc; simp [hi] at hc)
  rw [← Finset.sum_union hd, Finset.union_compl, ht]

theorem topK_zero (w : Fin d → ℝ) (S : Finset (Fin d)) : topKWeight w S 0 = 0 := by
  have h := (topSet w S 0).property.2
  have he := Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero h)
  simp [topKWeight, he, coveredWeight]

theorem zero_label_layout_law [Fintype Start] [Nonempty Start]
    (visible : Start → Finset (Fin d)) (w : Fin d → ℝ) (ht : ∑ i, w i = 1)
    (c : ℝ) (n : Nat) :
    mean (Fin n → Start) (fun s => weightedOpt c w (recovered visible s) 0) =
      layoutAccuracy c w (oneHit visible) n := by
  have hf (s : Fin n → Start) : weightedOpt c w (recovered visible s) 0 =
      1 + (-(1-c)) * ∑ i, w i * bit (i ∉ recovered visible s) := by
    classical
    have hs := coveredWeight_complement w ht (recovered visible s)
    have he : coveredWeight w (recovered visible s)ᶜ =
        ∑ i, w i * bit (i ∉ recovered visible s) := by
      unfold coveredWeight
      have hfilter : (recovered visible s)ᶜ =
          Finset.univ.filter (fun i => i ∉ recovered visible s) := by ext i; simp
      rw [hfilter, Finset.sum_filter]
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i ∈ recovered visible s <;> simp [bit, hi]
    simp only [weightedOpt, topK_zero, add_zero]
    rw [← he]
    linear_combination (1-c) * hs
  simp_rw [hf]
  rw [mean_add, mean_const, mean_const_mul, mean_sum]
  simp_rw [mean_const_mul, show ∀ i, mean (Fin n → Start) (fun s => bit (i ∉ recovered visible s)) =
    (1-oneHit visible i)^n from fun i => missed_coordinate visible i n]
  unfold layoutAccuracy
  ring

theorem recovery_set_coupling_dominance (c : ℝ) (hc : c ≤ 1) (w : Fin d → ℝ)
    (hw : ∀ i, 0 ≤ w i) {S R : Finset (Fin d)} (h : S ⊆ R) (k : Nat) :
    weightedOpt c w S k ≤ weightedOpt c w R k := by
  classical
  let T := (topSet w S k).val
  let U := T \ R
  have hd : Disjoint R U := Finset.disjoint_left.mpr fun i hi hu => (Finset.mem_sdiff.mp hu).2 hi
  have hu : U.card ≤ k := (Finset.card_le_card Finset.sdiff_subset).trans (topSet w S k).property.2
  have hsub : S ∪ T ⊆ R ∪ U := by
    intro i hi
    simp only [Finset.mem_union, U, Finset.mem_sdiff] at hi ⊢
    rcases hi with hs | ht
    · exact Or.inl (h hs)
    · by_cases hr : i ∈ R
      · exact Or.inl hr
      · exact Or.inr ⟨ht,hr⟩
  have hx := coveredWeight_mono w hw hsub
  unfold coveredWeight at hx
  rw [Finset.sum_union (topSet w S k).property.1, Finset.sum_union hd] at hx
  unfold weightedOpt
  apply add_le_add_left
  apply mul_le_mul_of_nonneg_left _ (sub_nonneg.mpr hc)
  exact hx.trans (add_le_add_left
    (best_ge (fun t : choices R k => coveredWeight w t.val) ⟨U,hd,hu⟩) _)

theorem recovered_cons (visible : Start → Finset (Fin d)) (x : Start) (xs : Fin n → Start) :
    recovered visible (Fin.cons x xs) = visible x ∪ recovered visible xs := by
  classical
  ext i
  simp only [mem_recovered,Finset.mem_union,Fin.exists_fin_succ,Fin.cons_zero,Fin.cons_succ]

theorem coverage_distribution_zero [Fintype Start] (visible : Start → Finset (Fin d))
    (S : Finset (Fin d)) : exactCoverageLaw visible 0 S = bit (∅ = S) := by
  haveI : Nonempty (Fin 0 → Start) := ⟨Fin.elim0⟩
  unfold exactCoverageLaw probability
  have he (s : Fin 0 → Start) : recovered visible s = ∅ := by ext i; simp [mem_recovered]
  simp [he, mean_const]

-- An exact recurrence over all subsets. Per-coordinate hit marginals
-- are insufficient for this recurrence when k is positive.
theorem coverage_distribution_exact [Fintype Start] [Nonempty Start]
    (visible : Start → Finset (Fin d)) (n : Nat) (S : Finset (Fin d)) :
    exactCoverageLaw visible (n+1) S =
      mean Start (fun x => ∑ T : Finset (Fin d), exactCoverageLaw visible n T *
        bit (visible x ∪ T = S)) := by
  unfold exactCoverageLaw probability
  rw [mean_fin_succ]
  apply mean_congr
  intro x
  simp_rw [← mean_mul_const]
  rw [← mean_sum]
  apply mean_congr
  intro xs
  have hl : bit (recovered visible (Fin.cons x xs) = S) =
      bit (visible x ∪ recovered visible xs = S) :=
    bit_congr (by rw [recovered_cons])
  refine hl.trans ?_
  have h (t : Finset (Fin d)) :
      bit (recovered visible xs = t) * bit (visible x ∪ t = S) =
        if t = recovered visible xs then bit (visible x ∪ recovered visible xs = S) else 0 := by
    by_cases ht : t = recovered visible xs
    · subst t; simp [bit]
    · simp [bit,ht,Ne.symm ht]
  simp_rw [h]
  simp

theorem zero_hit_accuracy_ceiling [Fintype Start] [Nonempty Start]
    (visible : Start → Finset (Fin d)) (w : Fin d → ℝ)
    (hn : ∀ i, 0 ≤ w i) (c : ℝ) (hc : c ≤ 1) (n : Nat) :
    layoutAccuracy c w (oneHit visible) n ≤
      1 - (1-c) * coveredWeight w (Finset.univ.filter fun i => oneHit visible i = 0) := by
  classical
  unfold layoutAccuracy
  apply sub_le_sub_left
  apply mul_le_mul_of_nonneg_left _ (sub_nonneg.mpr hc)
  unfold coveredWeight
  have hl (i : Fin d) (hi : i ∈ Finset.univ.filter (fun i => oneHit visible i = 0)) :
    w i * (1-oneHit visible i)^n = w i := by simp [(Finset.mem_filter.mp hi).2]
  calc
    _ = ∑ i ∈ Finset.univ.filter (fun i => oneHit visible i = 0), w i*(1-oneHit visible i)^n :=
      Finset.sum_congr rfl (fun i hi => (hl i hi).symm)
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) (by
      intro i _ _
      apply mul_nonneg (hn i)
      apply pow_nonneg
      apply sub_nonneg.mpr
      exact (mean_mono (fun _ => bit_le_one _)).trans_eq (mean_const _ _))

theorem complete_recovery_miss_bound [Fintype Start] [Nonempty Start]
    (visible : Start → Finset (Fin d)) (n : Nat) :
    probability (Fin n → Start) (fun s => ∃ i, i ∉ recovered visible s) ≤
      ∑ i, (1-oneHit visible i)^n := by
  classical
  calc
    _ ≤ mean (Fin n → Start) (fun s => ∑ i, bit (i ∉ recovered visible s)) := by
      apply mean_mono
      intro s
      by_cases h : ∃ i, i ∉ recovered visible s
      · obtain ⟨i,hi⟩ := h
        have h₁ : bit (∃ i, i ∉ recovered visible s) = 1 := if_pos ⟨i,hi⟩
        have h₂ : bit (i ∉ recovered visible s) = 1 := if_pos hi
        exact (h₁.trans h₂.symm).le.trans
          (Finset.single_le_sum (fun j _ => bit_nonneg (j ∉ recovered visible s)) (Finset.mem_univ i))
      · exact (show bit (∃ i, i ∉ recovered visible s) = 0 from if_neg h).le.trans
          (Finset.sum_nonneg fun i _ => bit_nonneg (i ∉ recovered visible s))
    _ = _ := by
      rw [mean_sum]
      exact Finset.sum_congr rfl fun i _ => missed_coordinate visible i n

theorem individual_miss_lower_bound [Fintype Start] [Nonempty Start]
    (visible : Start → Finset (Fin d)) (n : Nat) (i : Fin d) :
    (1-oneHit visible i)^n ≤ probability (Fin n → Start)
      (fun s => ∃ j, j ∉ recovered visible s) := by
  rw [← missed_coordinate visible i n]
  apply mean_mono
  intro s
  by_cases hi : i ∈ recovered visible s
  · have h : bit (i ∉ recovered visible s) = 0 := if_neg (not_not_intro hi)
    exact h.le.trans (bit_nonneg _)
  · have h₁ : bit (i ∉ recovered visible s) = 1 := if_pos hi
    have h₂ : bit (∃ j, j ∉ recovered visible s) = 1 := if_pos ⟨i,hi⟩
    exact (h₁.trans h₂.symm).le

end
end RSE.Advanced
