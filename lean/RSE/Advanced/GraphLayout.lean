import RSE.Advanced.WindowGeometry
import RSE.Advanced.AdaptiveLabels

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

def layoutAccuracy (c : ℝ) (w p : Fin d → ℝ) (n : Nat) : ℝ :=
  1 - (1-c) * ∑ i, w i * (1-p i)^n

theorem layout_accuracy_mono (c : ℝ) (hc : c ≤ 1) (w p q : Fin d → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hpq : ∀ i, p i ≤ q i) (hq : ∀ i, q i ≤ 1) (n : Nat) :
    layoutAccuracy c w p n ≤ layoutAccuracy c w q n := by
  unfold layoutAccuracy
  apply sub_le_sub_left
  apply mul_le_mul_of_nonneg_left _ (sub_nonneg.mpr hc)
  apply Finset.sum_le_sum
  intro i _
  exact mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (sub_nonneg.mpr (hq i)) (sub_le_sub_left (hpq i) 1) n) (hw i)

theorem hit_le_one (L W l r : Nat) : hitProbability L W l r ≤ 1 :=
  (mean_mono (fun _ => bit_le_one _)).trans_eq (mean_const _ _)

theorem disjoint_pair_layout_zero_label_optimal (L W : Nat) (hW : 2 ≤ W)
    (c : ℝ) (hc : c ≤ 1) (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i)
    (l r a : Fin d → Nat) (hpair : ∀ i, l i < r i)
    (hint : ∀ i, a i ≤ L-W ∧ W ≤ a i+2) (n : Nat) :
    layoutAccuracy c w (fun i => hitProbability L W (l i) (r i)) n ≤
      layoutAccuracy c w (fun i => hitProbability L W (a i) (a i+1)) n :=
  layout_accuracy_mono c hc w _ _ hw
    (fun i => adjacent_interior_pair_optimal L W (l i) (r i) (a i) (hpair i)
      (hint i).1 (hint i).2 hW) (fun _ => hit_le_one _ _ _ _) n

theorem padded_pairs_interior (L W : Nat) (h : 2*(W-1)+2*d ≤ L) (hW : 2 ≤ W)
    (i : Fin d) :
    W-1+2*i.val ≤ L-W ∧ W ≤ W-1+2*i.val+2 := by
  have hs := i.isLt
  omega

theorem layout_optimum_attained [Fintype Layout] [Nonempty Layout]
    (value : Layout → ℝ) : ∃ ℓ, ∀ alternative, value alternative ≤ value ℓ :=
  exists_maximizer value

theorem overlapping_edge_incompatible_locality (a b c : Nat) :
    ¬ ((a+1=b ∨ b+1=a) ∧ (a+1=c ∨ c+1=a) ∧ (b+1=c ∨ c+1=b)) := by
  rintro ⟨h₁ | h₁, h₂ | h₂, h₃ | h₃⟩ <;> omega

theorem nonuniform_hit_probability (L W l r : Nat) (startLaw : Law (Starts L W)) :
    expect startLaw (fun s => bit (containsSpan W s.val l r)) =
      ∑ s ∈ Finset.univ.filter (fun s : Starts L W =>
        startLo r W ≤ s.val ∧ s.val ≤ startHi l L W), startLaw.weight s := by
  unfold expect
  rw [Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro s _
  by_cases h : containsSpan W s.val l r
  · simp [bit,h,(window_contains_iff_bounds L W l r s).mp h]
  · have hn : ¬ (startLo r W ≤ s.val ∧ s.val ≤ startHi l L W) :=
      fun hb => h ((window_contains_iff_bounds L W l r s).mpr hb)
    have hzero : bit (containsSpan W s.val l r) = 0 := if_neg h
    exact (mul_eq_zero_of_right (startLaw.weight s) hzero).trans (if_neg hn).symm

end
end RSE.Advanced
