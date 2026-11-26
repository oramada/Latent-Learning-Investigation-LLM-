import RSE.FiniteProbability
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Data.Finset.Image

open scoped BigOperators

namespace RSE.Advanced

abbrev Starts (L W : Nat) := Fin (L-W+1)

def startLo (right W : Nat) : Nat := right + 1 - W
def startHi (left L W : Nat) : Nat := min left (L-W)

def containsSpan (W : Nat) (s left right : Nat) : Prop :=
  s ≤ left ∧ right < s+W

instance (W s l r : Nat) : Decidable (containsSpan W s l r) := by
  unfold containsSpan
  infer_instance

theorem window_contains_iff_bounds (L W l r : Nat) (s : Starts L W) :
    containsSpan W s.val l r ↔ startLo r W ≤ s.val ∧ s.val ≤ startHi l L W := by
  have hs := s.isLt
  simp only [containsSpan, startLo, startHi, le_min_iff]
  omega

theorem window_contains_extrema (P : Finset Nat) (h : P.Nonempty) (W s : Nat) :
    (∀ p ∈ P, s ≤ p ∧ p < s+W) ↔ containsSpan W s (P.min' h) (P.max' h) := by
  constructor
  · intro hP
    exact ⟨(hP _ (Finset.min'_mem _ _)).1, (hP _ (Finset.max'_mem _ _)).2⟩
  · intro hs p hp
    exact ⟨hs.1.trans (Finset.min'_le _ _ hp), (Finset.le_max' _ _ hp).trans_lt hs.2⟩

noncomputable section

def hitProbability (L W l r : Nat) : ℝ :=
  probability (Starts L W) (fun s => containsSpan W s.val l r)

theorem hit_count (L W l r : Nat) :
    (Finset.univ.filter (fun s : Starts L W => containsSpan W s.val l r)).card =
      startHi l L W + 1 - startLo r W := by
  classical
  let f : Starts L W ↪ Nat := ⟨Fin.val, Fin.val_injective⟩
  let S := Finset.univ.filter (fun s : Starts L W => containsSpan W s.val l r)
  have h : S.map f = Finset.Icc (startLo r W) (startHi l L W) := by
    ext s
    constructor
    · intro hs
      obtain ⟨t, ht, rfl⟩ := Finset.mem_map.mp hs
      exact Finset.mem_Icc.mpr ((window_contains_iff_bounds L W l r t).mp (Finset.mem_filter.mp ht).2)
    · intro hs
      have h₂ := Finset.mem_Icc.mp hs
      have ht : s < L-W+1 := by
        have hhi := Nat.min_le_right l (L-W)
        have hs' : s ≤ min l (L-W) := h₂.2
        omega
      let t : Starts L W := ⟨s,ht⟩
      exact Finset.mem_map.mpr ⟨t, Finset.mem_filter.mpr
        ⟨Finset.mem_univ _, (window_contains_iff_bounds L W l r t).mpr h₂⟩, rfl⟩
  rw [← Finset.card_map f (s := S), h, Nat.card_Icc]

theorem uniform_hit_probability (L W l r : Nat) :
    hitProbability L W l r = (↑(startHi l L W + 1 - startLo r W) : ℝ) / (↑(L-W+1) : ℝ) := by
  unfold hitProbability probability
  rw [mean_bit_count, hit_count, Fintype.card_fin]

theorem span_exceeds_window_zero (L W l r : Nat) (h : l+W ≤ r) :
    hitProbability L W l r = 0 := by
  rw [uniform_hit_probability]
  have hzero : startHi l L W + 1 - startLo r W = 0 := by
    unfold startHi startLo
    have := Nat.min_le_left l (L-W)
    omega
  simp [hzero]

theorem interior_pair_visibility (L W l r : Nat) (hr : W ≤ r+1) (hl : l ≤ L-W)
    (hfit : r < l+W) (hlr : l ≤ r) :
    hitProbability L W l r = (↑(W-(r-l)) : ℝ) / (↑(L-W+1) : ℝ) := by
  rw [uniform_hit_probability]
  unfold startHi startLo
  rw [min_eq_left hl]
  have he : l+1-(r+1-W) = W-(r-l) := by omega
  rw [he]

theorem adjacent_interior_pair_optimal (L W l r a : Nat) (h : l < r)
    (ha : a ≤ L-W) (hw : W ≤ a+2) (hW : 2 ≤ W) :
    hitProbability L W l r ≤ hitProbability L W a (a+1) := by
  rw [uniform_hit_probability, interior_pair_visibility L W a (a+1) (by omega) ha (by omega) (by omega)]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  unfold startHi startLo
  have := Nat.min_le_left l (L-W)
  omega

theorem containing_window_at_left (L W l r : Nat) (hL : W ≤ L)
    (hr : r < L) (hspan : r < l+W) :
    ∃ s : Starts L W, containsSpan W s.val l r := by
  refine ⟨⟨min l (L-W), by omega⟩, Nat.min_le_left _ _, ?_⟩
  simp only
  omega

end
end RSE.Advanced
