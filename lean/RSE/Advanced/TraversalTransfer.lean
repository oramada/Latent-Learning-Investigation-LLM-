import RSE.Advanced.TraversalBridge
import RSE.Advanced.CoverageScaling
import RSE.SampleComplexity

open scoped BigOperators

namespace RSE.Advanced
open Latent

noncomputable section

def forestExposure (layout : Layout) (W : Nat) (s : Fin n → Starts (14*d+1) W) : Exposure n d :=
  fun j i => (decide (containsSpan W (s j).val (recordPos layout i false) (recordPos layout i false)),
    decide (containsSpan W (s j).val (recordPos layout i true) (recordPos layout i true)))

def forestVisible (layout : Layout) (W : Nat) (s : Starts (14*d+1) W) : Finset (Fin d) :=
  Finset.univ.filter fun i => containsSpan W s.val (recordPos layout i false) (recordPos layout i true)

theorem record_pos_ordered (layout : Layout) (i : Fin d) :
    recordPos layout i false ≤ recordPos layout i true := by
  cases layout <;> simp [recordPos,blockIndex]

theorem forest_revealed (layout : Layout) (W : Nat) (s : Fin n → Starts (14*d+1) W) :
    revealed (forestExposure layout W s) = recovered (forestVisible layout W) s := by
  ext i
  rw [mem_revealed, mem_recovered]
  simp only [forestExposure, forestVisible, decide_eq_true_eq, Finset.mem_filter, Finset.mem_univ, true_and]
  apply exists_congr
  intro j
  have := record_pos_ordered layout i
  unfold containsSpan
  omega

theorem forest_hit (layout : Layout) (W : Nat) (i : Fin d) :
    oneHit (forestVisible layout W) i =
      hitProbability (14*d+1) W (recordPos layout i false) (recordPos layout i true) := by
  apply mean_congr
  intro s
  apply bit_congr
  simp [forestVisible]

theorem forest_level_empty (W : Nat) (hw : W ≤ 7*d) (s : Starts (14*d+1) W) :
    forestVisible .level W s = ∅ := by
  ext i
  simp only [forestVisible,Finset.mem_filter,Finset.mem_univ,true_and,Finset.not_mem_empty,iff_false]
  simp [containsSpan, recordPos, blockIndex]
  omega

theorem forest_level_revealed_empty (W : Nat) (hw : W ≤ 7*d) (s : Fin n → Starts (14*d+1) W) :
    revealed (forestExposure .level W s) = ∅ := by
  rw [forest_revealed]
  ext i
  simp [mem_recovered, forest_level_empty W hw]

def uniformWeights (d : Nat) : Fin d → ℝ := fun _ => 1 / (d : ℝ)

theorem uniformWeights_total (d : Nat) (hd : 0 < d) : ∑ i, uniformWeights d i = 1 := by
  have hh : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  simp [uniformWeights, hh]

theorem uniform_curve_empty (d : Nat) (hd : 0 < d) (k : Nat) (hk : k ≤ d) (c : ℝ) :
    weightedOpt c (uniformWeights d) ∅ k = curve d k c := by
  unfold uniformWeights
  rw [uniform_positive_part_formula d hd]
  simp only [Finset.card_empty, Nat.sub_zero]
  rw [Nat.cast_sub hk]
  have hh : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  unfold curve
  field_simp
  ring

theorem forest_hit_at_least_one_start (layout : Layout) (W : Nat) (i : Fin d)
    (h : 0 < oneHit (forestVisible layout W) i) :
    1 / (↑(14*d+1-W+1) : ℝ) ≤ oneHit (forestVisible layout W) i := by
  rw [forest_hit, uniform_hit_probability] at h ⊢
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  have hc : 0 < startHi (recordPos layout i false) (14*d+1) W + 1 -
      startLo (recordPos layout i true) W := by
    by_contra! hn
    have he := Nat.eq_zero_of_le_zero hn
    simp [he] at h
  exact_mod_cast hc

def forestOpt (c : ℝ) (d W : Nat) (layout : Layout) (n k : Nat) : ℝ :=
  mean (Fin n → Starts (14*d+1) W)
    (fun s => weightedOpt c (uniformWeights d) (revealed (forestExposure layout W s)) k)

theorem forest_level_opt_exact (d W : Nat) (hd : 0 < d) (hW : W ≤ 7*d)
    (c : ℝ) (n k : Nat) (hk : k ≤ d) :
    forestOpt c d W .level n k = curve d k c := by
  simp only [forestOpt, forest_level_revealed_empty W hW, uniform_curve_empty d hd k hk, mean_const]

theorem forest_tree_exposure_bound (d W : Nat) (hd : 0 < d) (h₁ : 14 ≤ W) (h₂ : W ≤ 7*d)
    (c : ℝ) (hc : c ≤ 1) (n : Nat) :
    1 - (1-c) * (1 - 1 / (↑(14*d+1-W+1) : ℝ))^n ≤ forestOpt c d W .tree n 0 := by
  unfold forestOpt
  simp_rw [forest_revealed]
  rw [zero_label_layout_law _ _ (uniformWeights_total d hd)]
  let p : ℝ := 1 / (↑(14*d+1-W+1) : ℝ)
  have hh : layoutAccuracy c (uniformWeights d) (fun _ => p) n = 1-(1-c)*(1-p)^n := by
    unfold layoutAccuracy
    rw [← Finset.sum_mul, uniformWeights_total d hd, one_mul]
  rw [← hh]
  apply layout_accuracy_mono c hc _ _ _ (fun _ => by unfold uniformWeights; positivity)
  · intro i
    apply forest_hit_at_least_one_start
    rw [forest_hit]
    exact reference_subtree_positive_pair_hit d W h₁ h₂ i
  · intro i
    rw [forest_hit]
    exact hit_le_one _ _ _ _

theorem missed_after_one_block (m : Nat) (hm : 0 < m) :
    (1 - 1 / (m : ℝ))^m ≤ 1/2 := by
  have hpos : (0:ℝ) < m := by exact_mod_cast hm
  have hge : (1:ℝ) ≤ m := by exact_mod_cast hm
  let p : ℝ := 1/(m:ℝ)
  have hp : 0 ≤ p := by dsimp [p]; positivity
  have hp' : p ≤ 1 := (div_le_one hpos).mpr hge
  have hle : 1-p ≤ 1/(1+p) := by
    apply (le_div_iff₀ (by positivity : 0 < 1+p)).mpr
    nlinarith [sq_nonneg p]
  have hbase : 2 ≤ (1+p)^m := by
    have h := one_add_mul_le_pow (show -2 ≤ p by linarith) m
    have hmul : (m:ℝ)*p = 1 := by dsimp [p]; field_simp
    rw [hmul] at h
    linarith
  calc
    _ ≤ (1/(1+p))^m := pow_le_pow_left₀ (sub_nonneg.mpr hp') hle _
    _ = 1/(1+p)^m := by rw [div_pow, one_pow]
    _ ≤ _ := one_div_le_one_div_of_le (by norm_num) hbase

theorem linear_pretraining_exposure (d W : Nat) (hd : 0 < d) (h₁ : 14 ≤ W) (h₂ : W ≤ 7*d)
    (c : ℝ) (hc : 0 ≤ c) (hc' : c ≤ 1) (t : Nat) :
    1 - (1/2:ℝ)^t ≤ forestOpt c d W .tree ((14*d+1-W+1)*t) 0 := by
  let m := 14*d+1-W+1
  apply le_trans _ (forest_tree_exposure_bound d W hd h₁ h₂ c hc' (m*t))
  have hm : 0 < m := by dsimp [m]; omega
  have hmreal : (1 : ℝ) ≤ m := by exact_mod_cast hm
  let p := 1-1/(m:ℝ)
  have hp : 0 ≤ p := sub_nonneg.mpr ((div_le_one (by positivity)).mpr hmreal)
  have hb : p^(m*t) ≤ (1/2:ℝ)^t := by
    rw [pow_mul]
    exact pow_le_pow_left₀ (pow_nonneg hp _) (missed_after_one_block m hm) _
  change 1-(1/2:ℝ)^t ≤ 1-(1-c)*p^(m*t)
  have hmul := mul_le_of_le_one_left (pow_nonneg hp (m*t)) (show 1-c ≤ 1 by linarith)
  linarith

theorem reference_traversal_label_separation (d W : Nat) (hd : 0 < d) (h₁ : 14 ≤ W) (h₂ : W ≤ 7*d)
    {c a : ℝ} (hc₀ : 0 ≤ c) (hc : c < a) (ha : a < 1) :
    (∃ n, a ≤ forestOpt c d W .tree n 0) ∧
    ∀ n k, k ≤ d → (a ≤ forestOpt c d W .level n k ↔ labelThreshold d c a ≤ k) := by
  constructor
  · let r := 1 - 1 / (↑(14*d+1-W+1) : ℝ)
    have hden : (1 : ℝ) ≤ (↑(14*d+1-W+1) : ℝ) := by exact_mod_cast (show 1 ≤ 14*d+1-W+1 by omega)
    have hr₀ : 0 ≤ r := sub_nonneg.mpr ((div_le_one (by linarith)).mpr hden)
    have hr₁ : r < 1 := by
      dsimp [r]
      have h : (0:ℝ) < 1/(↑(14*d+1-W+1):ℝ) := by positivity
      linarith
    obtain ⟨n,hn⟩ := exists_pow_lt_of_lt_one (sub_pos.mpr ha) hr₁
    refine ⟨n, ?_⟩
    apply le_trans _ (forest_tree_exposure_bound d W hd h₁ h₂ c (hc.trans ha).le n)
    change a ≤ 1 - (1-c) * r^n
    have hm : (1-c)*r^n ≤ r^n := mul_le_of_le_one_left (pow_nonneg hr₀ _) (by linarith)
    linarith
  · intro n k hk
    rw [forest_level_opt_exact d W hd h₂ c n k hk]
    exact (labelThreshold_iff hd (hc.trans ha) k).symm

theorem reference_traversal_linear_label_gap (q d W : Nat) (hq : 2 ≤ q) (hd : 0 < d)
    (h₁ : 14 ≤ W) (h₂ : W ≤ 7*d) (a : ℝ) (hc : 1 / (q : ℝ) < a) (ha : a < 1) :
    let c := 1 / (q : ℝ)
    (∃ n, a ≤ forestOpt c d W .tree n 0) ∧
    (∀ n k, k ≤ d → (a ≤ forestOpt c d W .level n k ↔ labelThreshold d c a ≤ k)) ∧
    (d : ℝ) * ((a-c)/(1-c)) ≤ labelThreshold d c a ∧
      (labelThreshold d c a : ℝ) < (d : ℝ) * ((a-c)/(1-c)) + 1 := by
  dsimp only []
  obtain ⟨hT,hL⟩ := reference_traversal_label_separation d W hd h₁ h₂
    (by positivity : 0 ≤ 1/(q:ℝ)) hc ha
  exact ⟨hT,hL,(linear_label_gap d (hc.trans ha) hc).2⟩

end
end RSE.Advanced
