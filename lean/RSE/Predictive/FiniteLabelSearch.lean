import RSE.Predictive.PredictiveTransfer
import Mathlib.Data.Finset.Lattice.Fold

open scoped BigOperators

namespace RSE.Predictive

open Advanced

variable {d : Nat} {r : Fin d → Nat}

def labelSets (known : Finset (Fin d)) (k : Nat) : Finset (Finset (Fin d)) :=
  (Finset.univ : Finset (Fin d)).powerset.filter (fun s => Disjoint known s ∧ s.card ≤ k)

@[simp] theorem mem_labelSets (known s : Finset (Fin d)) (k : Nat) :
    s ∈ labelSets known k ↔ Disjoint known s ∧ s.card ≤ k := by simp [labelSets]

def topKQ (w : Fin d → ℚ) (known : Finset (Fin d)) (k : Nat) : ℚ :=
  (labelSets known k).sup' ⟨∅,by simp⟩ (fun s => ∑ i ∈ s, w i)

theorem top_k_rat_exact (w : Fin d → ℚ) (known : Finset (Fin d)) (k : Nat) :
    (topKQ w known k : ℝ) = topKWeight (fun i => (w i : ℝ)) known k := by
  classical
  let f (s : Finset (Fin d)) := ∑ i ∈ s, w i
  let p := topSet (fun i => (w i : ℝ)) known k
  obtain ⟨x,hx,he⟩ := Finset.exists_mem_eq_sup' (s := labelSets known k) ⟨∅,by simp⟩ f
  have hv : (topKQ w known k : ℝ) = coveredWeight (fun i => (w i : ℝ)) x := by
    change (((labelSets known k).sup' _ f : ℚ) : ℝ) = _
    rw [he]
    simp [f,coveredWeight]
  apply le_antisymm
  · rw [hv]
    exact best_ge (fun t : choices known k => coveredWeight (fun i => (w i : ℝ)) t.val)
      ⟨x,(mem_labelSets _ _ _).mp hx⟩
  · have hp := Finset.le_sup' (f := f) ((mem_labelSets _ _ _).mpr p.property)
    have hp' : (f p.val : ℝ) ≤ (topKQ w known k : ℝ) := by exact_mod_cast hp
    simpa only [f,Rat.cast_sum,topKWeight,p,coveredWeight] using hp'

def exactCurveQ [Fintype S] (visible : S → Finset (Fin d)) (chance : ℚ)
    (w : Fin d → ℚ) (n k : Nat) : ℚ :=
  (∑ s : Fin n → S,
    let R := Finset.univ.biUnion fun j => visible (s j)
    chance + (1-chance) * ((∑ i ∈ R, w i) + topKQ w R k)) /
      (Fintype.card (Fin n → S) : ℚ)

theorem exact_curve_q_correct [Fintype S] [Nonempty S]
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (c : ℚ) (w : Fin d → ℚ) (n k : Nat) :
    (exactCurveQ (fullyVisible expose) c w n k : ℝ) =
      hyperedgeCurve expose (c : ℝ) (fun i => (w i : ℝ)) n k := by
  simp only [exactCurveQ,hyperedgeCurve,mean,Rat.cast_div,Rat.cast_natCast,Rat.cast_sum,Rat.cast_add,
    Rat.cast_mul,Rat.cast_sub,Rat.cast_one,top_k_rat_exact,weightedOpt,coveredWeight,recovered]

def finiteLabelRequirement (curve : Nat → ℚ) (cap : Nat) (target : ℚ) : Option Nat :=
  let feasible := (Finset.range (cap+1)).filter fun k => target ≤ curve k
  if h : feasible.Nonempty then some (feasible.min' h) else none

theorem finite_label_requirement_none (curve : Nat → ℚ) (cap : Nat) (target : ℚ) :
    finiteLabelRequirement curve cap target = none ↔ ∀ k ≤ cap, curve k < target := by
  unfold finiteLabelRequirement
  dsimp only
  split
  · rename_i h
    obtain ⟨k,hk⟩ := h
    obtain ⟨hk₁,hk₂⟩ := Finset.mem_filter.mp hk
    simp only [Option.some_ne_none,false_iff]
    exact fun h' => (not_lt_of_ge hk₂) (h' k (by have := Finset.mem_range.mp hk₁; omega))
  · rename_i h
    simp only [true_iff]
    intro k hk
    exact lt_of_not_ge (fun he => h ⟨k,Finset.mem_filter.mpr
      ⟨Finset.mem_range.mpr (by omega),he⟩⟩)

private theorem top_k_cap (w : Fin d → ℝ) (known : Finset (Fin d)) (k : Nat) :
    topKWeight w known k = topKWeight w known (min k d) := by
  apply le_antisymm
  · let p := topSet w known k
    have hcard : p.val.card ≤ d := by simpa using p.val.card_le_univ
    exact best_ge (fun x : choices known (min k d) => coveredWeight w x.val)
      ⟨p.val,p.property.1,le_min p.property.2 hcard⟩
  · exact topK_monotone w known (min_le_left _ _)

theorem hyperedge_finite_label_requirement [Fintype S] [Nonempty S]
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (c : ℚ) (hc : c ≤ 1)
    (w : Fin d → ℚ) (a : ℚ) (n k : Nat) :
    reaches (finiteLabelRequirement (exactCurveQ (fullyVisible expose) c w n) d a) k ↔
      (a : ℝ) ≤ hyperedgeCurve expose (c : ℝ) (fun i => (w i : ℝ)) n k := by
  let curve := exactCurveQ (fullyVisible expose) c w n
  let V : Nat → ℝ := hyperedgeCurve expose (c : ℝ) (fun i => (w i : ℝ)) n
  have mono : Monotone V := hyperedge_curve_monotone _ _ (by exact_mod_cast hc) _ _
  have exactQ (j : Nat) : (a : ℝ) ≤ V j ↔ a ≤ curve j := by
    have he : (curve j : ℝ) = V j := exact_curve_q_correct expose c w n j
    rw [← he]
    exact Rat.cast_le
  have capped : V k = V (min k d) := by
    simp only [V,hyperedgeCurve,weightedOpt,top_k_cap _ _ k]
  unfold finiteLabelRequirement
  change reaches (if h : ((Finset.range (d+1)).filter fun j => a ≤ curve j).Nonempty then
    some (((Finset.range (d+1)).filter fun j => a ≤ curve j).min' h) else none) k ↔ (a : ℝ) ≤ V k
  split
  · rename_i ht
    let j := ((Finset.range (d+1)).filter fun j => a ≤ curve j).min' ht
    have hj : a ≤ curve j := (Finset.mem_filter.mp (Finset.min'_mem _ ht)).2
    constructor
    · rintro ⟨y,hy,hy'⟩
      obtain rfl := Option.some.inj hy
      exact ((exactQ j).mpr hj).trans (mono hy')
    · intro ha
      have hm : min k d ∈ (Finset.range (d+1)).filter (fun j => a ≤ curve j) :=
        Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega),
          (exactQ (min k d)).mp (ha.trans_eq capped)⟩
      exact ⟨j,rfl,(Finset.min'_le _ _ hm).trans (min_le_left _ _)⟩
  · rename_i ht
    constructor
    · rintro ⟨_,he,_⟩
      cases he
    · intro ha
      exact (ht ⟨min k d,Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega),
        (exactQ _).mp (ha.trans_eq capped)⟩⟩).elim

end RSE.Predictive
