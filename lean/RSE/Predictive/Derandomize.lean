import RSE.Predictive.RandomLayout
import Mathlib.GroupTheory.Perm.Fin
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Data.List.MinMax

namespace RSE.Predictive

open Advanced

noncomputable section

def conditionalBranch (score : Equiv.Perm (Fin (n+1)) → ℝ) (i : Fin (n+1)) :
    Equiv.Perm (Fin n) → ℝ :=
  fun p => score (Equiv.Perm.decomposeFin.symm (i,p))

theorem conditional_expectation_averages (score : Equiv.Perm (Fin (n+1)) → ℝ) :
    mean (Equiv.Perm (Fin (n+1))) score =
      mean (Fin (n+1)) (fun i => mean (Equiv.Perm (Fin n)) (conditionalBranch score i)) := by
  rw [← mean_equiv Equiv.Perm.decomposeFin.symm]
  exact mean_prod (conditionalBranch score)

def derandomizedPermutation : (n : Nat) → (Equiv.Perm (Fin n) → ℝ) → Equiv.Perm (Fin n)
  | 0, _ => Equiv.refl _
  | n+1, score =>
    let i := best (fun i => mean (Equiv.Perm (Fin n)) (conditionalBranch score i))
    Equiv.Perm.decomposeFin.symm (i, derandomizedPermutation n (conditionalBranch score i))

theorem derandomized_layout_at_least_random (n : Nat) (score : Equiv.Perm (Fin n) → ℝ) :
    mean (Equiv.Perm (Fin n)) score ≤ score (derandomizedPermutation n score) := by
  induction n with
  | zero =>
    rw [show score = fun _ => score (Equiv.refl _) from
      funext fun x => congrArg score (Subsingleton.elim x _),mean_const]
  | succ n ih =>
    rw [conditional_expectation_averages,derandomizedPermutation]
    let v (i : Fin (n+1)) := mean (Equiv.Perm (Fin n)) (conditionalBranch score i)
    change mean (Fin (n+1)) v ≤
      conditionalBranch score (best v) (derandomizedPermutation n (conditionalBranch score (best v)))
    have hb : mean (Fin (n+1)) v ≤ v (best v) :=
      (mean_mono (best_ge v)).trans_eq (mean_const _ _)
    exact hb.trans (ih _)

theorem weak_approximation_factor (n : Nat) (score : Equiv.Perm (Fin n) → ℝ)
    (nonnegative : ∀ l, 0 ≤ score l) (bound : ∀ l, score l ≤ 1) (opt : Equiv.Perm (Fin n)) :
    mean (Equiv.Perm (Fin n)) score * score opt ≤ score (derandomizedPermutation n score) := by
  have h : 0 ≤ mean (Equiv.Perm (Fin n)) score := (mean_const _ 0).symm.le.trans
    (mean_mono nonnegative)
  have hm : mean (Equiv.Perm (Fin n)) score * score opt ≤ mean (Equiv.Perm (Fin n)) score := by
    simpa only [mul_one] using mul_le_mul_of_nonneg_left (bound opt) h
  exact hm.trans (derandomized_layout_at_least_random n score)

end

/-- Each window–dependency pair carries its own residual sets. Incompatible
earlier placements are recorded once in the flag. -/
structure SlotTerm (n : Nat) where
  misplaced : Bool
  required : Finset (Fin n)
  window : Finset (Fin n)
  weight : ℚ

def slotTermValue (t : SlotTerm n) (p : Equiv.Perm (Fin n)) : ℚ :=
  if t.misplaced = false ∧ t.required.map p.toEmbedding ⊆ t.window then t.weight else 0

def slotTermExpected (t : SlotTerm n) : ℚ :=
  if t.misplaced then 0 else
    (t.weight * (Nat.choose t.window.card t.required.card : ℚ)) /
      (Nat.choose n t.required.card : ℚ)

def slotStep (i : Fin (n+1)) (t : SlotTerm (n+1)) : SlotTerm n where
  misplaced := t.misplaced || (decide (0 ∈ t.required) && decide (i ∉ t.window))
  required := Finset.univ.filter fun j => j.succ ∈ t.required
  window := Finset.univ.filter fun j => Equiv.swap 0 i j.succ ∈ t.window
  weight := t.weight

private theorem map_slot_condition {V : Type*} [DecidableEq V]
    (s t : Finset V) (p : Equiv.Perm V) :
    s.map p.toEmbedding ⊆ t ↔ ∀ j ∈ s, p j ∈ t := by
  constructor
  · exact fun h j hj => h (Finset.mem_map.mpr ⟨j,hj,rfl⟩)
  · intro h x hx
    obtain ⟨j,hj,rfl⟩ := Finset.mem_map.mp hx
    exact h j hj

theorem slot_step_value (i : Fin (n+1)) (t : SlotTerm (n+1)) (p : Equiv.Perm (Fin n)) :
    slotTermValue (slotStep i t) p = slotTermValue t (Equiv.Perm.decomposeFin.symm (i,p)) := by
  unfold slotTermValue
  congr 1
  apply propext
  rw [map_slot_condition,map_slot_condition]
  simp only [slotStep,Bool.or_eq_false_iff,Bool.and_eq_false_iff,decide_eq_false_iff_not,
    not_not,Finset.mem_filter,Finset.mem_univ,true_and, Fin.forall_fin_succ,
    Equiv.Perm.decomposeFin_symm_apply_zero,Equiv.Perm.decomposeFin_symm_apply_succ]
  tauto

private theorem slot_term_expected_correct (t : SlotTerm n) :
    (slotTermExpected t : ℝ) =
      mean (Equiv.Perm (Fin n)) (fun p => (slotTermValue t p : ℝ)) := by
  classical
  have h := conditional_expected_score_partial_layout t.misplaced t.required t.window
  rw [Fintype.card_fin] at h
  have hv (p : Equiv.Perm (Fin n)) : (slotTermValue t p : ℝ) =
      (t.weight : ℝ) * @bit (t.misplaced = false ∧ t.required.map p.toEmbedding ⊆ t.window)
        (Classical.propDecidable _) := by
    by_cases ht : t.misplaced = false ∧ t.required.map p.toEmbedding ⊆ t.window <;>
      simp [slotTermValue,bit,ht]
  simp_rw [hv]
  rw [mean_const_mul]
  change _ = (t.weight : ℝ) *
    eventProbability (Equiv.Perm (Fin n)) (fun p => t.misplaced = false ∧ t.required.map p.toEmbedding ⊆ t.window)
  rw [h]
  cases he : t.misplaced <;>
    simp [slotTermExpected,he,Rat.cast_div,Rat.cast_mul,mul_div_assoc]

def slotScore (terms : List (SlotTerm n)) (p : Equiv.Perm (Fin n)) : ℚ :=
  (terms.map (fun t => slotTermValue t p)).sum

def slotExpected (terms : List (SlotTerm n)) : ℚ := (terms.map slotTermExpected).sum

theorem slot_expected_correct (terms : List (SlotTerm n)) :
    (slotExpected terms : ℝ) =
      mean (Equiv.Perm (Fin n)) (fun p => (slotScore terms p : ℝ)) := by
  induction terms with
  | nil => simp [slotExpected,slotScore,mean_const]
  | cons t ts ih =>
    simp only [slotExpected,slotScore,List.map_cons,List.sum_cons,Rat.cast_add,
      mean_add,slot_term_expected_correct t]
    exact congrArg (fun z => mean (Equiv.Perm (Fin n)) (fun p => (slotTermValue t p : ℝ)) + z) ih

theorem slot_step_score (i : Fin (n+1)) (terms : List (SlotTerm (n+1))) (p : Equiv.Perm (Fin n)) :
    slotScore (terms.map (slotStep i)) p = slotScore terms (Equiv.Perm.decomposeFin.symm (i,p)) := by
  induction terms <;> simp_all [slotScore,slot_step_value]

private def bestSlot (value : Fin (n+1) → ℚ) (choices : List (Fin (n+1))) : Fin (n+1) :=
  (((choices.map fun i => (i,value i)).argmax Prod.snd).map Prod.fst).getD (Fin.last n)

private theorem best_slot_ge (value : Fin (n+1) → ℚ) (choices : List (Fin (n+1)))
    (i : Fin (n+1)) (hi : i ∈ choices) : value i ≤ value (bestSlot value choices) := by
  let scored := choices.map fun j => (j,value j)
  have hm : (i,value i) ∈ scored := List.mem_map.mpr ⟨i,hi,rfl⟩
  cases h : scored.argmax Prod.snd with
  | none =>
    rw [List.argmax_eq_none.mp h] at hm
    simp at hm
  | some p =>
    have hp : p ∈ scored.argmax Prod.snd := by simp [h]
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp (List.argmax_mem hp)
    have hmax := List.le_of_mem_argmax hm hp
    simpa only [bestSlot,← show scored = choices.map (fun j => (j,value j)) by rfl,
      h,Option.map_some,Option.getD_some] using hmax

/-- Exact conditional expectations from binomial counts, with no enumeration of
complete permutations. Finite-index order resolves equal branch scores. -/
def certifiedSlotLayout : (n : Nat) → List (SlotTerm n) → Equiv.Perm (Fin n)
  | 0, _ => Equiv.refl _
  | n+1, terms =>
    let i := bestSlot (fun i => slotExpected (terms.map (slotStep i))) (List.finRange (n+1))
    Equiv.Perm.decomposeFin.symm (i, certifiedSlotLayout n (terms.map (slotStep i)))

theorem certified_slot_layout_at_least_random (n : Nat) (terms : List (SlotTerm n)) :
    slotExpected terms ≤ slotScore terms (certifiedSlotLayout n terms) := by
  apply (Rat.cast_le (K := ℝ)).mp
  rw [slot_expected_correct]
  induction n with
  | zero =>
    have he (p : Equiv.Perm (Fin 0)) : p = Equiv.refl _ := Subsingleton.elim _ _
    simp [he,certifiedSlotLayout,mean_const]
  | succ n ih =>
    rw [conditional_expectation_averages,certifiedSlotLayout,← slot_step_score]
    let v (i : Fin (n+1)) := slotExpected (terms.map (slotStep i))
    let chosen := bestSlot v (List.finRange (n+1))
    have hbranch (i : Fin (n+1)) :
        mean (Equiv.Perm (Fin n)) (conditionalBranch (fun p => (slotScore terms p : ℝ)) i) =
          (v i : ℝ) := by
      unfold conditionalBranch
      simp_rw [← slot_step_score,← slot_expected_correct]
      rfl
    simp_rw [hbranch]
    have hmax : mean (Fin (n+1)) (fun i => (v i : ℝ)) ≤ (v chosen : ℝ) := by
      calc
        _ ≤ mean (Fin (n+1)) (fun _ => (v chosen : ℝ)) :=
          mean_mono (fun i => Rat.cast_le.mpr (best_slot_ge v _ i (List.mem_finRange i)))
        _ = _ := mean_const _ _
    exact hmax.trans ((slot_expected_correct _).trans_le (ih _))

/-- One residual pass checks at most two memberships per slot per term and
scores one binomial ratio. These counts describe arithmetic work, without
a claim about the bit complexity of its exact rationals. -/
def branchTermCount : Nat → Nat → Nat
  | 0, _ => 0
  | n+1, terms => (n+1)*terms + branchTermCount n terms

theorem branch_term_count_polynomial (n terms : Nat) :
    branchTermCount n terms ≤ n*n*terms := by
  induction n with
  | zero => simp [branchTermCount]
  | succ n ih =>
    simp only [branchTermCount]
    have h : (n+1)*terms + n*n*terms ≤ (n+1)*(n+1)*terms := by
      nlinarith [Nat.zero_le (n*terms)]
    exact (Nat.add_le_add_left ih _).trans h

end RSE.Predictive
