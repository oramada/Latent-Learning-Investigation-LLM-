import RSE.Representation.PrimitiveComposition
import Mathlib.Algebra.BigOperators.Ring.List

open scoped BigOperators
namespace RSE.Representation
noncomputable section

/-- Coefficients describe the actual predecessor edges. A target cuts incoming edges. -/
def propagated (ε : ℕ → ℝ) (L : (i : ℕ) → Fin i → ℝ) (target : ℕ → Bool) (i : ℕ) : ℝ :=
  ε i + if target i then 0 else ∑ j : Fin i, L i j * propagated ε L target j.val
termination_by i

theorem intervention_cuts_error_propagation (ε : ℕ → ℝ) (L : (i : ℕ) → Fin i → ℝ)
    (target : ℕ → Bool) (i : ℕ) (h : target i = true) :
    propagated ε L target i = ε i := by rw [propagated]; simp [h]

theorem approximate_dag_abstraction_recursive_bound {H : Type*}
    (dist : H → H → ℝ) (triangle : ∀ a b c, dist a c ≤ dist a b + dist b c)
    (abstract reference : ℕ → H) (F : (i : ℕ) → (Fin i → H) → H)
    (set : ℕ → Option H) (ε : ℕ → ℝ) (L : (i : ℕ) → Fin i → ℝ)
    (hL : ∀ i j, 0 ≤ L i j)
    (ref : ∀ i, reference i = (set i).getD (F i (fun j => reference j.val)))
    (localError : ∀ i, dist (abstract i)
      ((set i).getD (F i (fun j => abstract j.val))) ≤ ε i)
    (lip : ∀ i, dist (F i (fun j => abstract j.val)) (F i (fun j => reference j.val)) ≤
      ∑ j : Fin i, L i j * dist (abstract j.val) (reference j.val)) :
    ∀ i, dist (abstract i) (reference i) ≤ propagated ε L (fun j => (set j).isSome) i := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    rw [propagated,ref i]
    cases hs : set i with
    | some a => simpa [hs] using localError i
    | none =>
      simp only [hs, Option.getD_none, Option.isSome_none, Bool.false_eq_true, if_false]
      calc
        _ ≤ dist (abstract i) (F i (fun j => abstract j.val)) +
            dist (F i (fun j => abstract j.val)) (F i (fun j => reference j.val)) := triangle _ _ _
        _ ≤ ε i + ∑ j : Fin i, L i j * propagated ε L (fun j => (set j).isSome) j.val :=
          add_le_add (by simpa [hs] using localError i)
            ((lip i).trans (Finset.sum_le_sum fun j _ =>
              mul_le_mul_of_nonneg_left (ih j.val j.isLt) (hL i j)))

/-- One entry per path, recording its start and the product of its edge
coefficients. Distinct paths with the same start and weight retain their multiplicity. -/
def weightedPaths (L : (i : ℕ) → Fin i → ℝ) (cut : ℕ → Bool) (i : ℕ) : List (ℕ × ℝ) :=
  (i,1) :: if cut i then [] else (List.finRange i).flatMap fun j =>
    (weightedPaths L cut j.val).map (fun p => (p.1, L i j * p.2))
termination_by i

private theorem map_flatMap_sum {I P : Type*} (paths : I → List P) (term : P → ℝ) (indices : List I) :
    ((indices.flatMap paths).map term).sum = (indices.map fun i => ((paths i).map term).sum).sum := by
  induction indices with
  | nil => rfl
  | cons i tail ih => simp only [List.flatMap_cons,List.map_append,List.sum_append,List.map_cons,List.sum_cons,ih]

theorem causal_error_weighted_path_expansion (ε : ℕ → ℝ)
    (L : (i : ℕ) → Fin i → ℝ) (cut : ℕ → Bool) :
    ∀ i, propagated ε L cut i = ((weightedPaths L cut i).map fun p => ε p.1 * p.2).sum := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    rw [propagated,weightedPaths,List.map_cons,List.sum_cons,mul_one]
    congr 1
    by_cases hc : cut i = true
    · simp [hc]
    · simp only [if_neg hc,map_flatMap_sum]
      have hrow (j : Fin i) :
          (((weightedPaths L cut j.val).map (fun p => (p.1,L i j * p.2))).map
            (fun p => ε p.1 * p.2)).sum = L i j * propagated ε L cut j.val := by
        rw [ih j.val j.isLt, List.map_map, ← List.sum_map_mul_left]
        apply congrArg List.sum
        apply List.map_congr_left
        intro p _
        simp only [Function.comp_apply]
        ring
      simp only [hrow, ← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange]

/-- The local bad event is evaluated on the realized abstract parent tuple.
An intervention is represented by a node with no incoming parents and a
constant assignment map. -/
theorem discrete_dag_disagreement_union_bound {Ω H : Type*} [Fintype Ω] {n : ℕ}
    (law : Advanced.Law Ω) (parents : Fin n → Finset (Fin n))
    (earlier : ∀ i j, j ∈ parents i → j < i) (R : Finset (Fin n))
    (closed : ∀ i ∈ R, parents i ⊆ R) (ref abstract : Ω → Fin n → H)
    (F : Ω → (i : Fin n) → (↥(parents i) → H) → H)
    (refStep : ∀ x i, ref x i = F x i (fun j => ref x j.val))
    (u : Fin n) (hu : u ∈ R) :
    Advanced.expect law (fun x => @bit (abstract x u ≠ ref x u) (Classical.propDecidable _)) ≤
      min 1 (∑ i ∈ R, Advanced.expect law (fun x =>
        @bit (abstract x i ≠ F x i (fun j => abstract x j.val)) (Classical.propDecidable _))) := by
  classical
  let bad (x : Ω) (i : Fin n) := abstract x i ≠ F x i (fun j => abstract x j.val)
  refine le_trans ?_ (bounded_union law R bad)
  apply Advanced.expect_mono
  intro x
  by_cases hb : abstract x u ≠ ref x u
  · let errors := R.filter (fun i => abstract x i ≠ ref x i)
    have he : errors.Nonempty := ⟨u, Finset.mem_filter.mpr ⟨hu,hb⟩⟩
    let i := errors.min' he
    obtain ⟨hi,herr⟩ := Finset.mem_filter.mp (Finset.min'_mem errors he)
    have same (j : ↥(parents i)) : abstract x j.val = ref x j.val := by
      by_contra hn
      have hm : j.val ∈ errors := Finset.mem_filter.mpr ⟨closed i hi j.property,hn⟩
      exact (not_le_of_gt (earlier i j.val j.property)) (Finset.min'_le _ _ hm)
    have hit : bad x i := by
      intro eq
      apply herr
      calc
        abstract x i = F x i (fun j => abstract x j.val) := eq
        _ = F x i (fun j => ref x j.val) := congrArg (F x i) (funext same)
        _ = ref x i := (refStep x i).symm
    rw [show @bit (abstract x u ≠ ref x u) (Classical.propDecidable _) = 1 from if_pos hb]
    unfold bit
    split
    · exact le_rfl
    · rename_i hn
      exact (hn ⟨i,hi,hit⟩).elim
  · rw [show @bit (abstract x u ≠ ref x u) (Classical.propDecidable _) = 0 from if_neg hb]
    unfold bit
    split <;> norm_num

theorem zero_residual_recovers_exact_commutation (L : (i : ℕ) → Fin i → ℝ) (cut : ℕ → Bool) :
    ∀ i, propagated (fun _ => 0) L cut i = 0 := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    rw [propagated]
    have hh (j : Fin i) := ih j.val j.isLt
    simp [hh]

def chainError (ε L : ℝ) : ℕ → ℝ
  | 0 => ε
  | n+1 => ε + L * chainError ε L n

theorem chain_geometric_error_bound (ε L : ℝ) (n : ℕ) :
    chainError ε L n = ε * ∑ j ∈ Finset.range (n+1), L^j := by
  induction n with
  | zero => simp [chainError]
  | succ n ih =>
    have hs : (∑ j ∈ Finset.range (n+1+1), L^j) =
        L * (∑ j ∈ Finset.range (n+1), L^j) + 1 := by
      rw [Finset.sum_range_succ']
      simp only [pow_zero, pow_succ', ← Finset.mul_sum]
    rw [chainError,ih,hs]
    ring

theorem scalar_chain_error_bound_sharp (ε : ℝ) (he : 0 ≤ ε) :
    |chainError ε 2 2| = 7*ε := by
  norm_num [chainError]
  rw [abs_of_nonneg (by linarith)]
  ring

/-- Actual affine executions witness equality and have the stipulated residuals. -/
theorem affine_chain_attains_bound (ε : ℝ) (he : 0 ≤ ε) :
    ∃ a h : ℕ → ℝ, h 0 = 0 ∧ (∀ i, h (i+1) = 2*h i) ∧
      |a 0 - h 0| = ε ∧ (∀ i, |a (i+1) - 2*a i| = ε) ∧
      |a 2 - h 2| = 7*ε := by
  refine ⟨chainError ε 2, fun _ => 0, rfl, ?_, ?_, ?_, ?_⟩
  · intro i
    ring
  · simpa only [chainError,sub_zero] using abs_of_nonneg he
  · intro i
    rw [chainError,add_sub_cancel_right,abs_of_nonneg he]
  · simpa only [sub_zero] using scalar_chain_error_bound_sharp ε he

theorem equality_for_discrete_error_lt_one {H : Type*} [DecidableEq H]
    (x y : H) (B : ℝ) (bound : bit (x ≠ y) ≤ B) (small : B < 1) : x = y := by
  by_contra h
  have e : bit (x ≠ y) = 1 := if_pos h
  rw [e] at bound
  exact (not_lt_of_ge bound) small

end
end RSE.Representation
