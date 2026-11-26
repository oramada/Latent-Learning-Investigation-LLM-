import RSE.Representation.RepresentationSpec
import RSE.Advanced.AbstractionComposition

open scoped BigOperators
namespace RSE.Representation
open Advanced
noncomputable section
attribute [local instance] Classical.propDecidable

/-- The region containing the queried node must contain its relevant parents.
Choosing its ancestor closure counts only errors that can reach the output. -/
theorem first_composition_error_witness {H : Type*} {n : ℕ}
    (parents : Fin n → Finset (Fin n))
    (earlier : ∀ i j, j ∈ parents i → j < i)
    (R : Finset (Fin n)) (closed : ∀ i ∈ R, parents i ⊆ R)
    (ref approx : Fin n → H)
    (f g : (i : Fin n) → (↥(parents i) → H) → H)
    (h₁ : ∀ i, ref i = f i (fun j => ref j.val))
    (h₂ : ∀ i, approx i = g i (fun j => approx j.val))
    (u : Fin n) (hu : u ∈ R) (bad : approx u ≠ ref u) :
    ∃ i ∈ R, g i (fun j => ref j.val) ≠ f i (fun j => ref j.val) := by
  let errors := R.filter (fun i => approx i ≠ ref i)
  have he : errors.Nonempty := ⟨u,Finset.mem_filter.mpr ⟨hu,bad⟩⟩
  let i := errors.min' he
  obtain ⟨hi,hbad⟩ := Finset.mem_filter.mp (Finset.min'_mem errors he)
  refine ⟨i,hi,?_⟩
  have heq (j : ↥(parents i)) : approx j.val = ref j.val := by
    by_contra hn
    have hm : j.val ∈ errors := Finset.mem_filter.mpr ⟨closed i hi j.property,hn⟩
    exact (not_le_of_gt (earlier i j.val j.property)) (Finset.min'_le _ _ hm)
  intro eq
  apply hbad
  rw [h₂ i, h₁ i, funext heq, eq]

theorem bounded_union {Ω I : Type*} [Fintype Ω] (law : Law Ω) (R : Finset I)
    (bad : Ω → I → Prop) :
    expect law (fun x => bit (∃ i ∈ R, bad x i)) ≤
      min 1 (∑ i ∈ R, expect law (fun x => bit (bad x i))) := by
  apply le_min
  · exact (expect_mono _ fun _ => bit_le_one _).trans_eq (expect_const _ 1)
  · have h (x : Ω) : bit (∃ i ∈ R, bad x i) ≤ ∑ i ∈ R, bit (bad x i) := by
      by_cases hx : ∃ i ∈ R, bad x i
      · obtain ⟨i,hi,hbad⟩ := hx
        exact (by rw [show bit (bad x i) = 1 from if_pos hbad]; exact bit_le_one _ :
          bit (∃ i ∈ R, bad x i) ≤ bit (bad x i)).trans
          (Finset.single_le_sum (fun j _ => bit_nonneg (bad x j)) hi)
      · simp only [bit,hx,if_false]
        exact Finset.sum_nonneg fun j _ => bit_nonneg _
    calc
      _ ≤ expect law (fun x => ∑ i ∈ R, bit (bad x i)) := expect_mono _ h
      _ = _ := by
        simp only [expect, Finset.mul_sum]
        exact Finset.sum_comm

theorem composition_error_union_bound {Ω H : Type*} [Fintype Ω] {n : ℕ} (law : Law Ω)
    (parents : Fin n → Finset (Fin n)) (earlier : ∀ i j, j ∈ parents i → j < i)
    (R : Finset (Fin n)) (closed : ∀ i ∈ R, parents i ⊆ R)
    (ref approx : Ω → Fin n → H)
    (f g : Ω → (i : Fin n) → (↥(parents i) → H) → H)
    (h₁ : ∀ x i, ref x i = f x i (fun j => ref x j.val))
    (h₂ : ∀ x i, approx x i = g x i (fun j => approx x j.val))
    (u : Fin n) (hu : u ∈ R) :
    expect law (fun x => bit (approx x u ≠ ref x u)) ≤ min 1
      (∑ i ∈ R, expect law (fun x => @bit
        (g x i (fun j => ref x j.val) ≠ f x i (fun j => ref x j.val))
        (Classical.propDecidable _))) := by
  let B (x : Ω) (i : Fin n) := g x i (fun j => ref x j.val) ≠ f x i (fun j => ref x j.val)
  refine le_trans ?_ (bounded_union law R B)
  apply expect_mono
  intro x
  by_cases hb : approx x u ≠ ref x u
  · have he : ∃ i ∈ R, B x i := first_composition_error_witness parents earlier R closed
      (ref x) (approx x) (f x) (g x) (h₁ x) (h₂ x) u hu hb
    rw [show bit (approx x u ≠ ref x u) = 1 from if_pos hb]
    unfold bit
    split
    · exact le_rfl
    · rename_i hf
      exact (hf he).elim
  · rw [show bit (approx x u ≠ ref x u) = 0 from if_neg hb]
    unfold bit
    split <;> norm_num

theorem oracle_routed_composition_exact {H : Type*} {n : ℕ}
    (parents : Fin n → Finset (Fin n)) (earlier : ∀ i j, j ∈ parents i → j < i)
    (ref approx : Fin n → H) (f g : (i : Fin n) → (↥(parents i) → H) → H)
    (refStep : ∀ i, ref i = f i (fun j => ref j.val))
    (actualStep : ∀ i, approx i = g i (fun j => approx j.val))
    (covered : ∀ i, g i (fun j => ref j.val) = f i (fun j => ref j.val)) :
    approx = ref := by
  funext i
  by_contra hb
  obtain ⟨j,_,hj⟩ := first_composition_error_witness parents earlier Finset.univ
    (fun i _ => Finset.subset_univ (parents i)) ref approx f g refStep actualStep i (by simp) hb
  exact hj (covered j)

theorem conditional_step_success_product_bound (mass : ℕ → ℝ) (ε : ℝ)
    (start : mass 0 = 1) (he : 0 ≤ 1-ε)
    (conditional : ∀ j, (1-ε) * mass j ≤ mass (j+1)) (m : ℕ) :
    (1-ε)^m ≤ mass m := by
  induction m with
  | zero => simp [start]
  | succ m ih =>
    rw [pow_succ']
    exact (mul_le_mul_of_nonneg_left ih he).trans (conditional m)

theorem composition_product_bound_sharp_example :
    ((1:ℚ)-1/10)^2 = 81/100 := by norm_num

theorem perfect_primitive_recall_chance_composition {A : Type*} [Fintype A] [AddCommGroup A]
    [DecidableEq A] :
    ∃ (primitive recalled : A → A → A) (execute : A → A) (route : A → A),
      (∀ x y, recalled x y = primitive x y) ∧
      probability A (fun x => x = execute x) = Latent.chance A ∧
      (∀ x, route x = primitive x 0 ∧ route x = x) := by
  refine ⟨(·+·),(·+·),fun _ => 0,fun x => x+0,fun _ _ => rfl,?_,fun x => ⟨rfl,add_zero x⟩⟩
  exact probability_eq_single 0

theorem uncovered_primitive_audit_counterexample :
    ∃ f g : Bool → Bool, f false = g false ∧ f true ≠ g true :=
  ⟨id,fun _ => false,rfl,by decide⟩

theorem counterfactual_outcomes_imply_diagnosis {I O : Type*} (observed : O)
    (reference approximate : I → O) (winner : I)
    (unique : ∀ i, reference i = observed ↔ i = winner)
    (correct : ∀ i, approximate i = reference i) :
    ∀ i, approximate i = observed ↔ i = winner := by
  intro i
  rw [correct i,unique]

end
end RSE.Representation
