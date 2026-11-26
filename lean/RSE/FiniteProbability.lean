import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace RSE

noncomputable section

def mean (α : Type*) [Fintype α] (f : α → ℝ) : ℝ :=
  (∑ x, f x) / Fintype.card α

def bit (p : Prop) [Decidable p] : ℝ := if p then 1 else 0

def probability (α : Type*) [Fintype α] (p : α → Prop) [DecidablePred p] : ℝ :=
  mean α fun x => bit (p x)

theorem card_pos_real (α : Type*) [Fintype α] [Nonempty α] :
    (0 : ℝ) < Fintype.card α := by
  exact_mod_cast Fintype.card_pos (α := α)

theorem mean_congr {α : Type*} [Fintype α] {f g : α → ℝ}
    (h : ∀ x, f x = g x) : mean α f = mean α g := by
  rw [funext h]

theorem mean_equiv {α β : Type*} [Fintype α] [Fintype β] (e : α ≃ β)
    (f : β → ℝ) : mean α (fun x => f (e x)) = mean β f := by
  unfold mean
  rw [Fintype.card_congr e]
  congr 1
  exact Fintype.sum_equiv e _ _ fun _ => rfl

theorem mean_const (α : Type*) [Fintype α] [Nonempty α] (c : ℝ) :
    mean α (fun _ => c) = c := by
  simp [mean, (card_pos_real α).ne', mul_div_cancel_left₀]

theorem mean_add {α : Type*} [Fintype α] (f g : α → ℝ) :
    mean α (fun x => f x + g x) = mean α f + mean α g := by
  simp only [mean, Finset.sum_add_distrib, add_div]

theorem mean_mul_const {α : Type*} [Fintype α] (f : α → ℝ) (c : ℝ) :
    mean α (fun x => f x * c) = mean α f * c := by
  simp only [mean, ← Finset.sum_mul]
  ring

theorem mean_const_mul {α : Type*} [Fintype α] (f : α → ℝ) (c : ℝ) :
    mean α (fun x => c * f x) = c * mean α f := by
  simp only [mean, ← Finset.mul_sum]
  ring

theorem bit_nonneg (p : Prop) [Decidable p] : 0 ≤ bit p := by
  unfold bit
  split <;> norm_num

theorem bit_le_one (p : Prop) [Decidable p] : bit p ≤ 1 := by
  unfold bit
  split <;> norm_num

theorem bit_congr {p q : Prop} [Decidable p] [Decidable q] (h : p ↔ q) :
    bit p = bit q := by
  by_cases hp : p
  · simp [bit, hp, h.mp hp]
  · have hq : ¬ q := fun hq => hp (h.mpr hq)
    simp [bit, hp, hq]

theorem mean_sum {α ι : Type*} [Fintype α] [Fintype ι] (f : α → ι → ℝ) :
    mean α (fun x => ∑ i, f x i) = ∑ i, mean α (fun x => f x i) := by
  unfold mean
  rw [Finset.sum_comm]
  simp only [div_eq_mul_inv, Finset.sum_mul]

theorem mean_mono {α : Type*} [Fintype α] {f g : α → ℝ} (h : ∀ x, f x ≤ g x) :
    mean α f ≤ mean α g :=
  div_le_div_of_nonneg_right (Finset.sum_le_sum fun x _ => h x) (Nat.cast_nonneg _)

theorem mean_comm {α β : Type*} [Fintype α] [Fintype β] (f : α → β → ℝ) :
    mean α (fun x => mean β (f x)) = mean β (fun y => mean α (fun x => f x y)) := by
  simp only [mean, div_eq_mul_inv, ← Finset.sum_mul]
  rw [Finset.sum_comm]
  ring

theorem mean_prod {α β : Type*} [Fintype α] [Fintype β] (f : α → β → ℝ) :
    mean (α × β) (fun p => f p.1 p.2) = mean α (fun x => mean β (f x)) := by
  simp only [mean, Fintype.sum_prod_type, Fintype.card_prod, Nat.cast_mul, div_eq_mul_inv, ← Finset.sum_mul]
  ring

theorem probability_eq_single {α : Type*} [Fintype α] [DecidableEq α] (a : α) :
    probability α (fun x => x = a) = 1 / Fintype.card α := by
  simp [probability, mean, bit]

theorem mean_bit_count {α : Type*} [Fintype α] (p : α → Prop) [DecidablePred p] :
    mean α (fun x => bit (p x)) =
      ((Finset.univ.filter p).card : ℝ) / Fintype.card α := by
  simp [mean, bit, ← Finset.sum_filter]

theorem mean_fin_succ {α : Type*} [Fintype α] (n : Nat) (f : (Fin (n + 1) → α) → ℝ) :
    mean (Fin (n + 1) → α) f =
      mean α (fun x => mean (Fin n → α) (fun xs => f (Fin.cons x xs))) := by
  let e : (α × (Fin n → α)) ≃ (Fin (n + 1) → α) :=
    { toFun := fun p => Fin.cons p.1 p.2
      invFun := fun xs => (xs 0, fun i => xs i.succ)
      left_inv := by intro p; ext <;> simp
      right_inv := by intro xs; funext i; cases i using Fin.cases <;> simp }
  rw [← mean_equiv e f]
  exact mean_prod (fun x xs => f (Fin.cons x xs))

theorem probability_iid_all {α : Type*} [Fintype α] [Nonempty α]
    (p : α → Prop) [DecidablePred p] (n : Nat) :
    probability (Fin n → α) (fun s => ∀ i, p (s i)) = probability α p ^ n := by
  induction n with
  | zero =>
    haveI : Nonempty (Fin 0 → α) := ⟨Fin.elim0⟩
    rw [pow_zero]
    unfold probability
    calc
      _ = mean (Fin 0 → α) (fun _ => 1) := by
        apply mean_congr
        intro s
        exact if_pos (fun i => Fin.elim0 i)
      _ = _ := mean_const _ _
  | succ n ih =>
    unfold probability at ih ⊢
    rw [mean_fin_succ, pow_succ']
    have split : ∀ (x : α) (xs : Fin n → α),
        bit (∀ i, p (Fin.cons (α := fun _ => α) x xs i)) =
          bit (p x) * bit (∀ i, p (xs i)) := by
      intro x xs
      by_cases hx : p x <;> by_cases hs : ∀ i, p (xs i) <;>
        simp [bit, Fin.forall_fin_succ, hx, hs]
    simp_rw [split, mean_const_mul, ih]
    exact mean_mul_const _ _

end
end RSE
