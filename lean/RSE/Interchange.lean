import RSE.CausalWorld
import RSE.FiniteProbability

open scoped BigOperators

namespace RSE.Causal

def Activation (h : D → H) := {v : H // ∃ d, h d = v}

def activation (h : D → H) (d : D) : Activation h := ⟨h d, d, rfl⟩

theorem exact_interchange [Nonempty X] (F : X → A ≃ A) (G : X → H → A)
    (h : D → H) (z : D → A) (agree : ∀ x d, G x (h d) = F x (z d)) :
    ∃! α : Activation h → A,
      (∀ d, α (activation h d) = z d) ∧
      (∀ x v, G x v.val = F x (α v)) := by
  obtain ⟨x₀⟩ := ‹Nonempty X›
  let α : Activation h → A := fun v => (F x₀).symm (G x₀ v.val)
  have hα : ∀ d, α (activation h d) = z d := by
    intro d
    simp [α, activation, agree]
  refine ⟨α, ⟨hα, ?_⟩, ?_⟩
  · rintro x ⟨v, d, rfl⟩
    exact (agree x d).trans (congrArg (F x) (hα d).symm)
  · intro β hβ
    funext v
    obtain ⟨v, d, rfl⟩ := v
    exact (hβ.1 d).trans (hα d).symm

noncomputable section

structure Law (A : Type*) [Fintype A] where
  weight : A → ℝ
  nonneg : ∀ a, 0 ≤ weight a
  total : ∑ a, weight a = 1

def Law.expect [Fintype A] (p : Law A) (f : A → ℝ) : ℝ :=
  ∑ a, p.weight a * f a

theorem Law.const [Fintype A] (p : Law A) (c : ℝ) :
    p.expect (fun _ => c) = c := by
  rw [Law.expect, ← Finset.sum_mul, p.total, one_mul]

theorem Law.mono [Fintype A] (p : Law A) {f g : A → ℝ}
    (h : ∀ a, f a ≤ g a) : p.expect f ≤ p.expect g :=
  Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h a) (p.nonneg a)

theorem Law.add [Fintype A] (p : Law A) (f g : A → ℝ) :
    p.expect (fun a => f a + g a) = p.expect f + p.expect g := by
  simp only [Law.expect, mul_add, Finset.sum_add_distrib]

theorem Law.exists_le [Fintype A] (p : Law A) (f : A → ℝ) :
    ∃ a, 0 < p.weight a ∧ f a ≤ p.expect f := by
  classical
  let s := Finset.univ.filter fun a => 0 < p.weight a
  have hsum (g : A → ℝ) : ∑ a ∈ s, p.weight a * g a = p.expect g := by
    rw [Law.expect, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro a _
    split
    · rfl
    · rename_i h
      rw [le_antisymm (le_of_not_gt h) (p.nonneg a), zero_mul]
  have hs : s.Nonempty := by
    by_contra h
    have he := hsum (fun _ => 1)
    simp [Finset.not_nonempty_iff_eq_empty.mp h, p.const] at he
  by_contra hn
  push_neg at hn
  have hlt : ∑ a ∈ s, p.weight a * p.expect f < ∑ a ∈ s, p.weight a * f a := by
    apply Finset.sum_lt_sum_of_nonempty hs
    intro a ha
    have hp := (Finset.mem_filter.mp ha).2
    exact mul_lt_mul_of_pos_left (hn a hp) hp
  rw [hsum, hsum, p.const] at hlt
  exact (lt_irrefl _ hlt)

def swapError [Fintype X] [Fintype D] [DecidableEq A] (px : Law X) (pd : Law D)
    (F : X → A ≃ A) (G : X → H → A) (h : D → H) (z : D → A) : ℝ :=
  px.expect fun x => pd.expect fun d => bit (G x (h d) ≠ F x (z d))

theorem approximate_interchange [Fintype X] [Fintype D] [DecidableEq A]
    (px : Law X) (pd : Law D) (F : X → A ≃ A) (G : X → H → A) (h : D → H) (z : D → A) :
    ∃ α : Activation h → A,
      pd.expect (fun d => bit (α (activation h d) ≠ z d)) ≤ swapError px pd F G h z ∧
      px.expect (fun x => pd.expect (fun d => bit (G x (h d) ≠
        F x (α (activation h d))))) ≤ 2 * swapError px pd F G h z := by
  obtain ⟨x₀, _, hx₀⟩ := px.exists_le
    (fun x => pd.expect fun d => bit (G x (h d) ≠ F x (z d)))
  let α : Activation h → A := fun v => (F x₀).symm (G x₀ v.val)
  have he d : α (activation h d) = z d ↔ G x₀ (h d) = F x₀ (z d) := by
    simp only [α, activation]
    exact (F x₀).symm_apply_eq
  have hdecode : pd.expect (fun d => bit (α (activation h d) ≠ z d)) ≤
      swapError px pd F G h z := by
    convert hx₀ using 1
    congr 1
    funext d
    exact bit_congr (not_congr (he d))
  refine ⟨α, hdecode, ?_⟩
  calc
    _ ≤ px.expect (fun x => pd.expect (fun d => bit (G x (h d) ≠ F x (z d))) +
        pd.expect (fun d => bit (α (activation h d) ≠ z d))) := by
      apply px.mono
      intro x
      rw [← pd.add]
      apply pd.mono
      intro d
      by_cases h1 : G x (h d) = F x (z d)
      · by_cases h2 : α (activation h d) = z d
        · simp [bit, h1, h2]
        · rw [show bit (G x (h d) ≠ F x (z d)) = 0 from if_neg (not_not_intro h1),
            show bit (α (activation h d) ≠ z d) = 1 from if_pos h2, zero_add]
          exact bit_le_one _
      · rw [show bit (G x (h d) ≠ F x (z d)) = 1 from if_pos h1]
        exact (bit_le_one _).trans (le_add_of_nonneg_right (bit_nonneg _))
    _ ≤ _ := by
      rw [px.add, px.const]
      change swapError px pd F G h z + _ ≤ _
      linarith

theorem donor_independent_baseline [Fintype X] [Fintype D] [Fintype A] [DecidableEq A]
    (px : Law X) (pd : Law D) (F : X → A ≃ A) (z : D → A) (guess : X → A)
    (balance : ∀ a, pd.expect (fun d => bit (z d = a)) = 1 / Fintype.card A) :
    px.expect (fun x => pd.expect (fun d => bit (F x (z d) = guess x))) =
      1 / Fintype.card A := by
  have h (x : X) (d : D) : F x (z d) = guess x ↔ z d = (F x).symm (guess x) :=
    (F x).apply_eq_iff_eq_symm_apply
  simp only [bit, h] at balance ⊢
  simp_rw [balance]
  exact px.const _

theorem base_independent_baseline [Fintype X] [Fintype D] [Fintype A] [DecidableEq A]
    (px : Law X) (pd : Law D) (F : X → A ≃ A) (z : D → A) (guess : D → A)
    (balancedRoot : ∀ input target, px.expect (fun x => bit (F x input = target)) =
      1 / Fintype.card A) :
    pd.expect (fun d => px.expect (fun x => bit (F x (z d) = guess d))) =
      1 / Fintype.card A := by
  simp_rw [balancedRoot]
  exact pd.const _


theorem balanced_root_uniform [Fintype A] [DecidableEq A] (g : Gate A) (input target : A) :
    mean A (fun sibling => bit (g.eval input sibling = target)) = 1 / Fintype.card A := by
  let e : A ≃ A := Equiv.ofBijective (fun sibling => g.eval input sibling) (g.varyRight input)
  exact (mean_equiv e (fun a => bit (a = target))).trans (probability_eq_single target)

-- Independent fair bits can become equal after pair-dependent filtering.
-- The additive response (xor) then becomes constant on selected pairs.
theorem selected_pairs_change_target :
    (Finset.univ.filter (fun p : Bool × Bool => p.1 = p.2)).card = 2 ∧
    (Finset.univ.filter (fun p : Bool × Bool => Bool.xor p.1 p.2 = false)).card = 2 ∧
    (∀ x d : Bool, x = d → Bool.xor x d = false) := by decide

end
end RSE.Causal
