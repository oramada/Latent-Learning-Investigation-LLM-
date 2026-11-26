import RSE.Advanced.GraphDifferenceWorld
import RSE.Advanced.AdaptiveLabels
import RSE.Advanced.AdaptiveOracle

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

def componentAssignment [Add A] (P : Setoid V) (base : V → A) (shift : Quotient P → A) : V → A :=
  fun v => base v + shift (component P v)

theorem difference_query_known_iff_connected [AddCommGroup A] [Nontrivial A]
    (P : Setoid V) (base : V → A) (u v : V) :
    (∀ shift, difference (componentAssignment P base shift) u v = difference base u v) ↔ P.r u v := by
  classical
  constructor
  · intro h
    by_contra hn
    obtain ⟨a,ha⟩ := exists_ne (0 : A)
    have he : component P u ≠ component P v := fun h => hn (Quotient.exact h)
    have hh := h (fun c => if c = component P u then a else 0)
    simp [difference,componentAssignment,Ne.symm he] at hh
    apply ha
    calc
      a = (base u+a-base v)-(base u-base v) := by abel
      _ = 0 := by rw [hh]; abel
  · intro h shift
    have he : component P u = component P v := Quotient.sound h
    simp only [difference,componentAssignment,he]
    abel

theorem difference_query_bayes_accuracy [AddCommGroup A] [Fintype A] [DecidableEq A]
    (P : Setoid V) [Fintype (Quotient P)] [DecidableEq (Quotient P)] (base : V → A) (u v : V) (y : A) :
    probability (Quotient P → A)
      (fun shift => difference (componentAssignment P base shift) u v = y) =
    @ite ℝ (P.r u v) (Classical.propDecidable _)
      (bit (difference base u v = y)) (Latent.chance A) := by
  classical
  by_cases h : P.r u v
  · rw [if_pos h]
    unfold probability
    have he (s : Quotient P → A) : difference (componentAssignment P base s) u v =
        difference base u v := by
      have he : component P u = component P v := Quotient.sound h
      simp only [difference,componentAssignment,he]
      abel
    simp_rw [he]
    exact mean_const _ _
  · rw [if_neg h]
    let shift (a : A) : (Quotient P → A) ≃ (Quotient P → A) :=
      Equiv.piCongrRight (fun c => if c = component P u then Equiv.addRight a else Equiv.refl A)
    apply probability_of_translation _ shift
    intro a ω
    have hn : component P v ≠ component P u := fun e => h (Quotient.exact e.symm)
    simp [shift,componentAssignment,difference,hn]
    abel

theorem same_entropy_different_transfer : (5*4+1*0 : Nat) > 3*2+3*2 := by decide

def graphQueryScore [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype V]
    (P : Setoid V) [Fintype (Quotient P)] [DecidableEq (Quotient P)]
    (base : V → A) (pairs : Law (V × V)) (predict : V × V → A) : ℝ :=
  expect pairs (fun q => probability (Quotient P → A)
    (fun z => difference (componentAssignment P base z) q.1 q.2 = predict q))

theorem graph_partition_fixed_risk [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype V]
    (P : Setoid V) [Fintype (Quotient P)] [DecidableEq (Quotient P)]
    (base : V → A) (pairs : Law (V × V)) :
    (∀ predict, graphQueryScore P base pairs predict ≤
      graphQueryScore P base pairs (fun q => difference base q.1 q.2)) ∧
    graphQueryScore P base pairs (fun q => difference base q.1 q.2) =
      Latent.chance A + (1-Latent.chance A) * Information.mass pairs (fun q => P.r q.1 q.2) := by
  classical
  constructor
  · intro predict
    apply expect_mono
    intro q
    rw [difference_query_bayes_accuracy, difference_query_bayes_accuracy]
    by_cases h : P.r q.1 q.2
    · rw [if_pos h, if_pos h]
      exact (bit_le_one _).trans_eq (if_pos rfl).symm
    · rw [if_neg h, if_neg h]
  · have he (q : V × V) :
        probability (Quotient P → A)
          (fun z => difference (componentAssignment P base z) q.1 q.2 = difference base q.1 q.2) =
          Latent.chance A + (1-Latent.chance A) * @bit (P.r q.1 q.2) (Classical.propDecidable _) := by
      rw [difference_query_bayes_accuracy]
      by_cases h : P.r q.1 q.2 <;> simp [h,bit]
    unfold graphQueryScore
    simp_rw [he]
    rw [expect_add,expect_const]
    congr 1
    unfold expect Information.mass
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro q _
    by_cases h : P.r q.1 q.2 <;> simp [bit,h,mul_comm]

end
end RSE.Advanced
