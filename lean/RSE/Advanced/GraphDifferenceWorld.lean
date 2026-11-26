import RSE.Advanced.Posterior
import Mathlib.Data.Quot

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

def difference [Sub A] (θ : V → A) (u v : V) : A := θ u - θ v

def SameDifferences [Sub A] (P : Setoid V) (θ base : V → A) : Prop :=
  ∀ u v, P.r u v → difference θ u v = difference base u v

def component {V : Type*} (P : Setoid V) (v : V) : Quotient P := Quotient.mk P v

theorem diff_preserved_iff_shift [AddCommGroup A] (θ base : V → A) (u v : V) :
    difference θ u v = difference base u v ↔ θ u - base u = θ v - base v := by
  unfold difference
  constructor
  · intro h
    calc
      _ = (θ u - θ v - (base u - base v)) + (θ v - base v) := by abel
      _ = _ := by rw [h, sub_self, zero_add]
  · intro h
    calc
      _ = (θ u - base u - (θ v - base v)) + (base u - base v) := by abel
      _ = _ := by rw [h, sub_self, zero_add]

def difference_posterior_component_shifts [AddCommGroup A]
    (P : Setoid V) (base : V → A) :
    {θ : V → A // SameDifferences P θ base} ≃ (Quotient P → A) where
  toFun := fun θ c => θ.val c.out - base c.out
  invFun := fun z => ⟨fun v => base v + z (component P v), by
    intro u v h
    have he : component P u = component P v := Quotient.sound h
    rw [diff_preserved_iff_shift]
    simp [he, add_sub_cancel_left]⟩
  left_inv := by
    intro θ
    apply Subtype.ext
    funext v
    have he : component P (component P v).out = component P v := Quotient.out_eq _
    have hr : P.r (component P v).out v := Quotient.exact he
    have h := (diff_preserved_iff_shift θ.val base _ _).mp (θ.property _ _ hr)
    change base v + (θ.val (component P v).out - base (component P v).out) = θ.val v
    rw [h]
    abel
  right_inv := by
    intro z
    funext c
    have hc : component P c.out = c := Quotient.out_eq _
    change base c.out + z (component P c.out) - base c.out = z c
    simp [hc,add_sub_cancel_left]

theorem difference_posterior_cardinality [AddCommGroup A] [Fintype A]
    (P : Setoid V) (base : V → A) [Fintype (Quotient P)]
    [Fintype {θ : V → A // SameDifferences P θ base}] :
    Fintype.card {θ : V → A // SameDifferences P θ base} =
      Fintype.card A ^ Fintype.card (Quotient P) := by
  classical
  rw [Fintype.card_congr (difference_posterior_component_shifts P base), Fintype.card_fun]

def differenceObserved [Add A] [DecidableEq V] (H : Fin n → Finset V) (θ : V → A) (mask : Fin n → A) :
    Fin n → V → Option A :=
  fun j v => if v ∈ H j then some (θ v + mask j) else none

theorem coobserved_difference [AddCommGroup A] [DecidableEq V] (H : Fin n → Finset V)
    (θ base : V → A) (x y : Fin n → A) (h : differenceObserved H θ x = differenceObserved H base y)
    (j : Fin n) (u v : V) (hu : u ∈ H j) (hv : v ∈ H j) :
    difference θ u v = difference base u v := by
  have h₁ := congrFun (congrFun h j) u
  have h₂ := congrFun (congrFun h j) v
  have he₁ : θ u + x j = base u + y j := by simpa [differenceObserved, hu] using h₁
  have he₂ : θ v + x j = base v + y j := by simpa [differenceObserved, hv] using h₂
  unfold difference
  calc
    θ u - θ v = (θ u+x j)-(θ v+x j) := by abel
    _ = (base u+y j)-(base v+y j) := by rw [he₁,he₂]
    _ = _ := by abel

def graphComponents (H : Fin n → Finset V) : Setoid V :=
  ⟨Relation.EqvGen (fun u v => ∃ j, u ∈ H j ∧ v ∈ H j), ⟨Relation.EqvGen.refl, Relation.EqvGen.symm _ _, Relation.EqvGen.trans _ _ _⟩⟩

theorem difference_graph_supported [AddCommGroup A] [DecidableEq V] (H : Fin n → Finset V)
    (θ base : V → A) (x y : Fin n → A) (h : differenceObserved H θ x = differenceObserved H base y) :
    SameDifferences (graphComponents H) θ base := by
  intro u v hrel
  rw [diff_preserved_iff_shift]
  induction hrel with
  | rel u v hr =>
    obtain ⟨j,hu,hv⟩ := hr
    exact (diff_preserved_iff_shift θ base _ _).mp (coobserved_difference H θ base x y h j u v hu hv)
  | refl => rfl
  | symm _ _ _ ih => exact ih.symm
  | trans _ _ _ _ _ ih₁ ih₂ => exact ih₁.trans ih₂

def graphReindex [AddCommGroup A] (H : Fin n → Finset V) (θ base : V → A) :
    (Fin n → A) ≃ (Fin n → A) :=
  Equiv.piCongrRight fun j =>
    if h : (H j).Nonempty then Equiv.addLeft (θ h.choose - base h.choose) else Equiv.refl A

theorem difference_reindex [AddCommGroup A] [DecidableEq V] (H : Fin n → Finset V)
    (θ base : V → A) (hc : SameDifferences (graphComponents H) θ base) (x : Fin n → A) :
    differenceObserved H θ x = differenceObserved H base (graphReindex H θ base x) := by
  funext j v
  by_cases hv : v ∈ H j
  · have h : (H j).Nonempty := ⟨v,hv⟩
    have he := (diff_preserved_iff_shift θ base _ _).mp
      (hc v h.choose (.rel _ _ ⟨j,hv,h.choose_spec⟩))
    simp [differenceObserved, hv, graphReindex, h]
    convert congrArg (fun z => z + base v + x j) he using 1 <;> abel
  · simp [differenceObserved, hv]

theorem difference_likelihood [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype V] [DecidableEq V]
    (H : Fin n → Finset V) (θ base : V → A) (x : Fin n → A) :
    probability (Fin n → A) (fun y => differenceObserved H θ y = differenceObserved H base x) =
      @ite ℝ (SameDifferences (graphComponents H) θ base) (Classical.propDecidable _)
        (probability (Fin n → A) (fun y => differenceObserved H base y = differenceObserved H base x)) 0 := by
  classical
  by_cases hc : SameDifferences (graphComponents H) θ base
  · rw [if_pos hc]
    unfold probability
    rw [← mean_equiv (graphReindex H θ base)
      (fun y => bit (differenceObserved H base y = differenceObserved H base x))]
    apply mean_congr
    intro y
    apply bit_congr
    change differenceObserved H θ y = differenceObserved H base x ↔ _
    rw [difference_reindex H θ base hc y]
  · rw [if_neg hc]
    unfold probability
    trans mean (Fin n → A) (fun _ => 0)
    · exact mean_congr fun y => if_neg (fun h => hc (difference_graph_supported H θ base y x h))
    · exact mean_const _ _

theorem edge_cycle_consistent [AddCommGroup A] (θ : V → A) (u v w : V) :
    difference θ u v + difference θ v w = difference θ u w := by
  unfold difference
  abel

end
end RSE.Advanced
