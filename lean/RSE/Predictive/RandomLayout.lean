import RSE.Advanced.ObservationInformation
import Mathlib.Data.Fintype.Perm
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Data.Finset.Powerset

open scoped BigOperators

namespace RSE.Predictive

open Advanced

noncomputable section

abbrev CardinalSets (V : Type*) (r : Nat) := {s : Finset V // s.card = r}

private def subsetCardEquiv [DecidableEq V] (window : Finset V) (r : Nat) :
    {s : CardinalSets V r // s.val ⊆ window} ≃ ↑(window.powersetCard r) where
  toFun s := ⟨s.val.val,Finset.mem_powersetCard.mpr ⟨s.property,s.val.property⟩⟩
  invFun s := ⟨⟨s.val,(Finset.mem_powersetCard.mp s.property).2⟩,
    (Finset.mem_powersetCard.mp s.property).1⟩
  left_inv _ := rfl
  right_inv _ := rfl

private theorem uniform_subset_inside [Fintype V] [DecidableEq V] (r : Nat) (window : Finset V) :
    eventProbability (CardinalSets V r) (fun e => e.val ⊆ window) =
      (Nat.choose window.card r : ℝ) / Nat.choose (Fintype.card V) r := by
  classical
  rw [event_probability_eq,probability,mean_bit_count]
  have he : Fintype.card (CardinalSets V r) = Nat.choose (Fintype.card V) r := by
    let e : CardinalSets V r ≃ ↑((Finset.univ : Finset V).powersetCard r) :=
      (show CardinalSets V r ≃ {x : CardinalSets V r // x.val ⊆ Finset.univ} from
        { toFun := fun x => ⟨x,Finset.subset_univ _⟩
          invFun := Subtype.val
          left_inv := fun _ => rfl
          right_inv := fun _ => rfl }).trans (subsetCardEquiv Finset.univ r)
    rw [Fintype.card_congr e,Fintype.card_coe,Finset.card_powersetCard,Finset.card_univ]
  have hf : ((Finset.univ : Finset (CardinalSets V r)).filter fun e => e.val ⊆ window).card =
      Nat.choose window.card r := by
    rw [← Fintype.card_coe]
    let e : ↑((Finset.univ : Finset (CardinalSets V r)).filter fun e => e.val ⊆ window) ≃
        {s : CardinalSets V r // s.val ⊆ window} :=
      Equiv.subtypeEquivRight (fun s => by simp)
    rw [Fintype.card_congr (e.trans (subsetCardEquiv window r)),Fintype.card_coe,Finset.card_powersetCard]
  rw [he,hf]

private theorem equal_card_permutation [Fintype V] [DecidableEq V] (s t : Finset V) (h : s.card = t.card) :
    ∃ p : Equiv.Perm V, s.map p.toEmbedding = t := by
  classical
  let e : ↥s ≃ ↥t := Fintype.equivOfCardEq (by simpa)
  refine ⟨e.extendSubtype,?_⟩
  ext x
  constructor
  · intro hx
    obtain ⟨y,hy,rfl⟩ := Finset.mem_map.mp hx
    exact e.extendSubtype_mem y hy
  · intro hx
    let y := e.symm ⟨x,hx⟩
    exact Finset.mem_map.mpr ⟨y.val,y.property,
      (e.extendSubtype_apply_of_mem _ y.property).trans
        (congrArg Subtype.val (e.apply_symm_apply ⟨x,hx⟩))⟩

private def permuteSets [DecidableEq V] (σ : Equiv.Perm V) (r : Nat) :
    CardinalSets V r ≃ CardinalSets V r where
  toFun t := ⟨t.val.map σ.toEmbedding,by simp [t.property]⟩
  invFun t := ⟨t.val.map σ.symm.toEmbedding,by simp [t.property]⟩
  left_inv t := by
    apply Subtype.ext
    change (t.val.map σ.toEmbedding).map σ.symm.toEmbedding = t.val
    rw [Finset.map_map]
    have h : σ.toEmbedding.trans σ.symm.toEmbedding = Function.Embedding.refl V := by ext; simp
    rw [h,Finset.map_refl]
  right_inv t := by
    apply Subtype.ext
    change (t.val.map σ.symm.toEmbedding).map σ.toEmbedding = t.val
    rw [Finset.map_map]
    have h : σ.symm.toEmbedding.trans σ.toEmbedding = Function.Embedding.refl V := by ext; simp
    rw [h,Finset.map_refl]

/-- For a fixed window, a uniform random permutation sends the required
identities to a uniformly sampled set of slots of the same size. -/
theorem uniform_permutation_hyperedge_probability [Fintype V] [DecidableEq V]
    (edge window : Finset V) :
    eventProbability (Equiv.Perm V) (fun σ => edge.map σ.toEmbedding ⊆ window) =
      (Nat.choose window.card edge.card : ℝ) / Nat.choose (Fintype.card V) edge.card := by
  classical
  let S := CardinalSets V edge.card
  letI : Nonempty S := ⟨⟨edge,rfl⟩⟩
  let visible (e : S) (σ : Equiv.Perm V) :=
    @bit (e.val.map σ.toEmbedding ⊆ window) (Classical.propDecidable _)
  have hc (e : S) : mean (Equiv.Perm V) (visible e) =
      mean (Equiv.Perm V) (visible ⟨edge,rfl⟩) := by
    obtain ⟨ρ,hρ⟩ := equal_card_permutation edge e.val e.property.symm
    let E : Equiv.Perm V ≃ Equiv.Perm V :=
      { toFun := fun σ => ρ.trans σ
        invFun := fun σ => ρ.symm.trans σ
        left_inv := by intro σ; ext z; simp
        right_inv := by intro σ; ext z; simp }
    rw [← mean_equiv E (visible ⟨edge,rfl⟩)]
    apply mean_congr
    intro σ
    have he : e.val.map σ.toEmbedding = edge.map (ρ.trans σ).toEmbedding := by
      rw [← hρ,Finset.map_map]
      rfl
    change @bit (e.val.map σ.toEmbedding ⊆ window) (Classical.propDecidable _) =
      @bit (edge.map (ρ.trans σ).toEmbedding ⊆ window) (Classical.propDecidable _)
    rw [he]
  change mean (Equiv.Perm V) (visible ⟨edge,rfl⟩) = _
  calc
    _ = mean S (fun e => mean (Equiv.Perm V) (visible e)) := by simp_rw [hc,mean_const]
    _ = mean (Equiv.Perm V) (fun σ => mean S (fun e => visible e σ)) := mean_comm _
    _ = _ := by
      have hv (σ : Equiv.Perm V) : mean S (fun e => visible e σ) =
          (Nat.choose window.card edge.card : ℝ) / Nat.choose (Fintype.card V) edge.card :=
        (mean_equiv (permuteSets σ edge.card)
          (fun e => @bit (e.val ⊆ window) (Classical.propDecidable _))).trans
          (uniform_subset_inside edge.card window)
      simp_rw [hv,mean_const]

def equalSlotScore [Fintype V] [DecidableEq V] [Fintype E] [Fintype W]
    (edges : E → Finset V) (windows : W → Finset V) (ew : Law E) (ww : Law W)
    (σ : Equiv.Perm V) : ℝ := by
  classical
  exact expect ww fun j => expect ew fun i =>
    @bit ((edges i).map σ.toEmbedding ⊆ windows j) (Classical.propDecidable _)

theorem random_layout_expected_score [Fintype V] [DecidableEq V] [Fintype E] [Fintype W]
    (edges : E → Finset V) (windows : W → Finset V) (ew : Law E) (ww : Law W) :
    mean (Equiv.Perm V) (equalSlotScore edges windows ew ww) =
      expect ww (fun j => expect ew (fun i => (Nat.choose (windows j).card (edges i).card : ℝ) /
        Nat.choose (Fintype.card V) (edges i).card)) := by
  classical
  unfold equalSlotScore expect
  simp only [Finset.mul_sum,mean_sum,mean_const_mul]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro i _
  have h := uniform_permutation_hyperedge_probability (edges i) (windows j)
  exact congrArg (fun x => ww.weight j * (ew.weight i * x)) h

/-- A partial placement leaves a bijection on the remaining identities and
slots. A previously misplaced identity makes the completion test false. -/
theorem conditional_expected_score_partial_layout [Fintype V] [DecidableEq V]
    (misplaced : Bool) (remainingRequired remainingWindow : Finset V) :
    eventProbability (Equiv.Perm V) (fun σ =>
      misplaced = false ∧ remainingRequired.map σ.toEmbedding ⊆ remainingWindow) =
      if misplaced then 0 else
        (Nat.choose remainingWindow.card remainingRequired.card : ℝ) /
          Nat.choose (Fintype.card V) remainingRequired.card := by
  cases misplaced
  · simp only [Bool.false_eq_true,if_false]
    calc
      _ = eventProbability (Equiv.Perm V) (fun σ =>
          remainingRequired.map σ.toEmbedding ⊆ remainingWindow) :=
        event_probability_congr (fun _ => by simp)
      _ = _ := uniform_permutation_hyperedge_probability remainingRequired remainingWindow
  · simp [eventProbability,probability,bit,mean_const]

end
end RSE.Predictive
