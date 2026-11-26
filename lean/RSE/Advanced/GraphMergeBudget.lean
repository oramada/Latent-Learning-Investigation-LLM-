import RSE.Advanced.AdaptiveGraph
import Mathlib.Data.List.OfFn

namespace RSE.Advanced

noncomputable section

variable {C O : Type*}

private def edgeRel (edges : List (C × C)) (a b : C) : Prop := (a,b) ∈ edges

private def redirectRoot [DecidableEq C] (r : C → C) (oldRoot newRoot : C) (x : C) : C :=
  if r x = oldRoot then newRoot else r x

private theorem redirect_kernel [DecidableEq C] (r : C → C) (u v x y : C) :
    redirectRoot r (r v) (r u) x = redirectRoot r (r v) (r u) y ↔
      r x = r y ∨ (r x = r u ∧ r y = r v) ∨ (r x = r v ∧ r y = r u) := by
  unfold redirectRoot
  by_cases hx : r x = r v <;> by_cases hy : r y = r v <;> simp_all [eq_comm]

private def edgeRoots [DecidableEq C] (edges : List (C × C)) : C → C :=
  edges.foldl (fun r e => redirectRoot r (r e.2) (r e.1)) id

private theorem edgeRoots_kernel [DecidableEq C] (edges : List (C × C)) (a b : C) :
    edgeRoots edges a = edgeRoots edges b ↔ Relation.EqvGen (edgeRel edges) a b := by
  induction edges using List.reverseRecOn generalizing a b with
  | nil =>
    constructor
    · rintro rfl
      exact .refl _
    · intro h
      induction h with
      | rel _ _ h => simp [edgeRel] at h
      | refl => rfl
      | symm _ _ _ ih => exact ih.symm
      | trans _ _ _ _ _ ih₁ ih₂ => exact ih₁.trans ih₂
  | append_singleton edges e ih =>
    rcases e with ⟨u,v⟩
    have hsub {x y : C} (h : Relation.EqvGen (edgeRel edges) x y) :
        Relation.EqvGen (edgeRel (edges ++ [(u,v)])) x y := by
      induction h with
      | rel x y h => exact .rel _ _ (List.mem_append_left _ h)
      | refl => exact .refl _
      | symm _ _ _ ih => exact .symm _ _ ih
      | trans _ _ _ _ _ ih₁ ih₂ => exact .trans _ _ _ ih₁ ih₂
    have hev : Relation.EqvGen (edgeRel (edges ++ [(u,v)])) u v :=
      .rel _ _ (List.mem_append_right _ (by simp))
    simp only [edgeRoots,List.foldl_append,List.foldl_cons,List.foldl_nil]
    change redirectRoot (edgeRoots edges) (edgeRoots edges v) (edgeRoots edges u) a =
      redirectRoot (edgeRoots edges) (edgeRoots edges v) (edgeRoots edges u) b ↔ _
    constructor
    · rw [redirect_kernel]
      rintro (he | ⟨ha,hb⟩ | ⟨ha,hb⟩)
      · exact hsub ((ih a b).mp he)
      · exact .trans _ _ _ (hsub ((ih a u).mp ha))
          (.trans _ _ _ hev (.symm _ _ (hsub ((ih b v).mp hb))))
      · exact .trans _ _ _ (hsub ((ih a v).mp ha))
          (.trans _ _ _ (.symm _ _ hev) (.symm _ _ (hsub ((ih b u).mp hb))))
    · intro h
      induction h with
      | rel x y he =>
        rcases List.mem_append.mp he with he | he
        · exact (redirect_kernel _ _ _ _ _).mpr (Or.inl ((ih x y).mpr (.rel _ _ he)))
        · have hp : (x,y) = (u,v) := List.mem_singleton.mp he
          obtain rfl := congrArg Prod.fst hp
          obtain rfl := congrArg Prod.snd hp
          exact (redirect_kernel _ _ _ _ _).mpr (Or.inr (Or.inl ⟨rfl,rfl⟩))
      | refl => rfl
      | symm _ _ _ ih => exact ih.symm
      | trans _ _ _ _ _ ih₁ ih₂ => exact ih₁.trans ih₂

private theorem redirect_image [Fintype C] [DecidableEq C] (r : C → C) (u v : C)
    (h : r u ≠ r v) :
    Finset.univ.image (redirectRoot r (r v) (r u)) = (Finset.univ.image r).erase (r v) := by
  ext x
  simp only [Finset.mem_image,Finset.mem_univ,true_and,Finset.mem_erase]
  constructor
  · rintro ⟨y,hy⟩
    unfold redirectRoot at hy
    split at hy
    · exact ⟨hy ▸ h,⟨u,hy⟩⟩
    · exact ⟨hy ▸ ‹r y ≠ r v›,⟨y,hy⟩⟩
  · rintro ⟨hne,y,rfl⟩
    exact ⟨y,if_neg hne⟩

private theorem edgeRoots_budget [Fintype C] [DecidableEq C] (edges : List (C × C)) :
    Fintype.card C ≤ (Finset.univ.image (edgeRoots edges)).card + edges.length := by
  induction edges using List.reverseRecOn with
  | nil => simp [edgeRoots]
  | append_singleton edges e ih =>
    obtain ⟨u,v⟩ := e
    simp only [List.length_append,List.length_singleton,edgeRoots,List.foldl_append,List.foldl_cons,
      List.foldl_nil]
    change Fintype.card C ≤
      (Finset.univ.image (redirectRoot (edgeRoots edges) (edgeRoots edges v) (edgeRoots edges u))).card +
        (edges.length + 1)
    by_cases h : edgeRoots edges u = edgeRoots edges v
    · have he : redirectRoot (edgeRoots edges) (edgeRoots edges v) (edgeRoots edges u) =
          edgeRoots edges := by
        funext x
        unfold redirectRoot
        split
        · rename_i hx
          exact h.trans hx.symm
        · rfl
      rw [he]
      omega
    · rw [redirect_image _ _ _ h, Finset.card_erase_of_mem
        (Finset.mem_image.mpr ⟨v,Finset.mem_univ _,rfl⟩)]
      omega

/-- Every exact-label path induces a coarsening with a loss of at most one
initial component per paid action. -/
theorem merged_components_budget [Fintype C] [DecidableEq C] (edge : O → C × C)
    (plan : Plan O k) [Fintype (Quotient (mergedComponents edge plan))] :
    Fintype.card C ≤ Fintype.card (Quotient (mergedComponents edge plan)) + k := by
  let edges := List.ofFn (fun i => edge (plan i))
  let r := edgeRoots edges
  have hkernel (a b : C) : r a = r b ↔ (mergedComponents edge plan).r a b := by
    rw [show r a = r b ↔ Relation.EqvGen (edgeRel edges) a b from edgeRoots_kernel _ _ _]
    have he : edgeRel edges = (fun u v => ∃ i, edge (plan i) = (u,v)) := by
      funext x y
      apply propext
      exact List.mem_ofFn
    change _ ↔ Relation.EqvGen (fun u v => ∃ i, edge (plan i) = (u,v)) a b
    rw [he]
  let f (x : C) : ↑(Finset.univ.image r) := ⟨r x,Finset.mem_image.mpr ⟨x,Finset.mem_univ _,rfl⟩⟩
  let lift : Quotient (mergedComponents edge plan) → ↑(Finset.univ.image r) :=
    Quotient.lift f (fun a b h => Subtype.ext ((hkernel a b).mpr h))
  have hl : Function.Surjective lift := by
    rintro ⟨y,hy⟩
    obtain ⟨x,_,rfl⟩ := Finset.mem_image.mp hy
    exact ⟨Quotient.mk _ x,rfl⟩
  have hb := edgeRoots_budget edges
  rw [show edges.length = k from List.length_ofFn] at hb
  have hc := Fintype.card_le_of_surjective lift hl
  rw [Fintype.card_coe] at hc
  change Fintype.card C ≤ (Finset.univ.image r).card + k at hb
  omega

/-- Any coarsening with at most k lost components is reachable with the complete
pair oracle, using one edge from each nonrepresentative to its representative. -/
theorem every_coarsening_reachable [Fintype C] [Nonempty C] (P : Setoid C)
    [Fintype (Quotient P)] (k : Nat) (h : Fintype.card C ≤ Fintype.card (Quotient P) + k) :
    ∃ plan : Plan (C × C) k, mergedComponents id plan = P := by
  classical
  let mk : C → Quotient P := Quotient.mk P
  let repr : Quotient P → C := fun q => Classical.choose (Quotient.mk_surjective q)
  have hk (q : Quotient P) : mk (repr q) = q := Classical.choose_spec (Quotient.mk_surjective q)
  let r : C → C := repr ∘ mk
  have hr (x : C) : mk (r x) = mk x := hk (mk x)
  let e : {x // r x = x} ≃ Quotient P := {
    toFun := fun x => mk x.val
    invFun := fun q => ⟨repr q, congrArg repr (hk q)⟩
    left_inv := fun x => Subtype.ext x.property
    right_inv := hk }
  let Other := {x // r x ≠ x}
  let n := Fintype.card Other
  let iother : Other ≃ Fin n := Fintype.equivFin Other
  have hn : n ≤ k := by
    have hc := Fintype.card_congr e
    have he := Fintype.card_subtype_compl (fun x => r x = x)
    change n = _ at he
    omega
  let w := Classical.choice ‹Nonempty C›
  let plan (i : Fin k) : C × C :=
    if hi : i.val < n then
      let x := (iother.symm ⟨i.val,hi⟩).val
      (x,r x)
    else (w,w)
  have hp (x : C) : (mergedComponents id plan).r x (r x) := by
    by_cases hx : r x = x
    · rw [hx]
    · let j := iother ⟨x,hx⟩
      refine .rel _ _ ⟨⟨j.val,j.isLt.trans_le hn⟩, ?_⟩
      change plan ⟨j.val,j.isLt.trans_le hn⟩ = _
      simp only [plan,dif_pos j.isLt,show (⟨j.val,j.isLt⟩ : Fin n) = j from rfl]
      rw [show iother.symm j = ⟨x,hx⟩ from iother.symm_apply_apply _]
  refine ⟨plan, Setoid.ext fun x y => ?_⟩
  constructor
  · intro hxy
    induction hxy with
    | rel x y he =>
      obtain ⟨i,hi⟩ := he
      change plan i = (x,y) at hi
      unfold plan at hi
      split at hi
      · have h₁ := congrArg Prod.fst hi
        have h₂ := congrArg Prod.snd hi
        dsimp at h₁ h₂
        rw [← h₁, ← h₂]
        exact Quotient.exact (hr _).symm
      · have h₁ := congrArg Prod.fst hi
        have h₂ := congrArg Prod.snd hi
        dsimp at h₁ h₂
        rw [← h₁, ← h₂]
    | refl => exact P.refl _
    | symm _ _ _ ih => exact P.symm ih
    | trans _ _ _ _ _ ih₁ ih₂ => exact P.trans ih₁ ih₂
  · intro hxy
    have he : r x = r y := congrArg repr (Quotient.sound hxy)
    exact .trans _ _ _ (hp x) (.symm _ _ (he ▸ hp y))

theorem complete_pair_oracle_reachable_iff [Fintype C] [Nonempty C] (P : Setoid C) (k : Nat) :
    (∃ plan : Plan (C × C) k, mergedComponents id plan = P) ↔
      Fintype.card C ≤ Nat.card (Quotient P) + k := by
  classical
  constructor
  · rintro ⟨plan,rfl⟩
    letI : Fintype (Quotient (mergedComponents id plan)) := Fintype.ofFinite _
    rw [Nat.card_eq_fintype_card]
    exact merged_components_budget id plan
  · intro h
    letI : Fintype (Quotient P) := Fintype.ofFinite _
    rw [Nat.card_eq_fintype_card] at h
    exact every_coarsening_reachable P k h

/-- The complete pair oracle attains the maximum weighted coverage over exactly
the coarsenings allowed by the component-count budget. -/
theorem adaptive_merge_coarsening_characterization [Fintype C] [DecidableEq C] [Nonempty C]
    [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype Q]
    (query : Q → C × C) (law : Law Q) (base : Q → A) (k : Nat) :
    let value := fun P : Setoid C => knownChanceValue law (fun q => P.r (query q).1 (query q).2)
      (Latent.chance A)
    let score := adaptiveScore (pairOracle (A := A) id) (graphReward query law base) k
    ∃ P : Setoid C, Fintype.card C ≤ Nat.card (Quotient P) + k ∧
      (∀ R : Setoid C, Fintype.card C ≤ Nat.card (Quotient R) + k → value R ≤ value P) ∧
      (∀ policy, score policy ≤ value P) ∧ ∃ policy, score policy = value P := by
  dsimp only
  let p := best (graphPlanValue A id query law (k := k))
  let P := mergedComponents id p
  refine ⟨P, (complete_pair_oracle_reachable_iff P k).mp ⟨p,rfl⟩, ?_, ?_⟩
  · intro R hR
    obtain ⟨r,hr⟩ := (complete_pair_oracle_reachable_iff R k).mpr hR
    subst R
    exact best_ge (graphPlanValue A id query law) r
  · exact adaptive_merge_optimality id query law base k

end
end RSE.Advanced
