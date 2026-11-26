import RSE.Advanced.GraphMergeBudget
import Mathlib.Data.Finset.Sort

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

private def increasingPairs {c : Nat} (P : Fin c → Fin c → Prop) : Finset (Fin c × Fin c) := by
  classical
  exact Finset.univ.filter fun p => p.1 < p.2 ∧ P p.1 p.2

@[simp] private theorem mem_increasingPairs {c : Nat} (P : Fin c → Fin c → Prop)
    (p : Fin c × Fin c) : p ∈ increasingPairs P ↔ p.1 < p.2 ∧ P p.1 p.2 := by
  classical simp [increasingPairs]

/-- Each formerly disconnected, unordered pair of initial components contributes
the product of its original sizes, in each direction. -/
def graphMergeGain (s : Fin c → Nat) (P : Setoid (Fin c)) : Nat :=
  ∑ p ∈ increasingPairs P.r, s p.1 * s p.2

def leadingMergePlan (c k : Nat) [NeZero c] : Plan (Fin c × Fin c) k :=
  fun i => if hi : i.val + 1 < c then (0,⟨i.val+1,hi⟩) else (0,0)

theorem leading_merge_relation [NeZero c] (a b : Fin c) :
    (mergedComponents id (leadingMergePlan c k)).r a b ↔
      a = b ∨ a.val < min (k+1) c ∧ b.val < min (k+1) c := by
  have hzero : (0 : Fin c).val < min (k+1) c := by
    simp [Nat.pos_of_ne_zero (NeZero.ne c)]
  constructor
  · intro h
    induction h with
    | rel u v h =>
      obtain ⟨i,hi⟩ := h
      change leadingMergePlan c k i = (u,v) at hi
      unfold leadingMergePlan at hi
      split at hi
      · rename_i hlt
        obtain ⟨hu,hv⟩ := Prod.mk.inj hi
        rw [← hu,← hv]
        exact Or.inr ⟨hzero,by exact lt_min (by change i.val+1 < k+1; omega) hlt⟩
      · obtain ⟨hu,hv⟩ := Prod.mk.inj hi
        exact Or.inl (hu.symm.trans hv)
    | refl => exact Or.inl rfl
    | symm _ _ _ ih => exact ih.elim (fun h => Or.inl h.symm) (fun h => Or.inr h.symm)
    | trans _ _ _ _ _ ih₁ ih₂ =>
      rcases ih₁ with rfl | h₁
      · exact ih₂
      · rcases ih₂ with rfl | h₂
        · exact Or.inr h₁
        · exact Or.inr ⟨h₁.1,h₂.2⟩
  · rintro (rfl | ⟨ha,hb⟩)
    · exact .refl _
    · have star (u : Fin c) (hu : u.val < min (k+1) c) :
          (mergedComponents id (leadingMergePlan c k)).r 0 u := by
        by_cases hz : u = 0
        · subst u
          exact .refl _
        · have hu' : 0 < u.val := by
            exact Nat.pos_of_ne_zero (fun h => hz (Fin.ext h))
          have hk : u.val-1 < k := by omega
          refine .rel _ _ ⟨⟨u.val-1,hk⟩,?_⟩
          have he : u.val-1+1 = u.val := by omega
          change leadingMergePlan c k ⟨u.val-1,hk⟩ = (0,u)
          simp only [leadingMergePlan,he,dif_pos u.isLt]
      exact .trans _ _ _ (.symm _ _ (star a ha)) (star b hb)

private def leastRoot (P : Setoid (Fin c)) (x : Fin c) : Fin c := by
  classical
  let set := Finset.univ.filter fun y => P.r x y
  exact set.min' ⟨x,Finset.mem_filter.mpr ⟨Finset.mem_univ _,P.refl x⟩⟩

private theorem least_root_related (P : Setoid (Fin c)) (x : Fin c) : P.r x (leastRoot P x) := by
  classical
  exact (Finset.mem_filter.mp (Finset.min'_mem _ _)).2

private theorem least_root_le (P : Setoid (Fin c)) {x y : Fin c} (h : P.r x y) :
    leastRoot P x ≤ y := by
  classical
  exact Finset.min'_le _ _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _,h⟩)

private theorem least_root_eq (P : Setoid (Fin c)) {x y : Fin c} (h : P.r x y) :
    leastRoot P x = leastRoot P y :=
  le_antisymm (least_root_le P (P.trans h (least_root_related P y)))
    (least_root_le P (P.trans (P.symm h) (least_root_related P x)))

private theorem least_root_fixed_card (P : Setoid (Fin c)) :
    Nat.card {x // leastRoot P x = x} = Nat.card (Quotient P) := by
  let root : Quotient P → Fin c := Quotient.lift (leastRoot P) fun _ _ => least_root_eq P
  exact Nat.card_congr {
    toFun := fun x => Quotient.mk P x.val
    invFun := fun q => ⟨root q, by
      induction q using Quotient.inductionOn with
      | _ x => exact (least_root_eq P (least_root_related P x)).symm⟩
    left_inv := fun x => Subtype.ext x.property
    right_inv := by
      intro q
      induction q using Quotient.inductionOn with
      | _ x => exact Quotient.sound (P.symm (least_root_related P x)) }

private theorem leading_subset_gain [NeZero c] (s : Fin c → Nat) (hs : Antitone s)
    (P : Setoid (Fin c)) (k : Nat) (hP : c ≤ Nat.card (Quotient P) + k) :
    ∃ S : Finset (Fin c), S.card ≤ min (k+1) c ∧
      graphMergeGain s P ≤ ∑ p ∈ increasingPairs (fun a b => a ∈ S ∧ b ∈ S), s p.1*s p.2 := by
  classical
  let S := insert 0 (Finset.univ.filter fun x : Fin c => leastRoot P x ≠ x)
  have hcz : leastRoot P (0 : Fin c) = 0 := le_antisymm (least_root_le P (P.refl 0)) (Nat.zero_le _)
  have hcard : (Finset.univ.filter fun x : Fin c => leastRoot P x ≠ x).card ≤ k := by
    rw [← Fintype.card_subtype, Fintype.card_subtype_compl, Fintype.card_fin]
    have h := least_root_fixed_card P
    rw [Nat.card_eq_fintype_card] at h
    omega
  refine ⟨S, le_min ((Finset.card_insert_le _ _).trans (Nat.succ_le_succ hcard))
    (by simpa using S.card_le_univ), ?_⟩
  let src := increasingPairs P.r
  let dst := increasingPairs (fun a b => a ∈ S ∧ b ∈ S)
  let f (p : Fin c × Fin c) := (if leastRoot P p.1 = p.1 then 0 else p.1, p.2)
  have hmem (p : Fin c × Fin c) (hp : p ∈ src) : f p ∈ dst := by
    obtain ⟨hlt,hrel⟩ := (mem_increasingPairs _ _).mp hp
    have hb : leastRoot P p.2 ≠ p.2 := fun he =>
      (not_le_of_gt hlt) (he ▸ least_root_le P (P.symm hrel))
    apply (mem_increasingPairs _ _).mpr
    refine ⟨?_,?_,Finset.mem_insert_of_mem (Finset.mem_filter.mpr ⟨Finset.mem_univ _,hb⟩)⟩
    · change (if leastRoot P p.1 = p.1 then 0 else p.1) < p.2
      split
      · exact lt_of_le_of_lt (show (0 : Fin c) ≤ p.1 from Nat.zero_le _) hlt
      · exact hlt
    · change (if leastRoot P p.1 = p.1 then 0 else p.1) ∈ S
      split
      · exact Finset.mem_insert_self _ _
      · exact Finset.mem_insert_of_mem (Finset.mem_filter.mpr ⟨Finset.mem_univ _,‹_›⟩)
  have hf (p : Fin c × Fin c) (hp : p ∈ src) :
      (if (f p).1 = 0 then leastRoot P (f p).2 else (f p).1) = p.1 := by
    have he := least_root_eq P ((mem_increasingPairs _ _).mp hp).2
    by_cases hr : leastRoot P p.1 = p.1
    · simpa [f,hr] using he.symm.trans hr
    · have hz : p.1 ≠ 0 := fun h => hr (by rw [h,hcz])
      simp [f,hr,hz]
  have hinj : Set.InjOn f src := by
    intro p hp q hq h
    have hsecond : (f p).2 = (f q).2 := congrArg Prod.snd h
    exact Prod.ext ((hf p hp).symm.trans ((congrArg (fun z : Fin c × Fin c =>
      if z.1 = 0 then leastRoot P z.2 else z.1) h).trans (hf q hq))) hsecond
  change (∑ p ∈ src, s p.1*s p.2) ≤ ∑ p ∈ dst, s p.1*s p.2
  calc
    _ ≤ ∑ p ∈ src, s (f p).1 * s (f p).2 := by
      apply Finset.sum_le_sum
      intro p _
      apply Nat.mul_le_mul_right
      apply hs
      dsimp only [f]
      split
      · exact Nat.zero_le _
      · exact le_rfl
    _ = ∑ p ∈ src.image f, s p.1*s p.2 := by rw [Finset.sum_image hinj]
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg
      (fun z hz => by obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp hz; exact hmem p hp)
      (fun _ _ _ => Nat.zero_le _)

private theorem increasing_injection_index {n c : Nat} (e : Fin n ↪o Fin c) (i : Fin n) :
    i.val ≤ (e i).val := by
  cases n with
  | zero => exact Fin.elim0 i
  | succ n =>
    induction i using Fin.induction with
    | zero => exact Nat.zero_le _
    | succ j ih =>
      have h : e j.castSucc < e j.succ := e.strictMono (show j.val < j.val + 1 by omega)
      exact Nat.succ_le_of_lt (lt_of_le_of_lt ih h)

private theorem largest_prefix_gain [NeZero c] (s : Fin c → Nat) (hs : Antitone s)
    (S : Finset (Fin c)) (hS : S.card ≤ min (k+1) c) :
    (∑ p ∈ increasingPairs (fun a b => a ∈ S ∧ b ∈ S), s p.1*s p.2) ≤
      graphMergeGain s (mergedComponents id (leadingMergePlan c k)) := by
  classical
  let e := S.orderIsoOfFin rfl
  let initialIndex (i : Fin S.card) : Fin c := ⟨i.val,i.isLt.trans_le (hS.trans (min_le_right _ _))⟩
  let src := increasingPairs (fun a b => a ∈ S ∧ b ∈ S)
  let dst := increasingPairs (mergedComponents id (leadingMergePlan c k)).r
  let f (p : Fin c × Fin c) :=
    if h : p.1 ∈ S ∧ p.2 ∈ S then (initialIndex (e.symm ⟨p.1,h.1⟩), initialIndex (e.symm ⟨p.2,h.2⟩))
    else (0,0)
  have hindex {x : Fin c} (hx : x ∈ S) : initialIndex (e.symm ⟨x,hx⟩) ≤ x := by
    have hi := increasing_injection_index (S.orderEmbOfFin rfl) (e.symm ⟨x,hx⟩)
    change _ ≤ ((e (e.symm ⟨x,hx⟩)).val : Nat) at hi
    rw [e.apply_symm_apply] at hi
    exact hi
  have hdata {p : Fin c × Fin c} (hp : p ∈ src) : p.1 ∈ S ∧ p.2 ∈ S :=
    ((mem_increasingPairs _ _).mp hp).2
  have hf (p) (hp : p ∈ src) :
      f p = (initialIndex (e.symm ⟨p.1,(hdata hp).1⟩),initialIndex (e.symm ⟨p.2,(hdata hp).2⟩)) :=
    dif_pos (hdata hp)
  have hpre : Function.Injective initialIndex := fun a b h => Fin.ext (congrArg (fun i : Fin c => i.val) h)
  have hinj : Set.InjOn f src := by
    intro p hp q hq h
    rw [hf p hp,hf q hq] at h
    exact Prod.ext
      (congrArg Subtype.val (e.symm.injective (hpre (congrArg Prod.fst h))))
      (congrArg Subtype.val (e.symm.injective (hpre (congrArg Prod.snd h))))
  have hdst (p) (hp : p ∈ src) : f p ∈ dst := by
    rw [hf p hp]
    apply (mem_increasingPairs _ _).mpr
    refine ⟨e.symm.strictMono ((mem_increasingPairs _ _).mp hp).1, ?_⟩
    apply (leading_merge_relation _ _).mpr
    exact Or.inr ⟨(e.symm _).isLt.trans_le hS,(e.symm _).isLt.trans_le hS⟩
  change (∑ p ∈ src, s p.1*s p.2) ≤ ∑ p ∈ dst, s p.1*s p.2
  calc
    _ ≤ ∑ p ∈ src, s (f p).1 * s (f p).2 := by
      apply Finset.sum_le_sum
      intro p hp
      rw [hf p hp]
      exact Nat.mul_le_mul (hs (hindex (hdata hp).1)) (hs (hindex (hdata hp).2))
    _ = ∑ p ∈ src.image f, s p.1*s p.2 := by rw [Finset.sum_image hinj]
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg
      (fun z hz => by obtain ⟨p,hp,rfl⟩ := Finset.mem_image.mp hz; exact hdst p hp)
      (fun _ _ _ => Nat.zero_le _)

/-- For sorted sizes, the star on the first min(k+1,c) components maximizes
the number of newly predictable original vertex pairs. -/
theorem uniform_merge_largest_optimal [NeZero c] (s : Fin c → Nat) (hs : Antitone s)
    (P : Setoid (Fin c)) (k : Nat) (hP : c ≤ Nat.card (Quotient P) + k) :
    graphMergeGain s P ≤ graphMergeGain s (mergedComponents id (leadingMergePlan c k)) := by
  obtain ⟨S,hS,hle⟩ := leading_subset_gain s hs P k hP
  exact hle.trans (largest_prefix_gain s hs S hS)

abbrev SizedGraphVertices (s : Fin c → Nat) := Σ i : Fin c, Fin (s i)

abbrev DistinctOrderedPair (X : Type*) := {p : X × X // p.1 ≠ p.2}

private def componentPairTotal (s : Fin c → Nat) (P : Setoid (Fin c)) : Nat :=
  ∑ p : Fin c × Fin c, @ite Nat (P.r p.1 p.2) (Classical.propDecidable _) (s p.1*s p.2) 0

private theorem component_pair_total_gain (s : Fin c → Nat) (P : Setoid (Fin c)) :
    componentPairTotal s P = (∑ i, s i*s i) + 2*graphMergeGain s P := by
  classical
  let w (p : Fin c × Fin c) := s p.1 * s p.2
  let diag := fun p : Fin c × Fin c => if p.1 = p.2 then w p else 0
  let lo := fun p : Fin c × Fin c => if p.1 < p.2 ∧ P.r p.1 p.2 then w p else 0
  let hi := fun p : Fin c × Fin c => if p.2 < p.1 ∧ P.r p.1 p.2 then w p else 0
  have hd : (∑ p, diag p) = ∑ i, s i * s i := by
    rw [Fintype.sum_prod_type]
    simp [diag,w,eq_comm]
  have hl : (∑ p, lo p) = graphMergeGain s P := by
    unfold graphMergeGain increasingPairs
    rw [Finset.sum_filter]
  have hh : (∑ p, hi p) = ∑ p, lo p := by
    apply Fintype.sum_equiv (Equiv.prodComm (Fin c) (Fin c))
    intro p
    have hre : P.r p.1 p.2 ↔ P.r p.2 p.1 := ⟨P.symm,P.symm⟩
    simp only [hi,lo,w,Equiv.prodComm_apply, Prod.swap]
    rw [hre,mul_comm]
  calc
    _ = ∑ p, (diag p + lo p + hi p) := by
      apply Finset.sum_congr rfl
      rintro ⟨a,b⟩ _
      rcases lt_trichotomy a b with h | rfl | h
      · simp [diag,lo,hi,w,h,h.ne,not_lt_of_gt h]
      · simp [diag,lo,hi,w]
        exact fun h => (h (P.refl a)).elim
      · simp [diag,lo,hi,w,h,Ne.symm h.ne,not_lt_of_gt h]
    _ = _ := by rw [Finset.sum_add_distrib,Finset.sum_add_distrib,hd,hh,hl]; omega

private theorem ordered_pair_mass [Fintype X] [Fintype (DistinctOrderedPair X)]
    [Nonempty (DistinctOrderedPair X)] (P : Setoid X) :
    Information.mass (Information.uniform (DistinctOrderedPair X)) (fun p => P.r p.val.1 p.val.2) =
      ((Finset.univ.filter (fun p : X × X => @ite Prop (P.r p.1 p.2)
        (Classical.propDecidable _) True False)).card - (Fintype.card X) : Nat) /
        (Fintype.card X * (Fintype.card X-1) : ℝ) := by
  classical
  let covered := (Finset.univ : Finset (X × X)).filter fun p => P.r p.1 p.2
  let diagonal := (Finset.univ : Finset (X × X)).filter fun p => p.1 = p.2
  let off := (Finset.univ : Finset (X × X)).filter fun p => p.1 ≠ p.2
  let hits := off.filter fun p => P.r p.1 p.2
  have he : ((Finset.univ : Finset (X × X)).filter fun p =>
      @ite Prop (P.r p.1 p.2) (Classical.propDecidable _) True False) = covered := by
    ext p
    by_cases h : P.r p.1 p.2 <;> simp [covered,h]
  rw [he]
  have hd : diagonal.card = Fintype.card X := by
    rw [← Fintype.card_coe]
    exact Fintype.card_congr {
      toFun := fun p => p.val.1
      invFun := fun x => ⟨(x,x), by simp [diagonal]⟩
      left_inv := by
        intro p
        apply Subtype.ext
        exact Prod.ext rfl ((Finset.mem_filter.mp p.property).2)
      right_inv := fun _ => rfl }
  have hu : diagonal ∪ hits = covered := by
    ext x
    simp only [diagonal,hits,off,covered,Finset.mem_union,Finset.mem_filter,Finset.mem_univ,true_and]
    by_cases h : x.1 = x.2
    · simp [h]
      exact P.refl x.2
    · simp [h]
  have hdis : Disjoint diagonal hits := by
    rw [Finset.disjoint_left]
    intro x hx hy
    exact (Finset.mem_filter.mp (Finset.mem_filter.mp hy).1).2 (Finset.mem_filter.mp hx).2
  have hh : hits.card = covered.card - Fintype.card X := by
    rw [← hu, Finset.card_union_of_disjoint hdis, hd]
    omega
  let E : (DistinctOrderedPair X) ≃ off :=
    Equiv.subtypeEquivRight (fun p => by simp [off])
  have hop : Fintype.card (DistinctOrderedPair X) = Fintype.card X * (Fintype.card X-1) := by
    rw [Fintype.card_congr E,Fintype.card_coe]
    have hcompl : off = diagonalᶜ := by ext p; simp [off,diagonal]
    rw [hcompl,Finset.card_compl,hd,Fintype.card_prod]
    simp [Nat.mul_sub]
  have hf : ((Finset.univ : Finset (DistinctOrderedPair X)).filter
      (fun p => P.r p.val.1 p.val.2)).card = hits.card := by
    rw [← Fintype.card_coe,← Fintype.card_coe]
    exact Fintype.card_congr {
      toFun := fun p => ⟨p.val.val,Finset.mem_filter.mpr
        ⟨(E p.val).property,(Finset.mem_filter.mp p.property).2⟩⟩
      invFun := fun p => ⟨E.symm ⟨p.val,(Finset.mem_filter.mp p.property).1⟩,
        Finset.mem_filter.mpr ⟨Finset.mem_univ _,(Finset.mem_filter.mp p.property).2⟩⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  letI : Nonempty X := ⟨(Classical.choice (inferInstance : Nonempty (DistinctOrderedPair X))).val.1⟩
  rw [Information.uniform_mass,mean_bit_count,hf,hh,hop,Nat.cast_mul,
    Nat.cast_sub (show 1 ≤ Fintype.card X from Fintype.card_pos (α := X))]
  norm_num

private def vertexPartition (s : Fin c → Nat) (P : Setoid (Fin c)) :
    Setoid (SizedGraphVertices s) :=
  ⟨fun x y => P.r x.1 y.1, ⟨fun _ => P.refl _, fun h => P.symm h, fun h j => P.trans h j⟩⟩

private theorem sized_vertex_count (s : Fin c → Nat) :
    Fintype.card (SizedGraphVertices s) = ∑ i, s i := by
  simp [SizedGraphVertices,Fintype.card_sigma]

private theorem sized_covered_count (s : Fin c → Nat) (P : Setoid (Fin c)) :
    ((Finset.univ : Finset (SizedGraphVertices s × SizedGraphVertices s)).filter
      (fun p => @ite Prop (P.r p.1.1 p.2.1) (Classical.propDecidable _) True False)).card =
      componentPairTotal s P := by
  classical
  let e : SizedGraphVertices s × SizedGraphVertices s ≃
      Σ p : (Fin c × Fin c), Fin (s p.1) × Fin (s p.2) := {
    toFun := fun p => ⟨(p.1.1,p.2.1),(p.1.2,p.2.2)⟩
    invFun := fun p => (⟨p.1.1,p.2.1⟩,⟨p.1.2,p.2.2⟩)
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }
  simp only [Finset.card_eq_sum_ones, Finset.sum_filter]
  rw [Fintype.sum_equiv e _ (fun p => if P.r p.1.1 p.1.2 then 1 else 0)
    (fun p => by dsimp only; by_cases h : P.r p.1.1 p.2.1 <;> simp [h,e]),
    Fintype.sum_sigma]
  unfold componentPairTotal
  apply Finset.sum_congr rfl
  intro p _
  by_cases h : P.r p.1 p.2 <;> simp [h,Fintype.card_prod]

private theorem ordered_pairs_from_size (n : Nat) : n*(n-1)+n = n*n := by
  cases n with
  | zero => simp
  | succ n => simp [Nat.mul_succ]

private theorem leading_pair_count [NeZero c] (s : Fin c → Nat) (k : Nat) :
    let chosen := Finset.univ.filter (fun i : Fin c => i.val < min (k+1) c)
    let m := ∑ i ∈ chosen, s i
    componentPairTotal s (mergedComponents id (leadingMergePlan c k)) - (∑ i, s i) =
      m*(m-1) + ∑ i ∈ chosenᶜ, s i*(s i-1) := by
  classical
  dsimp only
  let hi (i : Fin c) := i.val < min (k+1) c
  let chosen := Finset.univ.filter hi
  let m := ∑ i ∈ chosen, s i
  have hn (i : Fin c) : i ∈ chosenᶜ ↔ ¬hi i := by simp [chosen]
  have hs : (∑ i, s i) = m + ∑ i ∈ chosenᶜ, s i := by
    rw [← Finset.union_compl chosen,Finset.sum_union disjoint_compl_right]
  have he : componentPairTotal s (mergedComponents id (leadingMergePlan c k)) =
      m*m + ∑ i ∈ chosenᶜ, s i*s i := by
    calc
      _ = ∑ p : Fin c × Fin c, ((if hi p.1 ∧ hi p.2 then s p.1*s p.2 else 0) +
          (if p.1 = p.2 ∧ ¬hi p.1 then s p.1*s p.2 else 0)) := by
        unfold componentPairTotal
        apply Finset.sum_congr rfl
        rintro ⟨a,b⟩ _
        simp only [leading_merge_relation]
        by_cases hab : a = b
        · subst b
          by_cases ha : hi a <;> simp [hi] at ha <;> simp [hi,ha]
        · by_cases ha : hi a <;> by_cases hb : hi b <;>
            simp [hi] at ha hb <;> simp [hi,hab,ha,hb]
      _ = _ := by
        rw [Finset.sum_add_distrib,Fintype.sum_prod_type,Fintype.sum_prod_type]
        have l : (∑ a : Fin c, ∑ b : Fin c, if hi a ∧ hi b then s a*s b else 0) = m*m := by
          unfold m
          rw [Finset.sum_mul]
          change (∑ a, ∑ b, if hi a ∧ hi b then s a * s b else 0) =
            ∑ a ∈ (Finset.univ.filter hi), s a * (∑ i ∈ chosen, s i)
          rw [Finset.sum_filter]
          apply Finset.sum_congr rfl
          intro a _
          by_cases ha : hi a
          · have hk : a.val < k+1 := lt_of_lt_of_le ha (min_le_left _ _)
            simp [ha,hk,chosen,Finset.mul_sum,Finset.sum_filter,mul_ite]
          · have hk : ¬a.val < k+1 := fun h => ha (lt_min h a.isLt)
            simp [ha,hk]
        have r : (∑ a : Fin c, ∑ b : Fin c,
            if a = b ∧ ¬hi a then s a*s b else 0) = ∑ i ∈ chosenᶜ, s i*s i := by
          have hcomp : chosenᶜ = Finset.univ.filter (fun i : Fin c => ¬hi i) := by ext; simp [hn]
          rw [hcomp,Finset.sum_filter]
          simp [and_comm,ite_and]
        rw [l,r]
  have hrest : (∑ i ∈ chosenᶜ, s i*(s i-1)) + (∑ i ∈ chosenᶜ, s i) =
      ∑ i ∈ chosenᶜ, s i*s i := by
    rw [← Finset.sum_add_distrib]
    simp only [ordered_pairs_from_size]
  change _ = m*(m-1) + ∑ i ∈ chosenᶜ, s i*(s i-1)
  rw [he,hs]
  have hm := ordered_pairs_from_size m
  omega

/-- Exact adaptive accuracy for uniformly sampled distinct ordered vertices.
The original, known differences contribute the public offsets carried by base. -/
theorem uniform_pair_label_curve [NeZero c] [AddCommGroup A] [Fintype A] [DecidableEq A]
    (s : Fin c → Nat) (hs : Antitone s)
    [Fintype (DistinctOrderedPair (SizedGraphVertices s))]
    [Nonempty (DistinctOrderedPair (SizedGraphVertices s))]
    (base : DistinctOrderedPair (SizedGraphVertices s) → A) (k : Nat) :
    let query := fun p : DistinctOrderedPair (SizedGraphVertices s) => (p.val.1.1,p.val.2.1)
    let law := Information.uniform (DistinctOrderedPair (SizedGraphVertices s))
    let score := adaptiveScore (pairOracle (A := A) id) (graphReward query law base) k
    let chosen := Finset.univ.filter (fun i : Fin c => i.val < min (k+1) c)
    let m := ∑ i ∈ chosen, s i
    let v := ∑ i, s i
    let count := m*(m-1) + ∑ i ∈ chosenᶜ, s i*(s i-1)
    let accuracy := Latent.chance A + (1-Latent.chance A) * (count : ℝ) / ((v : ℝ)*(v-1))
    (∀ p, score p ≤ accuracy) ∧ ∃ p, score p = accuracy := by
  classical
  dsimp only
  let Q := DistinctOrderedPair (SizedGraphVertices s)
  let query : Q → Fin c × Fin c := fun p => (p.val.1.1,p.val.2.1)
  let law := Information.uniform Q
  let values := graphPlanValue A id query law (k := k)
  let p₀ := leadingMergePlan c k
  have hv (p : Plan (Fin c × Fin c) k) : values p =
      Latent.chance A + (1-Latent.chance A) *
        ((componentPairTotal s (mergedComponents id p) - ∑ i, s i : Nat) : ℝ) /
          (((∑ i, s i : Nat) : ℝ) * (((∑ i, s i : Nat) : ℝ)-1)) := by
    unfold values graphPlanValue knownChanceValue
    rw [show (fun q : Q => (mergedComponents id p).r (query q).1 (query q).2) =
      (fun q : Q => (vertexPartition s (mergedComponents id p)).r q.val.1 q.val.2) from rfl]
    rw [show law = Information.uniform Q from rfl, ordered_pair_mass, sized_vertex_count]
    rw [show ((Finset.univ : Finset (SizedGraphVertices s × SizedGraphVertices s)).filter
        (fun p' => @ite Prop ((vertexPartition s (mergedComponents id p)).r p'.1 p'.2)
          (Classical.propDecidable _) True False)).card = componentPairTotal s (mergedComponents id p)
        from sized_covered_count s (mergedComponents id p)]
    rw [mul_div_assoc]
  have ho (p : Plan (Fin c × Fin c) k) : values p ≤ values p₀ := by
    have hP := (complete_pair_oracle_reachable_iff (mergedComponents id p) k).mp ⟨p,rfl⟩
    rw [Fintype.card_fin] at hP
    have hg := uniform_merge_largest_optimal s hs (mergedComponents id p) k hP
    have hn : componentPairTotal s (mergedComponents id p) - ∑ i, s i ≤
        componentPairTotal s (mergedComponents id p₀) - ∑ i, s i := by
      rw [component_pair_total_gain,component_pair_total_gain]
      exact Nat.sub_le_sub_right (by dsimp only [p₀]; omega) _
    have hpos : 0 ≤ (((∑ i, s i : Nat) : ℝ) * (((∑ i, s i : Nat) : ℝ)-1)) := by
      haveI : Nonempty (SizedGraphVertices s) :=
        ⟨(Classical.choice (inferInstance : Nonempty Q)).val.1⟩
      have hc : (1:ℝ) ≤ ((∑ i, s i : Nat) : ℝ) := by
        rw [← sized_vertex_count]
        exact_mod_cast Fintype.card_pos (α := SizedGraphVertices s)
      exact mul_nonneg (by positivity) (sub_nonneg.mpr hc)
    rw [hv,hv]
    exact add_le_add_left (div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left (by exact_mod_cast hn) (sub_nonneg.mpr (Latent.chance_le_one A))) hpos) _
  have hbest : values (best values) = values p₀ := le_antisymm (ho _) (best_ge values _)
  have he := adaptive_merge_optimality id query law base k
  dsimp only at he
  rw [show graphPlanValue A id query law (k := k) = values from rfl,hbest,hv] at he
  have hcount := leading_pair_count s k
  dsimp only at hcount
  rw [show p₀ = leadingMergePlan c k from rfl,hcount] at he
  exact he

end
end RSE.Advanced
