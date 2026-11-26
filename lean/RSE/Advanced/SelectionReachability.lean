import RSE.Selection
import Mathlib.Data.List.Enum
import Mathlib.Data.Finset.Union
import Mathlib.Algebra.Order.BigOperators.Group.Finset

open scoped BigOperators

namespace RSE

def presentRecords (bank : Bank) (ids : Finset Sense) : Finset Sense :=
  ids.filter fun id => (bank id).isSome

def bankLinks (bank : Bank) (ids : Finset Sense) : Finset Sense :=
  ids.biUnion fun id => ((bank id).map (fun r => r.links.toFinset)).getD ∅

/-- Vertices with a bank-valid path whose root takes the first definition pass. -/
def reachableRecords (bank : Bank) (ids : List Sense) : Nat → Finset Sense
  | 0 => ∅
  | n+1 => presentRecords bank (ids.toFinset ∪ bankLinks bank (reachableRecords bank ids n))

def recordCost (bank : Bank) (id : Sense) : Nat :=
  ((bank id).map (fun r => r.encode.length)).getD 0

def layerCost (bank : Bank) (ids : List Sense) (n : Nat) : Nat :=
  ∑ id ∈ reachableRecords bank ids n, recordCost bank id

@[simp] private theorem mem_present (bank : Bank) (ids : Finset Sense) (id : Sense) :
    id ∈ presentRecords bank ids ↔ id ∈ ids ∧ ∃ r, bank id = some r := by
  simp [presentRecords, Option.isSome_iff_exists]

@[simp] private theorem mem_bankLinks (bank : Bank) (ids : Finset Sense) (v : Sense) :
    v ∈ bankLinks bank ids ↔ ∃ u ∈ ids, ∃ r, bank u = some r ∧ v ∈ r.links := by
  unfold bankLinks
  rw [Finset.mem_biUnion]
  apply exists_congr
  intro u
  cases h : bank u <;> simp [h]

private theorem present_mono (bank : Bank) : Monotone (presentRecords bank) :=
  fun _ _ h _ hx => (mem_present _ _ _).mpr ⟨h ((mem_present _ _ _).mp hx).1,
    ((mem_present _ _ _).mp hx).2⟩

private theorem bankLinks_mono (bank : Bank) : Monotone (bankLinks bank) := by
  intro s t h x hx
  obtain ⟨u,hu,r,hr,hx⟩ := (mem_bankLinks _ _ _).mp hx
  exact (mem_bankLinks _ _ _).mpr ⟨u,h hu,r,hr,hx⟩

theorem reachable_records_mono (bank : Bank) (ids : List Sense) :
    Monotone (reachableRecords bank ids) := by
  apply monotone_nat_of_le_succ
  intro n
  induction n with
  | zero => exact Finset.empty_subset _
  | succ n ih =>
    apply present_mono
    exact Finset.union_subset_union Finset.Subset.rfl (bankLinks_mono bank ih)

private def queuedIds (queue : List Candidate) : Finset Sense := (queue.map Candidate.id).toFinset
private def selectedIds (s : Selection) : Finset Sense := (visited s).toFinset

private theorem queued_children (p : Candidate) (r : Record) :
    queuedIds (children p r) = r.links.toFinset := by
  ext i
  simp only [queuedIds,children,List.mem_toFinset,List.map_map,Function.comp_apply,List.mem_map,
    List.exists_mem_zipIdx']
  constructor
  · rintro ⟨j,hj,rfl⟩
    exact List.getElem_mem _
  · intro hi
    obtain ⟨j,hj,he⟩ := List.mem_iff_getElem.mp hi
    exact ⟨j,hj,he⟩

private theorem queued_roots (ids : List Sense) : queuedIds (roots ids) = ids.toFinset := by
  ext i
  simp only [queuedIds,roots,List.mem_toFinset,List.map_map,Function.comp_apply,List.mem_map,
    List.exists_mem_zipIdx']
  constructor
  · rintro ⟨j,hj,rfl⟩
    exact List.getElem_mem _
  · intro hi
    obtain ⟨j,hj,he⟩ := List.mem_iff_getElem.mp hi
    exact ⟨j,hj,he⟩

@[simp] private theorem queued_append (a b : List Candidate) :
    queuedIds (a++b) = queuedIds a ∪ queuedIds b := by
  simp [queuedIds,List.toFinset_append]

@[simp] private theorem queued_cons (q : Candidate) (qs : List Candidate) :
    queuedIds (q::qs) = insert q.id (queuedIds qs) := by simp [queuedIds]

private structure BudgetInvariant (bank : Bank) (S : Finset Sense) (s : Selection) : Prop where
  nodup : (visited s).Nodup
  records : ∀ a ∈ s.accepted, bank a.candidate.id = some a.record
  inside : selectedIds s ⊆ S
  total : (∑ id ∈ S,recordCost bank id) ≤ cost s + s.remaining

private theorem cost_by_ids (bank : Bank) (S : Finset Sense) {s : Selection}
    (h : BudgetInvariant bank S s) :
    cost s = ∑ id ∈ selectedIds s, recordCost bank id := by
  rw [selectedIds,List.sum_toFinset _ h.nodup]
  unfold cost visited
  rw [List.map_map]
  congr 1
  apply List.map_congr_left
  intro a ha
  simp [recordCost,h.records a ha]

private theorem step_record_fits (bank : Bank) (S : Finset Sense) (s : Selection)
    (h : BudgetInvariant bank S s) (p : Candidate) (r : Record)
    (hr : bank p.id = some r) (hs : p.id ∈ S) (hf : p.id ∉ visited s) :
    r.encode.length ≤ s.remaining := by
  have hi : insert p.id (selectedIds s) ⊆ S := Finset.insert_subset hs h.inside
  have hn : p.id ∉ selectedIds s := by simpa [selectedIds] using hf
  have hb := Finset.sum_le_sum_of_subset_of_nonneg hi
    (fun i _ _ => Nat.zero_le (recordCost bank i))
  have htotal := h.total
  rw [Finset.sum_insert hn,← cost_by_ids bank S h] at hb
  rw [show recordCost bank p.id = r.encode.length by simp [recordCost,hr]] at hb
  omega

private theorem step_exact (bank : Bank) (S : Finset Sense) (level : Nat) (s : Selection)
    (p : Candidate) (h : BudgetInvariant bank S s)
    (hp : p.id ∈ presentRecords bank S ∨ bank p.id = none) :
    let next := step bank level s p
    BudgetInvariant bank S next.1 ∧
      selectedIds next.1 = selectedIds s ∪ presentRecords bank {p.id} ∧
      queuedIds next.2 = bankLinks bank (selectedIds next.1 \ selectedIds s) := by
  dsimp only
  have hcost := step_cost bank level s p
  have hdup := step_nodup bank level s p h.nodup
  unfold step at hcost hdup ⊢
  split
  · rename_i hv
    have he : selectedIds (emitEvent s p level .duplicate) = selectedIds s := rfl
    refine ⟨⟨h.nodup,h.records,h.inside,h.total⟩, ?_, ?_⟩
    · rw [he]
      apply (Finset.union_eq_left.mpr ?_).symm
      intro i hi
      have hi' : i = p.id := Finset.mem_singleton.mp ((mem_present _ _ _).mp hi).1
      simpa [selectedIds,hi'] using hv
    · simp [he,queuedIds,bankLinks]
  · rename_i hf
    split
    · rename_i hm
      have he : selectedIds (emitEvent s p level .missing) = selectedIds s := rfl
      refine ⟨⟨h.nodup,h.records,h.inside,h.total⟩, ?_, ?_⟩
      · have hn : presentRecords bank {p.id} = ∅ := by
          apply Finset.eq_empty_iff_forall_not_mem.mpr
          intro id hid
          obtain ⟨hid,r,hr⟩ := (mem_present _ _ _).mp hid
          have hid' := Finset.mem_singleton.mp hid
          rw [hid',hm] at hr
          contradiction
        rw [he,hn,Finset.union_empty]
      · simp [he,queuedIds,bankLinks]
    · rename_i r hr
      have hs : p.id ∈ S := by
        rcases hp with hv | he
        · exact ((mem_present _ _ _).mp hv).1
        · simp [hr] at he
      have hfit := step_record_fits bank S s h p r hr hs hf
      simp only [if_neg hf,hr,if_pos hfit] at hcost hdup
      simp only [if_pos hfit]
      let accepted : Selection := {emitEvent s p level .accepted with
        accepted := s.accepted ++ [⟨p,r,level⟩],
        remaining := s.remaining-r.encode.length}
      have he : selectedIds accepted = insert p.id (selectedIds s) := by
        ext id
        simp [accepted,selectedIds,visited,List.toFinset_append,or_comm]
      have hn : p.id ∉ selectedIds s := by simpa [selectedIds] using hf
      have hdiff : selectedIds accepted \ selectedIds s = {p.id} := by
        rw [he]
        ext x
        by_cases hx : x = p.id
        · subst x
          simp [hn]
        · simp [hx]
      refine ⟨⟨hdup,?_,?_,h.total.trans_eq hcost.symm⟩,?_,?_⟩
      · intro a ha
        rcases List.mem_append.mp ha with ha | ha
        · exact h.records _ ha
        · obtain rfl := List.mem_singleton.mp ha
          exact hr
      · change selectedIds accepted ⊆ S
        rw [he]
        exact Finset.insert_subset hs h.inside
      · change selectedIds accepted = _
        rw [he]
        ext x
        by_cases hx : x = p.id
        · subst x
          simp [hr]
        · simp [hx]
      · change queuedIds (children p r) = bankLinks bank (selectedIds accepted \ selectedIds s)
        rw [hdiff,queued_children]
        simp [bankLinks,hr]

private theorem drain_exact (bank : Bank) (S : Finset Sense) (level : Nat)
    (s : Selection) (q : List Candidate) (h : BudgetInvariant bank S s)
    (hq : presentRecords bank (queuedIds q) ⊆ S) :
    let next := drain bank level s q
    BudgetInvariant bank S next.1 ∧
      selectedIds next.1 = selectedIds s ∪ presentRecords bank (queuedIds q) ∧
      queuedIds next.2 = bankLinks bank (selectedIds next.1 \ selectedIds s) := by
  induction q generalizing s with
  | nil => exact ⟨h,by simp [drain,queuedIds,presentRecords],
      by simp [drain,queuedIds,bankLinks]⟩
  | cons p q ih =>
    have hp : p.id ∈ presentRecords bank S ∨ bank p.id = none := by
      cases hr : bank p.id with
      | none => exact Or.inr rfl
      | some r =>
        have hm : p.id ∈ presentRecords bank (queuedIds (p::q)) := by
          simp [hr]
        exact Or.inl ((mem_present _ _ _).mpr ⟨hq hm,⟨r,hr⟩⟩)
    obtain ⟨hs,hmem,hlinks⟩ := step_exact bank S level s p h hp
    let s' := (step bank level s p).1
    let out := drain bank level s' q
    have htail : presentRecords bank (queuedIds q) ⊆ S :=
      (present_mono bank (by simp only [queued_cons]; exact Finset.subset_insert _ _)).trans hq
    obtain ⟨hout,houtmem,houtlinks⟩ := ih s' hs htail
    simp only [drain]
    refine ⟨hout,?_,?_⟩
    · change selectedIds out.1 = _
      rw [houtmem,hmem]
      ext i
      simp only [queued_cons,mem_present,Finset.mem_union,Finset.mem_singleton,Finset.mem_insert]
      tauto
    · change queuedIds ((step bank level s p).2 ++ out.2) = _
      rw [queued_append,hlinks,houtlinks]
      have hm : selectedIds s ⊆ selectedIds s' := by rw [hmem]; exact Finset.subset_union_left
      have ho : selectedIds s' ⊆ selectedIds out.1 := by rw [houtmem]; exact Finset.subset_union_left
      ext i
      simp only [Finset.mem_union,mem_bankLinks,Finset.mem_sdiff]
      constructor
      · rintro (⟨u,⟨hu,hn⟩,r,hr,hi⟩ | ⟨u,⟨hu,hn⟩,r,hr,hi⟩)
        · exact ⟨u,⟨ho hu,hn⟩,r,hr,hi⟩
        · exact ⟨u,⟨hu,fun h' => hn (hm h')⟩,r,hr,hi⟩
      · rintro ⟨u,⟨hu,hn⟩,r,hr,hi⟩
        by_cases hv : u ∈ selectedIds s'
        · exact Or.inl ⟨u,⟨hv,hn⟩,r,hr,hi⟩
        · exact Or.inr ⟨u,⟨hu,hv⟩,r,hr,hi⟩

private theorem next_frontier (bank : Bank) (ids : List Sense) (d : Nat) :
    let before := reachableRecords bank ids d
    let after := reachableRecords bank ids (d+1)
    after ∪ presentRecords bank (bankLinks bank (after \ before)) =
      reachableRecords bank ids (d+2) := by
  dsimp only
  let before := reachableRecords bank ids d
  let after := reachableRecords bank ids (d+1)
  ext i
  constructor
  · intro h
    rcases Finset.mem_union.mp h with h | h
    · exact reachable_records_mono bank ids (Nat.le_succ _) h
    · obtain ⟨hi,hr⟩ := (mem_present _ _ _).mp h
      obtain ⟨u,hu,r,hb,hl⟩ := (mem_bankLinks _ _ _).mp hi
      exact (mem_present _ _ _).mpr
        ⟨Finset.mem_union_right _ ((mem_bankLinks _ _ _).mpr
          ⟨u,(Finset.mem_sdiff.mp hu).1,r,hb,hl⟩),hr⟩
  · intro h
    have h' : i ∈ presentRecords bank (ids.toFinset ∪ bankLinks bank after) := h
    obtain ⟨hi,hr⟩ := (mem_present _ _ _).mp h'
    rcases Finset.mem_union.mp hi with hi | hi
    · exact Finset.mem_union_left _
        ((mem_present _ _ _).mpr ⟨Finset.mem_union_left _ hi,hr⟩)
    · obtain ⟨u,hu,r,hb,hl⟩ := (mem_bankLinks _ _ _).mp hi
      by_cases hbefore : u ∈ before
      · exact Finset.mem_union_left _ ((mem_present _ _ _).mpr
          ⟨Finset.mem_union_right _ ((mem_bankLinks _ _ _).mpr
            ⟨u,hbefore,r,hb,hl⟩),hr⟩)
      · exact Finset.mem_union_right _ ((mem_present _ _ _).mpr
          ⟨(mem_bankLinks _ _ _).mpr ⟨u,Finset.mem_sdiff.mpr ⟨hu,hbefore⟩,r,hb,hl⟩,hr⟩)

private theorem layers_exact (bank : Bank) (ids : List Sense) (S : Finset Sense)
    (fuel d level : Nat) (s : Selection) (q : List Candidate)
    (h : BudgetInvariant bank S s) (hv : selectedIds s = reachableRecords bank ids d)
    (hf : selectedIds s ∪ presentRecords bank (queuedIds q) = reachableRecords bank ids (d+1))
    (hS : reachableRecords bank ids (d+fuel) ⊆ S) :
    selectedIds (layers bank fuel level s q) = reachableRecords bank ids (d+fuel) := by
  induction fuel generalizing d level s q with
  | zero => exact hv
  | succ fuel ih =>
    have hq : presentRecords bank (queuedIds q) ⊆ S := by
      have he : selectedIds s ∪ presentRecords bank (queuedIds q) ⊆ S := by
        rw [hf]
        exact (reachable_records_mono bank ids (by omega)).trans hS
      exact Finset.subset_union_right.trans he
    obtain ⟨hd,hm,hlinks⟩ := drain_exact bank S level s q h hq
    have hm' := hm.trans hf
    have hnext : selectedIds (drain bank level s q).1 ∪
        presentRecords bank (queuedIds (drain bank level s q).2) =
        reachableRecords bank ids (d+1+1) := by
      rw [hlinks,hm',hv]
      exact next_frontier bank ids d
    rw [layers]
    have he : d+fuel.succ = d+1+fuel := by omega
    rw [he] at hS ⊢
    exact ih (d+1) (level+1) _ _ hd hm' hnext hS

/-- With enough budget for all reachable records, the actual selector accepts
exactly the identifiers reachable in the specified number of passes. -/
theorem untruncated_bfs_exact_reachability (bank : Bank) (ids : List Sense)
    (depth budget : Nat) (fit : layerCost bank ids depth ≤ budget) (id : Sense) :
    id ∈ visited (select bank ids depth budget) ↔ id ∈ reachableRecords bank ids depth := by
  let S := reachableRecords bank ids depth
  let blank : Selection := {remaining := budget}
  have h : BudgetInvariant bank S blank :=
    ⟨by simp [blank,visited],by simp [blank],by simp [selectedIds,blank,visited],
      by simpa [blank,cost,layerCost,S] using fit⟩
  have hroot : selectedIds blank ∪ presentRecords bank (queuedIds (roots ids)) =
      reachableRecords bank ids (0+1) := by
    simp [selectedIds,blank,visited,queued_roots,reachableRecords,bankLinks]
  have he := layers_exact bank ids S depth 0 1 blank (roots ids) h rfl hroot
    (show reachableRecords bank ids (0+depth) ⊆ S by simp [S])
  rw [Nat.zero_add] at he
  change selectedIds (select bank ids depth budget) = S at he
  calc
    _ ↔ id ∈ selectedIds (select bank ids depth budget) := List.mem_toFinset.symm
    _ ↔ id ∈ S := by rw [he]

private theorem layers_prefix (bank : Bank) (m n depth : Nat) (s : Selection) (q : List Candidate)
    (hm : m ≤ n) :
    selectedIds (layers bank m depth s q) ⊆ selectedIds (layers bank n depth s q) := by
  induction m generalizing n depth s q with
  | zero =>
    obtain ⟨extra,he,_⟩ := layers_append bank n depth s q
    simp only [layers,selectedIds,visited,he,List.map_append,List.toFinset_append]
    exact Finset.subset_union_left
  | succ m ih =>
    obtain _ | n := n
    · omega
    · simp only [layers]
      exact ih _ _ _ _ (by omega)

/-- A budget sufficient through layer ℓ guarantees its coverage even when
later layers are truncated. -/
theorem layer_cost_sufficient_for_coverage (bank : Bank) (ids : List Sense)
    (ℓ depth budget : Nat) (hlen : ℓ ≤ depth) (fit : layerCost bank ids ℓ ≤ budget)
    (id : Sense) (h : id ∈ reachableRecords bank ids ℓ) :
    id ∈ visited (select bank ids depth budget) := by
  have h' := (untruncated_bfs_exact_reachability bank ids ℓ budget fit id).mpr h
  exact List.mem_toFinset.mp (layers_prefix bank ℓ depth 1 {remaining := budget} (roots ids)
    hlen (List.mem_toFinset.mpr h'))

/-- The bank supplies every record along the path, including its endpoint. -/
inductive RootedBankPath (bank : Bank) (roots : List Sense) : Nat → Sense → Prop where
  | root (id : Sense) (r : Record) :
      id ∈ roots → bank id = some r → RootedBankPath bank roots 1 id
  | link {n : Nat} {u v : Sense} (r s : Record) :
      RootedBankPath bank roots n u → bank u = some r → v ∈ r.links →
      bank v = some s → RootedBankPath bank roots (n+1) v

theorem RootedBankPath.positive {bank : Bank} {ids : List Sense} {n : Nat} {id : Sense}
    (p : RootedBankPath bank ids n id) : 0 < n := by
  cases p <;> omega

theorem reachable_records_iff_bank_path (bank : Bank) (ids : List Sense)
    (depth : Nat) (id : Sense) :
    id ∈ reachableRecords bank ids depth ↔
      ∃ len ≤ depth, RootedBankPath bank ids len id := by
  induction depth generalizing id with
  | zero =>
    simp only [reachableRecords,Finset.not_mem_empty,false_iff]
    rintro ⟨n,hn,hp⟩
    have := hp.positive
    omega
  | succ depth ih =>
    change id ∈ presentRecords bank (ids.toFinset ∪ bankLinks bank (reachableRecords bank ids depth)) ↔ _
    constructor
    · intro h
      obtain ⟨hi,r,hr⟩ := (mem_present _ _ _).mp h
      rcases Finset.mem_union.mp hi with hi | hi
      · exact ⟨1,by omega,.root id r (List.mem_toFinset.mp hi) hr⟩
      · obtain ⟨u,hu,s,hs,he⟩ := (mem_bankLinks _ _ _).mp hi
        obtain ⟨n,hn,hn'⟩ := (ih u).mp hu
        exact ⟨n+1,by omega,.link s r hn' hs he hr⟩
    · rintro ⟨n,hn,path⟩
      apply (mem_present _ _ _).mpr
      cases path with
      | root _ r hmem hlook =>
        exact ⟨Finset.mem_union_left _ (List.mem_toFinset.mpr hmem),r,hlook⟩
      | link r s hpath hlook hmem hlast =>
        exact ⟨Finset.mem_union_right _ ((mem_bankLinks _ _ _).mpr
          ⟨_,(ih _).mpr ⟨_,by omega,hpath⟩,r,hlook,hmem⟩),s,hlast⟩

theorem untruncated_bfs_exact_paths (bank : Bank) (ids : List Sense)
    (depth budget : Nat) (fit : layerCost bank ids depth ≤ budget) (id : Sense) :
    id ∈ visited (select bank ids depth budget) ↔
      ∃ len ≤ depth, RootedBankPath bank ids len id :=
  (untruncated_bfs_exact_reachability bank ids depth budget fit id).trans
    (reachable_records_iff_bank_path bank ids depth id)

end RSE
