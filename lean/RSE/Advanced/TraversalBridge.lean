import RSE.Advanced.WindowGeometry
import RSE.Serialization
import RSE.LatentWorld
import Mathlib.Data.List.Lex

namespace RSE.Advanced

-- The ID is an injective public index, encoded as a single reserved-word
-- payload. Unary strings keep this example independent of tokenizer APIs.
def forestId (n : Nat) : Sense := String.mk (List.replicate n 'r')

theorem forestId_injective : Function.Injective forestId := by
  intro a b h
  have he := congrArg (fun s : String => s.toList.length) h
  simpa [forestId] using he

def rootId (i : Nat) : Sense := forestId (2*i)
def childId (i : Nat) : Sense := forestId (2*i+1)

def rootRecord (x : Nat → String) (i : Nat) : Record :=
  ⟨rootId i, [x i], [childId i]⟩

def childRecord (y : Nat → String) (i : Nat) : Record :=
  ⟨childId i, [y i, "pad"], []⟩

def forestBank (x y : Nat → String) (id : Sense) : Option Record :=
  let n := id.toList.length
  if id = forestId n then
    if n % 2 = 0 then some (rootRecord x (n/2)) else some (childRecord y (n/2))
  else none

theorem root_lookup (x y : Nat → String) (i : Nat) :
    forestBank x y (rootId i) = some (rootRecord x i) := by
  have h : (2*i)/2=i := by omega
  simp [forestBank, rootId, forestId, h]

theorem child_lookup (x y : Nat → String) (i : Nat) :
    forestBank x y (childId i) = some (childRecord y i) := by
  have h : (2*i+1)/2=i := by omega
  have hm : (2*i+1)%2=1 := by omega
  simp [forestBank, childId, forestId, h, hm]

def rootVisit (x : Nat → String) (i : Nat) : Acceptance :=
  ⟨⟨rootId i, none, [i]⟩, rootRecord x i, 1⟩

def childVisit (y : Nat → String) (i : Nat) : Acceptance :=
  ⟨⟨childId i, some (rootId i), [i,0]⟩, childRecord y i, 2⟩

theorem drain_all (bank : Bank) (depth : Nat) (s : Selection) (visits : List Acceptance)
    (fresh : (visited s ++ visits.map (·.candidate.id)).Nodup)
    (fit : (visits.map (·.record.encode.length)).sum ≤ s.remaining)
    (hb : ∀ a ∈ visits, bank a.candidate.id = some a.record)
    (hd : ∀ a ∈ visits, a.depth = depth) :
    let next := drain bank depth s (visits.map (·.candidate))
    next.1.accepted = s.accepted ++ visits ∧
    next.1.remaining = s.remaining - (visits.map (·.record.encode.length)).sum ∧
    next.2 = visits.flatMap (fun a => children a.candidate a.record) := by
  induction visits generalizing s with
  | nil => simp [drain]
  | cons a tail ih =>
    have ha : a.candidate.id ∉ visited s := by
      have hf := (List.nodup_append.mp fresh).2.2
      exact fun h => hf h (by simp)
    have hcost : a.record.encode.length ≤ s.remaining := by
      simp only [List.map_cons, List.sum_cons] at fit
      omega
    have hdep := hd a (by simp)
    have step_eq : step bank depth s a.candidate =
        ({ emitEvent s a.candidate depth .accepted with
          accepted := s.accepted ++ [a]
          remaining := s.remaining - a.record.encode.length }, children a.candidate a.record) := by
      have he : (⟨a.candidate,a.record,depth⟩ : Acceptance) = a := by
        cases a
        simp_all
      simp [step, ha, hb a (by simp), hcost, he]
    let s' : Selection := { emitEvent s a.candidate depth .accepted with
      accepted := s.accepted ++ [a]
      remaining := s.remaining - a.record.encode.length }
    have hn : (visited s' ++ tail.map (·.candidate.id)).Nodup := by
      simpa [visited, s', List.append_assoc] using fresh
    have ht : (tail.map (·.record.encode.length)).sum ≤ s'.remaining := by
      simp only [List.map_cons, List.sum_cons] at fit
      change _ ≤ s.remaining - a.record.encode.length
      omega
    obtain ⟨hs,hr,hq⟩ := ih s' hn ht (fun v hv => hb v (by simp [hv]))
      (fun v hv => hd v (by simp [hv]))
    simp only [List.map_cons, drain, step_eq, List.flatMap_cons]
    change (drain bank depth s' _).1.accepted = _ ∧
      (drain bank depth s' _).1.remaining = _ ∧
      children a.candidate a.record ++ (drain bank depth s' _).2 = _
    rw [hs,hr,hq]
    simp [s', List.append_assoc]
    omega

def rootVisits (x : Nat → String) (d : Nat) := (List.range d).map (rootVisit x)
def childVisits (y : Nat → String) (d : Nat) := (List.range d).map (childVisit y)

theorem root_queue (x : Nat → String) (d : Nat) :
    roots ((List.range d).map rootId) = (rootVisits x d).map (·.candidate) := by
  apply List.ext_getElem?
  intro i
  by_cases h : i < d
  · have hr : (List.range d)[i]? = some i := by
      rw [List.getElem?_eq_getElem (by simpa using h)]
      simp
    simp [roots, rootVisits, rootVisit, List.getElem?_zipIdx, hr]
  · have hr : (List.range d)[i]? = none := List.getElem?_eq_none (by simpa using Nat.le_of_not_gt h)
    simp [roots, rootVisits, List.getElem?_zipIdx, hr]

theorem all_forest_ids_nodup (d : Nat) :
    ((List.range d).map rootId ++ (List.range d).map childId).Nodup := by
  apply List.nodup_append.mpr
  refine ⟨List.Nodup.map (fun a b h => by
      have := forestId_injective h; change 2*a=2*b at this; omega) (List.nodup_range),
    List.Nodup.map (fun a b h => by
      have := forestId_injective h; change 2*a+1=2*b+1 at this; omega) (List.nodup_range), ?_⟩
  intro a ha hb
  obtain ⟨i,_,hi⟩ := List.mem_map.mp ha
  obtain ⟨j,_,hj⟩ := List.mem_map.mp hb
  have he := hi.trans hj.symm
  have h := forestId_injective he
  change 2*i = 2*j+1 at h
  omega

theorem roots_cost_sum (x : Nat → String) (d : Nat) :
    ((rootVisits x d).map (·.record.encode.length)).sum = 7*d := by
  simp [rootVisits, rootVisit, rootRecord, Record.encode, List.map_map, Function.comp_def,
    List.sum_const_nat, Nat.mul_comm]

theorem children_cost_sum (y : Nat → String) (d : Nat) :
    ((childVisits y d).map (·.record.encode.length)).sum = 7*d := by
  simp [childVisits, childVisit, childRecord, Record.encode, List.map_map, Function.comp_def,
    List.sum_const_nat, Nat.mul_comm]

theorem child_queue (x y : Nat → String) (d : Nat) :
    (rootVisits x d).flatMap (fun a => children a.candidate a.record) =
      (childVisits y d).map (·.candidate) := by
  simp only [rootVisits, childVisits, rootVisit, childVisit, children, rootRecord,
    List.flatMap_map, List.map_map, Function.comp_def, List.zipIdx_cons, List.zipIdx_nil, List.map_cons,
    List.map_nil, List.nil_append]
  exact List.map_eq_flatMap.symm

theorem reference_selector_accepts_entire_pair_forest (x y : Nat → String) (d b : Nat)
    (hbudget : 14*d ≤ b) :
    (select (forestBank x y) ((List.range d).map rootId) 2 b).accepted =
      rootVisits x d ++ childVisits y d := by
  unfold select
  rw [root_queue x d]
  let bank := forestBank x y
  let s : Selection := { remaining := b }
  obtain ⟨ha,hr,hq⟩ := drain_all bank 1 s (rootVisits x d)
    (by simpa [visited, s, rootVisits, rootVisit] using (List.nodup_append.mp (all_forest_ids_nodup d)).1)
    (by rw [roots_cost_sum]; change 7*d ≤ b; omega)
    (by intro a h; obtain ⟨i,_,rfl⟩ := List.mem_map.mp h; exact root_lookup x y i)
    (by intro a h; obtain ⟨i,_,rfl⟩ := List.mem_map.mp h; rfl)
  let t := (drain bank 1 s ((rootVisits x d).map (·.candidate))).1
  change t.accepted = _ at ha
  change t.remaining = _ at hr
  have ht : t.accepted = rootVisits x d := ha
  have hf : (visited t ++ (childVisits y d).map (·.candidate.id)).Nodup := by
    unfold visited
    rw [ht]
    simpa [rootVisits, rootVisit, childVisits, childVisit] using all_forest_ids_nodup d
  have hfit : ((childVisits y d).map (·.record.encode.length)).sum ≤ t.remaining := by
    rw [children_cost_sum, hr, roots_cost_sum]
    change 7*d ≤ b-7*d
    omega
  obtain ⟨hb,_,_⟩ := drain_all bank 2 t (childVisits y d) hf hfit
    (by intro a h; obtain ⟨i,_,rfl⟩ := List.mem_map.mp h; exact child_lookup x y i)
    (by intro a h; obtain ⟨i,_,rfl⟩ := List.mem_map.mp h; rfl)
  simp only [layers]
  change (drain bank 2 t (drain bank 1 s _).2).1.accepted = _
  rw [hq, child_queue x y d, hb, ht]

theorem reference_level_pair_order (x y : Nat → String) (d b : Nat) (hb : 14*d ≤ b) :
    traversal .level (select (forestBank x y) ((List.range d).map rootId) 2 b).accepted =
      rootVisits x d ++ childVisits y d :=
  reference_selector_accepts_entire_pair_forest x y d b hb

def treeVisits (x y : Nat → String) (d : Nat) :=
  (List.range d).flatMap fun i => [rootVisit x i, childVisit y i]

private theorem tree_permutation (x y : Nat → String) (is : List Nat) :
    (is.flatMap fun i => [rootVisit x i, childVisit y i]).Perm
      (is.map (rootVisit x) ++ is.map (childVisit y)) := by
  induction is with
  | nil => exact List.Perm.nil
  | cons i is ih =>
    simp only [List.flatMap_cons,List.map_cons,List.cons_append,List.nil_append]
    exact List.Perm.cons _ ((ih.cons _).trans List.perm_middle.symm)

private theorem paths_ordered (x y : Nat → String) (is : List Nat) (hs : is.Pairwise (· < ·)) :
    (is.flatMap fun i => [rootVisit x i, childVisit y i]).Pairwise
      (fun a b => a.candidate.path ≤ b.candidate.path) := by
  rw [List.pairwise_flatMap]
  constructor
  · intro i _
    apply List.pairwise_pair.mpr
    exact le_of_lt (show List.Lex (· < ·) [i] [i,0] from .cons .nil)
  · apply hs.imp
    intro i j hij a ha b hb
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;>
      exact le_of_lt (List.Lex.rel hij)

private theorem path_unique (x y : Nat → String) (d : Nat)
    {a b : Acceptance} (ha : a ∈ treeVisits x y d) (hb : b ∈ treeVisits x y d)
    (he : a.candidate.path = b.candidate.path) : a = b := by
  obtain ⟨i,_,hi⟩ := List.mem_flatMap.mp ha
  obtain ⟨j,_,hj⟩ := List.mem_flatMap.mp hb
  simp only [List.mem_cons,List.not_mem_nil,or_false] at hi hj
  rcases hi with rfl | rfl <;> rcases hj with rfl | rfl <;>
    simp_all [rootVisit, childVisit]

-- A sort by a key is unique on a list whose elements have distinct keys.
private theorem sorted_by_key_eq {A K : Type*} [LinearOrder K] (key : A → K)
    {a b : List A} (hp : a.Perm b) (ha : a.Pairwise (fun u v => key u ≤ key v))
    (hb : b.Pairwise (fun u v => key u ≤ key v))
    (hinj : ∀ u ∈ b, ∀ v ∈ b, key u = key v → u = v) : a = b := by
  have hs₁ : (a.map key).Sorted (· ≤ ·) := by simpa [List.Sorted, List.pairwise_map] using ha
  have hs₂ : (b.map key).Sorted (· ≤ ·) := by simpa [List.Sorted, List.pairwise_map] using hb
  have h := List.eq_of_perm_of_sorted (hp.map key) hs₁ hs₂
  apply List.ext_getElem hp.length_eq
  intro i ha hb
  apply hinj _ (hp.mem_iff.mp (List.getElem_mem ha)) _ (List.getElem_mem hb)
  have he := congrArg (fun ls : List K => ls[i]?) h
  simpa [List.getElem?_eq_getElem ha, List.getElem?_eq_getElem hb] using he

theorem reference_subtree_pair_order (x y : Nat → String) (d b : Nat) (hb : 14*d ≤ b) :
    traversal .tree (select (forestBank x y) ((List.range d).map rootId) 2 b).accepted =
      treeVisits x y d := by
  rw [reference_selector_accepts_entire_pair_forest x y d b hb]
  apply sorted_by_key_eq (fun v => v.candidate.path)
  · exact (traversal_perm .tree _).trans (tree_permutation x y (List.range d)).symm
  · have hs := List.sorted_mergeSort
      (le := fun (a b : Acceptance) => decide (a.candidate.path ≤ b.candidate.path))
      (fun a b c h₁ h₂ => decide_eq_true ((of_decide_eq_true h₁).trans (of_decide_eq_true h₂)))
      (fun a b => by simpa using le_total a.candidate.path b.candidate.path)
      (rootVisits x d ++ childVisits y d)
    have hcore (a b : List Nat) : (@LE.le (List Nat) List.instLE a b) ↔ a ≤ b := by
      change (¬ List.Lex (· < ·) b a) ↔ a ≤ b
      exact (not_lt : ¬ b < a ↔ a ≤ b)
    have hcmp : (fun (a b : Acceptance) => @decide
        (@LE.le (List Nat) List.instLE a.candidate.path b.candidate.path) _) =
        (fun a b => decide (a.candidate.path ≤ b.candidate.path)) := by
      funext a b
      exact decide_eq_decide.mpr (hcore _ _)
    change List.Pairwise _ (List.mergeSort _ _)
    rw [hcmp]
    simpa only [decide_eq_true_eq] using hs
  · exact paths_ordered x y _ List.pairwise_lt_range
  · exact fun _ hu _ hv he => path_unique x y d hu hv he


def pairConfig (x y : Nat → String) (d : Nat) : Config :=
  ⟨forestBank x y, fun _ => (List.range d).map rootId, fun _ => [], 14*d+1⟩

theorem pairConfig_wellFormed (x y : Nat → String) (d : Nat) :
    (pairConfig x y d).WellFormed := by
  intro id rec h
  change forestBank x y id = some rec at h
  dsimp only [forestBank] at h
  split at h
  · rename_i hid
    split at h
    · rename_i hp
      obtain rfl := Option.some.inj h
      change forestId (2*(id.toList.length/2)) = id
      rw [show 2*(id.toList.length/2) = id.toList.length by omega]
      exact hid.symm
    · rename_i hp
      obtain rfl := Option.some.inj h
      change forestId (2*(id.toList.length/2)+1) = id
      rw [show 2*(id.toList.length/2)+1 = id.toList.length by omega]
      exact hid.symm
  · contradiction

def referenceTokens (o : Order) (x y : Nat → String) (d : Nat) : List Token :=
  serialize o (select (forestBank x y) ((List.range d).map rootId) 2 (14*d)).accepted ++ [.eos]

theorem reference_output (o : Order) (x y : Nat → String) (d : Nat) :
    rse (pairConfig x y d) "" 2 (14*d) o = some (referenceTokens o x y d) := by
  have hh : 1 ≤ 14*d+1 := by omega
  simp [rse,pairConfig,referenceTokens,effectiveBudget,hh]

theorem reference_pair_stream_content_equivalence (x y : Nat → String) (d : Nat) :
    (referenceTokens .tree x y d).Perm (referenceTokens .level x y d) :=
  (serialize_token_multiset .tree .level _).append_right _

theorem reference_length (o : Order) (x y : Nat → String) (d : Nat) :
    (referenceTokens o x y d).length = 14*d+1 := by
  unfold referenceTokens
  rw [List.length_append, List.length_singleton, serialize_length, cost,
    reference_selector_accepts_entire_pair_forest x y d (14*d) le_rfl]
  simp only [List.map_append,List.sum_append,roots_cost_sum,children_cost_sum]
  omega

inductive Layout where
  | tree | level

def Layout.order : Layout → Order
  | .tree => .tree
  | .level => .level

def blockIndex (layout : Layout) (i : Fin d) (child : Bool) : Nat :=
  match layout, child with
  | .tree, false => 2*i.val
  | .tree, true => 2*i.val+1
  | .level, false => i.val
  | .level, true => d+i.val

def recordPos (layout : Layout) (i : Fin d) (child : Bool) : Nat :=
  7*blockIndex layout i child+3

private theorem range_at (i : Fin d) : (List.range d)[i.val]? = some i.val := by
  rw [List.getElem?_eq_getElem (by simp)]
  simp

private theorem interleaved_at {A : Type*} (r c : Nat → A) (ls : List Nat) (j i : Nat)
    (h : ls[j]? = some i) :
    (ls.flatMap fun u => [r u,c u])[2*j]? = some (r i) ∧
    (ls.flatMap fun u => [r u,c u])[2*j+1]? = some (c i) := by
  induction ls generalizing j with
  | nil => simp at h
  | cons a ls ih =>
    cases j with
    | zero =>
      have he : a = i := Option.some.inj h
      subst a
      exact ⟨rfl,rfl⟩
    | succ j =>
      have he : 2*(j+1) = 2*j+1+1 := by omega
      rw [he]
      simpa only [List.flatMap_cons,List.cons_append,List.nil_append,List.getElem?_cons_succ]
        using ih j h

private theorem block_at_visit (layout : Layout) (x y : Nat → String) (i : Fin d) (side : Bool) :
    (traversal layout.order (select (forestBank x y) ((List.range d).map rootId) 2 (14*d)).accepted)[blockIndex layout i side]? =
      some (if side then childVisit y i.val else rootVisit x i.val) := by
  cases layout
  · rw [Layout.order, reference_subtree_pair_order x y d (14*d) le_rfl]
    obtain ⟨hm,hc⟩ := interleaved_at (rootVisit x) (childVisit y) (List.range d)
      i.val i.val (range_at i)
    cases side
    · exact hm
    · exact hc
  · rw [Layout.order, reference_level_pair_order x y d (14*d) le_rfl]
    cases side
    · change (rootVisits x d ++ childVisits y d)[i.val]? = some (rootVisit x i.val)
      rw [List.getElem?_append_left (by simp [rootVisits])]
      simp [rootVisits, range_at]
    · change (rootVisits x d ++ childVisits y d)[d+i.val]? = some (childVisit y i.val)
      rw [List.getElem?_append_right (by simp [rootVisits])]
      simp [rootVisits, childVisits, range_at, Nat.add_comm]

private theorem block_length (a : Acceptance)
    (h : (∃ x i, a = rootVisit x i) ∨ ∃ y i, a = childVisit y i) :
    a.record.encode.length = 7 := by
  rcases h with ⟨x,i,rfl⟩ | ⟨y,i,rfl⟩ <;> rfl

private theorem visit_shape (o : Order) (x y : Nat → String) (d : Nat)
    (a : Acceptance) (ha : a ∈ traversal o (select (forestBank x y) ((List.range d).map rootId) 2 (14*d)).accepted) :
    (∃ x i, a = rootVisit x i) ∨ ∃ y i, a = childVisit y i := by
  have h := (traversal_perm o _).mem_iff.mp ha
  rw [reference_selector_accepts_entire_pair_forest x y d (14*d) le_rfl] at h
  rcases List.mem_append.mp h with h | h
  · obtain ⟨i,_,e⟩ := List.mem_map.mp h
    exact Or.inl ⟨x,i,e.symm⟩
  · obtain ⟨i,_,e⟩ := List.mem_map.mp h
    exact Or.inr ⟨y,i,e.symm⟩

private theorem flat_block_at {A B : Type*} (block : A → List B) (ls : List A)
    (hlen : ∀ a ∈ ls, (block a).length = 7) (j t : Nat) (ht : t < 7) :
    (ls.flatMap block)[7*j+t]? = (ls[j]?).bind (fun a => (block a)[t]?) := by
  induction ls generalizing j with
  | nil => rfl
  | cons a ls ih =>
    have ha := hlen a (by simp)
    cases j with
    | zero =>
      simp only [Nat.mul_zero, Nat.zero_add, List.flatMap_cons, List.getElem?_cons_zero,
        Option.some_bind]
      rw [List.getElem?_append_left (by omega)]
    | succ j =>
      simp only [List.flatMap_cons,List.getElem?_cons_succ]
      rw [List.getElem?_append_right (by omega), ha]
      have he : 7*(j+1)+t-7 = 7*j+t := by omega
      rw [he]
      exact ih (fun a ha => hlen a (by simp [ha])) j

theorem reference_block_token (layout : Layout) (x y : Nat → String) (i : Fin d)
    (side : Bool) (offset : Nat) (ho : offset < 7) :
    (referenceTokens layout.order x y d)[7*blockIndex layout i side+offset]? =
      ((if side then childRecord y i.val else rootRecord x i.val).encode)[offset]? := by
  unfold referenceTokens serialize
  have hi : blockIndex layout i side < 2*d := by
    have h := i.isLt
    cases layout <;> cases side <;> simp [blockIndex] <;> omega
  have hlen : ∀ a ∈ traversal layout.order
        (select (forestBank x y) ((List.range d).map rootId) 2 (14*d)).accepted,
        a.record.encode.length = 7 := fun a ha => block_length a (visit_shape _ _ _ _ a ha)
  have hflat := flat_block_at (fun (a : Acceptance) => a.record.encode) _ hlen (blockIndex layout i side) offset ho
  rw [block_at_visit] at hflat
  have hl : 7*blockIndex layout i side+offset <
      (serialize layout.order (select (forestBank x y) ((List.range d).map rootId) 2 (14*d)).accepted).length := by
    rw [serialize_length, cost, reference_selector_accepts_entire_pair_forest x y d (14*d) le_rfl]
    simp only [List.map_append,List.sum_append,roots_cost_sum,children_cost_sum]
    omega
  rw [List.getElem?_append_left (by simpa only [serialize] using hl)]
  cases side <;> exact hflat

theorem reference_value_at (layout : Layout) (x y : Nat → String) (i : Fin d) (side : Bool) :
    (referenceTokens layout.order x y d)[recordPos layout i side]? =
      some (.word (if side then y i.val else x i.val)) := by
  unfold recordPos
  rw [reference_block_token layout x y i side 3 (by decide)]
  cases side <;> rfl

theorem reference_level_zero_pair_hit (d W : Nat) (hw : W ≤ 7*d) (i : Fin d) :
    hitProbability (14*d+1) W (recordPos .level i false) (recordPos .level i true) = 0 := by
  apply span_exceeds_window_zero
  simp [recordPos, blockIndex]
  omega

theorem hit_positive_of_window (L W l r : Nat) (h : ∃ s : Starts L W, containsSpan W s.val l r) :
    0 < hitProbability L W l r := by
  unfold hitProbability probability
  rw [mean_bit_count]
  apply div_pos _ (card_pos_real _)
  obtain ⟨s,hs⟩ := h
  have hn : 0 < (Finset.univ.filter (fun s : Starts L W => containsSpan W s.val l r)).card :=
    Finset.card_pos.mpr ⟨s,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hs⟩⟩
  exact_mod_cast hn

theorem reference_subtree_positive_pair_hit (d W : Nat) (hw₁ : 14 ≤ W) (hw₂ : W ≤ 7*d)
    (i : Fin d) :
    0 < hitProbability (14*d+1) W (recordPos .tree i false) (recordPos .tree i true) := by
  apply hit_positive_of_window
  apply containing_window_at_left
  · omega
  · have hi := i.isLt
    simp [recordPos, blockIndex]
    omega
  · simp [recordPos,blockIndex]
    omega

end RSE.Advanced
