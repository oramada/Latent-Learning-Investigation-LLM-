import RSE.Predictive.Accessibility
import Mathlib.Data.List.Permutation
import Mathlib.Data.List.Lex
import Mathlib.Data.String.Basic

namespace RSE.Predictive

abbrev Blocks := List Acceptance

def layoutKey (l : Blocks) : List Sense := l.map (·.candidate.id)

abbrev keyLess (a b : Blocks) : Prop := List.Lex (· < ·) (layoutKey a) (layoutKey b)

theorem key_less_irrefl (a : Blocks) : ¬ keyLess a a := by
  change ¬ @LT.lt (List Sense) (inferInstanceAs (LinearOrder (List Sense))).toLT _ _
  exact lt_irrefl _

theorem key_less_trans {a b c : Blocks} (h : keyLess a b) (h' : keyLess b c) :
    keyLess a c := by
  change @LT.lt (List Sense) (inferInstanceAs (LinearOrder (List Sense))).toLT _ _
  exact lt_trans (show @LT.lt (List Sense) (inferInstanceAs (LinearOrder (List Sense))).toLT _ _ from h)
    (show @LT.lt (List Sense) (inferInstanceAs (LinearOrder (List Sense))).toLT _ _ from h')

def prefer (score : Blocks → ℚ) (a b : Blocks) : Blocks :=
  if score b < score a ∨ (score a = score b ∧ keyLess a b) then a else b

def bestLayout (score : Blocks → ℚ) (initial : Blocks) : List Blocks → Blocks
  | [] => initial
  | a :: rest => prefer score a (bestLayout score initial rest)

theorem best_layout_member (score : Blocks → ℚ) (initial : Blocks) (candidates : List Blocks) :
    bestLayout score initial candidates ∈ initial :: candidates := by
  induction candidates with
  | nil => simp [bestLayout]
  | cons a rest ih =>
    rw [bestLayout,prefer]
    split
    · simp
    · simpa [or_assoc,or_left_comm] using
        (List.mem_cons_of_mem a ih : bestLayout score initial rest ∈ a :: initial :: rest)

theorem best_layout_beats (score : Blocks → ℚ) (initial : Blocks) (candidates : List Blocks)
    (x : Blocks) (h : x ∈ initial :: candidates) :
    score x ≤ score (bestLayout score initial candidates) ∧
      (score x = score (bestLayout score initial candidates) →
        ¬keyLess x (bestLayout score initial candidates)) := by
  induction candidates generalizing x with
  | nil =>
    obtain rfl := List.mem_singleton.mp h
    exact ⟨le_rfl,fun _ => key_less_irrefl _⟩
  | cons a rest ih =>
    let b := bestLayout score initial rest
    have hx : x = a ∨ x ∈ initial :: rest := by
      simpa only [List.mem_cons,or_assoc,or_left_comm] using h
    have f (v : Blocks) (hv : v ∈ initial :: rest) :
        score v ≤ score b ∧ (score v = score b → ¬keyLess v b) := ih v hv
    change score x ≤ score (prefer score a b) ∧
      (score x = score (prefer score a b) → ¬keyLess x (prefer score a b))
    unfold prefer
    split
    · rename_i ha
      rcases hx with rfl | hx
      · exact ⟨le_rfl,fun _ => key_less_irrefl _⟩
      · obtain ⟨hb,hkey⟩ := f x hx
        rcases ha with hlt | ⟨he,hlt⟩
        · exact ⟨hb.trans hlt.le,fun h => (hlt.not_le (h.symm.trans_le hb)).elim⟩
        · exact ⟨hb.trans_eq he.symm,fun h h' => hkey (h.trans he) (key_less_trans h' hlt)⟩
    · rename_i ha
      rcases hx with rfl | hx
      · exact ⟨le_of_not_gt (fun h => ha (.inl h)),
          fun h h' => ha (.inr ⟨h,h'⟩)⟩
      · exact f x hx

def adjacentSwaps : Blocks → List Blocks
  | a :: b :: rest =>
    (b :: a :: rest) :: (adjacentSwaps (b::rest)).map (a::·)
  | _ => []

theorem adjacent_swap_perm (l x : Blocks) (h : x ∈ adjacentSwaps l) : x.Perm l := by
  induction l generalizing x with
  | nil => simp [adjacentSwaps] at h
  | cons a tail ih =>
    cases tail with
    | nil => simp [adjacentSwaps] at h
    | cons b rest =>
      simp only [adjacentSwaps,List.mem_cons,List.mem_map] at h
      rcases h with rfl | ⟨y,hy,rfl⟩
      · exact .swap _ _ _
      · exact (ih y hy).cons a

def improvingMove (score : Blocks → ℚ) (l : Blocks) : Blocks :=
  bestLayout score l (adjacentSwaps l)

theorem move_perm (score : Blocks → ℚ) (l : Blocks) : (improvingMove score l).Perm l := by
  rcases List.mem_cons.mp (best_layout_member score l (adjacentSwaps l)) with he | he
  · rw [show improvingMove score l = l from he]
  · exact adjacent_swap_perm l _ he

theorem move_ge_neighbor (score : Blocks → ℚ) (l x : Blocks) (h : x ∈ l :: adjacentSwaps l) :
    score x ≤ score (improvingMove score l) :=
  (best_layout_beats score l _ x h).1

def localSearch (score : Blocks → ℚ) : Nat → Blocks → Blocks
  | 0, l => l
  | n+1, l =>
    let next := improvingMove score l
    if score l < score next then localSearch score n next else l

theorem local_search_perm (score : Blocks → ℚ) (fuel : Nat) (l : Blocks) :
    (localSearch score fuel l).Perm l := by
  induction fuel generalizing l with
  | zero => exact .refl _
  | succ n ih =>
    simp only [localSearch]
    split
    · exact (ih _).trans (move_perm score l)
    · exact .refl _

theorem local_search_score (score : Blocks → ℚ) (fuel : Nat) (l : Blocks) :
    score l ≤ score (localSearch score fuel l) := by
  induction fuel generalizing l with
  | zero => exact le_rfl
  | succ n ih =>
    simp only [localSearch]
    split
    · exact (le_of_lt ‹_›).trans (ih _)
    · exact le_rfl

def degreeOrder (blocks : Blocks) : Blocks :=
  let ids := layoutKey blocks
  let deg (a : Acceptance) := (a.record.links.filter ids.contains).eraseDups.length
  blocks.mergeSort (fun a b => decide (deg a > deg b ∨
      (deg a = deg b ∧ a.candidate.id ≤ b.candidate.id)))

private def bfsIDs (links : Sense → List Sense) : Nat → List Sense → List Sense → List Sense
  | 0, _, _ => []
  | _+1, [], [] => []
  | n+1, [], u::us =>
    let next := us.filter (links u).contains
    u :: bfsIDs links n next (us.filter (!next.contains ·))
  | n+1, u::pending, unused =>
    let next := unused.filter (links u).contains
    u :: bfsIDs links n (pending++next) (unused.filter (!next.contains ·))

/-- Degree-ordered BFS restarts at the first unused ID. The degree order fixes
both component roots and the order of neighbours at each visit. -/
def degreeBfsSeed (blocks : Blocks) : Blocks :=
  let sorted := degreeOrder blocks
  let links (u : Sense) :=
    match blocks.find? (fun a => a.candidate.id == u) with
    | none => []
    | some a => a.record.links
  let ids := bfsIDs links blocks.length [] (layoutKey sorted)
  blocks.mergeSort (fun a b => decide (ids.idxOf a.candidate.id ≤ ids.idxOf b.candidate.id))

def fixedSeedOrder (seed : UInt64) (blocks : Blocks) : Blocks :=
  let key (a : Acceptance) := hash (seed,a.candidate.id)
  blocks.mergeSort (fun a b => decide (key a < key b ∨
    (key a = key b ∧ a.candidate.id ≤ b.candidate.id)))

def optimizerSeeds (blocks : Blocks) (seeds : List UInt64) : List Blocks :=
  [traversal .tree blocks, traversal .level blocks, traversal .canonical blocks, degreeBfsSeed blocks] ++
    seeds.map (fun seed => fixedSeedOrder seed blocks)

theorem optimizer_seed_perm (blocks : Blocks) (seeds : List UInt64) (l : Blocks)
    (h : l ∈ optimizerSeeds blocks seeds) : l.Perm blocks := by
  simp only [optimizerSeeds,List.mem_append,List.mem_cons,List.not_mem_nil,or_false,List.mem_map] at h
  rcases h with (rfl | rfl | rfl | rfl) | ⟨seed,_,rfl⟩
  · exact traversal_perm .tree _
  · exact traversal_perm .level _
  · exact traversal_perm .canonical _
  · exact List.mergeSort_perm _ _
  · exact List.mergeSort_perm _ _

def optimize (score : Blocks → ℚ) (fuel : Nat) (blocks : Blocks) (seeds : List UInt64) : Blocks :=
  localSearch score fuel (bestLayout score (traversal .tree blocks) (optimizerSeeds blocks seeds))

theorem optimizer_legal (score : Blocks → ℚ) (n : Nat) (blocks : Blocks) (seeds : List UInt64) :
    (optimize score n blocks seeds).Perm blocks := by
  apply (local_search_perm _ _ _).trans
  rcases List.mem_cons.mp (best_layout_member score (traversal .tree blocks)
    (optimizerSeeds blocks seeds)) with he | he
  · rw [he]
    exact traversal_perm .tree _
  · exact optimizer_seed_perm _ _ _ he

theorem optimizer_preserves_rse_encoding (score : Blocks → ℚ) (n : Nat) (source : List Token)
    (blocks : Blocks) (seeds : List UInt64) :
    (document source (optimize score n blocks seeds)).Perm (document source blocks) ∧
    decode blocks.length (body (optimize score n blocks seeds)) =
      some ((optimize score n blocks seeds).map (·.record)) := by
  let l : LegalLayout blocks := ⟨_,optimizer_legal score n blocks seeds⟩
  exact ⟨legal_layout_same_token_multiset source l ⟨_,.refl _⟩, (legal_layout_same_records l).1⟩

theorem optimizer_score_ge_each_seed (score : Blocks → ℚ) (n : Nat) (blocks : Blocks)
    (seeds : List UInt64) (x : Blocks) (h : x ∈ optimizerSeeds blocks seeds) :
    score x ≤ score (optimize score n blocks seeds) :=
  (best_layout_beats score _ _ _ (List.mem_cons_of_mem _ h)).1.trans (local_search_score _ _ _)

private def above (score : Blocks → ℚ) (base l : Blocks) : Finset Blocks :=
  base.permutations.toFinset.filter (fun x => score l < score x)

private theorem above_decreases (score : Blocks → ℚ) (base x y : Blocks)
    (hy : y.Perm base) (h : score x < score y) :
    (above score base y).card < (above score base x).card := by
  apply Finset.card_lt_card
  rw [ssubset_iff_subset_ne]
  constructor
  · intro z hz
    obtain ⟨ha,hb⟩ := Finset.mem_filter.mp hz
    exact Finset.mem_filter.mpr ⟨ha,h.trans hb⟩
  · intro he
    have hm : y ∈ above score base x := Finset.mem_filter.mpr
      ⟨List.mem_toFinset.mpr (List.mem_permutations.mpr hy),h⟩
    rw [← he] at hm
    exact (lt_irrefl _) (Finset.mem_filter.mp hm).2

theorem strict_local_search_terminates (score : Blocks → ℚ) (base l : Blocks) (h : l.Perm base)
    (fuel : Nat) (enough : (above score base l).card < fuel) :
    ∀ x ∈ adjacentSwaps (localSearch score fuel l), score x ≤ score (localSearch score fuel l) := by
  induction fuel generalizing l with
  | zero => omega
  | succ n ih =>
    simp only [localSearch]
    split
    · rename_i hgain
      have hperm := (move_perm score l).trans h
      have hlt := above_decreases score base l _ hperm hgain
      exact ih _ hperm (by omega)
    · rename_i hnot
      exact fun x hx => (move_ge_neighbor score l x (List.mem_cons_of_mem _ hx)).trans (le_of_not_gt hnot)

def uncappedOptimize (score : Blocks → ℚ) (blocks : Blocks) (seeds : List UInt64) : Blocks :=
  optimize score (blocks.length.factorial + 1) blocks seeds

theorem uncapped_optimizer_adjacent_local_optimum (score : Blocks → ℚ) (blocks : Blocks)
    (seeds : List UInt64) (x : Blocks) (h : x ∈ adjacentSwaps (uncappedOptimize score blocks seeds)) :
    score x ≤ score (uncappedOptimize score blocks seeds) := by
  unfold uncappedOptimize optimize at h ⊢
  let b := bestLayout score (traversal .tree blocks) (optimizerSeeds blocks seeds)
  have hb : b.Perm blocks := optimizer_legal score 0 blocks seeds
  have hc : (above score blocks b).card ≤ blocks.length.factorial := by
    unfold above
    exact (Finset.card_filter_le _ _).trans ((List.toFinset_card_le _).trans_eq (List.length_permutations _))
  exact strict_local_search_terminates score blocks b hb _ (by omega) x h

/-- Run the existing selector once, then organize the resulting complete blocks
using the frozen lexical score and the public iteration cap. -/
def referenceOrganizer (c : Config) (source : String) (depth budget steps : Nat)
    (seeds : List UInt64) : Option (List Token) :=
  let src := c.tokenize source
  if src.length + 1 ≤ c.contextLimit then
    let accepted := (select c.bank (c.resolve source) depth (effectiveBudget c src budget)).accepted
    some (document src (optimize (lexicalScore src) steps accepted seeds))
  else none

theorem reference_organizer_preserves_document (c : Config) (source : String) (depth budget steps : Nat)
    (seeds : List UInt64) (out : List Token) (h : referenceOrganizer c source depth budget steps seeds = some out) :
    out.take (c.tokenize source).length = c.tokenize source ∧ out.length ≤ c.contextLimit ∧
      ∃ reference, rse c source depth budget .tree = some reference ∧ out.Perm reference := by
  let src := c.tokenize source
  let available := effectiveBudget c src budget
  let accepted := (select c.bank (c.resolve source) depth available).accepted
  let layout : LegalLayout accepted :=
    ⟨_,optimizer_legal (lexicalScore src) steps accepted seeds⟩
  by_cases room : src.length + 1 ≤ c.contextLimit
  · have he : out = document src layout.val := by
      have hr := h
      unfold referenceOrganizer at hr
      change (if src.length+1 ≤ c.contextLimit then some (document src layout.val) else none) =
        some out at hr
      rw [if_pos room] at hr
      exact (Option.some.inj hr).symm
    rw [he]
    refine ⟨by simp [src,document,List.append_assoc],selected_layout_fits_context c source depth budget room layout,?_⟩
    let ref := traversalLayout accepted .tree
    refine ⟨document src ref.val, ?_,legal_layout_same_token_multiset src layout ref⟩
    unfold rse
    change (if src.length+1 ≤ c.contextLimit then some (document src ref.val) else none) = _
    rw [if_pos room]
  · have ha := h
    unfold referenceOrganizer at ha
    dsimp only at ha
    rw [if_neg room] at ha
    contradiction


end RSE.Predictive
