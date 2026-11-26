import RSE.Selection
import Mathlib.Data.List.Sort

namespace RSE

inductive Order where
  | tree | level | canonical
  deriving DecidableEq, Repr

-- Lexicographic order on root/child indices is preorder: a parent path
-- precedes every extension of itself and sibling subtrees stay contiguous.
def traversal (order : Order) (accepted : List Acceptance) : List Acceptance :=
  match order with
  | .tree => accepted.mergeSort (fun a b => decide (a.candidate.path ≤ b.candidate.path))
  | .level => accepted
  | .canonical => accepted.mergeSort (fun a b => decide (a.candidate.id ≤ b.candidate.id))

theorem traversal_perm (order) (accepted : List Acceptance) :
    (traversal order accepted).Perm accepted := by
  cases order
  · exact List.mergeSort_perm _ _
  · exact List.Perm.refl _
  · exact List.mergeSort_perm _ _

def serialize (order : Order) (accepted : List Acceptance) : List Token :=
  (traversal order accepted).flatMap (·.record.encode)

theorem serialize_token_multiset (a b : Order) (accepted : List Acceptance) :
    (serialize a accepted).Perm (serialize b accepted) :=
  ((traversal_perm a accepted).trans (traversal_perm b accepted).symm).flatMap (fun _ _ => List.Perm.refl _)

def readWords : List Token → List String × List Token
  | .word w :: rest =>
    let (words, tail) := readWords rest
    (w :: words, tail)
  | rest => ([], rest)

theorem readWords_encode (words : List String) (t : Token) (tail : List Token)
    (h : ∀ w, t ≠ .word w) :
    readWords (words.map Token.word ++ t :: tail) = (words, t :: tail) := by
  induction words with
  | nil => cases t <;> simp_all [readWords]
  | cons w ws ih => simp [readWords, ih]

def readLinks : List Token → Option (List Sense × List Token)
  | .endRecord :: tail => some ([], tail)
  | .word id :: .endRecord :: tail => some ([id], tail)
  | .word id :: .separator :: tail => do
    let (ids, remaining) ← readLinks tail
    if ids.isEmpty then none else some (id :: ids, remaining)
  | _ => none

theorem readLinks_encode (ids : List Sense) (tail : List Token) :
    readLinks ((ids.map Token.word).intersperse .separator ++ .endRecord :: tail) =
      some (ids, tail) := by
  induction ids with
  | nil => rfl
  | cons id ids ih =>
    cases ids with
    | nil => rfl
    | cons next ids =>
      change (do
        let (xs, rest) ← readLinks (((next :: ids).map Token.word).intersperse .separator ++ .endRecord :: tail)
        if xs.isEmpty then none else some (id :: xs, rest)) = some (id :: next :: ids, tail)
      rw [ih]
      rfl

def readRecord : List Token → Option (Record × List Token)
  | .startRecord :: .word id :: .definition :: rest => do
    let (definition, remaining) := readWords rest
    match remaining with
    | .links :: more => do
      let (links, tail) ← readLinks more
      some (⟨id, definition, links⟩, tail)
    | _ => none
  | _ => none

theorem readRecord_encode (r : Record) (tail : List Token) :
    readRecord (r.encode ++ tail) = some (r, tail) := by
  cases r with
  | mk id definition links =>
    simp only [Record.encode, List.cons_append, List.nil_append, List.append_assoc, readRecord]
    rw [readWords_encode _ Token.links _ (by intro w; simp)]
    simp [readLinks_encode]

def decode (fuel : Nat) (tokens : List Token) : Option (List Record) :=
  match fuel, tokens with
  | _, [] => some []
  | 0, _ :: _ => none
  | n + 1, t :: ts => do
    let (r, rest) ← readRecord (t :: ts)
    let rs ← decode n rest
    some (r :: rs)

theorem decode_encode (rs : List Record) (fuel : Nat) (h : rs.length ≤ fuel) :
    decode fuel (rs.flatMap Record.encode) = some rs := by
  induction rs generalizing fuel with
  | nil => cases fuel <;> rfl
  | cons r rs ih =>
    cases fuel with
    | zero => simp at h
    | succ n =>
      have hr : decode n (rs.flatMap Record.encode) = some rs :=
        ih n (by simpa using h)
      simp only [List.flatMap_cons]
      have hp := readRecord_encode r (rs.flatMap Record.encode)
      cases r
      simp only [Record.encode, List.cons_append, List.nil_append] at hp ⊢
      unfold decode
      rw [hp]
      simp [hr]

theorem serialize_decode_records (order : Order) (accepted : List Acceptance) :
    ∃ rs, decode accepted.length (serialize order accepted) = some rs ∧
      rs.Perm (accepted.map (·.record)) := by
  let ordered := traversal order accepted
  refine ⟨ordered.map (·.record), ?_, (traversal_perm order accepted).map _⟩
  have h := decode_encode (ordered.map (·.record)) accepted.length
    (by simpa [ordered] using (traversal_perm order accepted).length_eq.le)
  simpa [serialize, ordered, List.flatMap_map, Function.comp_def] using h

theorem selected_record_map (c : Config) (hw : c.WellFormed)
    (ids : List Sense) (depth budget : Nat) (order : Order) :
    let s := select c.bank ids depth budget
    ∃ rs, decode s.accepted.length (serialize order s.accepted) = some rs ∧
      ∀ id r, r ∈ rs ∧ r.id = id ↔ id ∈ visited s ∧ c.bank id = some r := by
  dsimp only []
  obtain ⟨rs, hr, hp⟩ := serialize_decode_records order (select c.bank ids depth budget).accepted
  refine ⟨rs, hr, fun id r => ?_⟩
  rw [hp.mem_iff]
  constructor
  · rintro ⟨hm, hid⟩
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hm
    have hb := select_records_from_bank c.bank ids depth budget a ha
    rw [hw _ _ hb] at hid
    rw [← hid]
    exact ⟨List.mem_map.mpr ⟨a, ha, rfl⟩, hb⟩
  · rintro ⟨hi, hr⟩
    obtain ⟨a, ha, h⟩ := List.mem_map.mp hi
    have hb := select_records_from_bank c.bank ids depth budget a ha
    rw [h, hr] at hb
    have he := Option.some.inj hb
    exact ⟨List.mem_map.mpr ⟨a, ha, he.symm⟩, hw _ _ hr⟩

def rse (c : Config) (source : String) (depth budget : Nat) (order : Order) :
    Option (List Token) :=
  let ts := c.tokenize source
  if ts.length + 1 ≤ c.contextLimit then
    let sel := select c.bank (c.resolve source) depth (effectiveBudget c ts budget)
    some (ts ++ serialize order sel.accepted ++ [.eos])
  else none

theorem rse_preserves_source (c) (source) (depth budget) (order) (out)
    (h : rse c source depth budget order = some out) :
    ∃ suffix, out = c.tokenize source ++ suffix := by
  dsimp only [rse] at h
  split at h
  · simp only [Option.some.injEq] at h
    exact ⟨_, h.symm.trans (List.append_assoc _ _ _)⟩
  · contradiction

theorem serialize_length (order) (s : Selection) :
    (serialize order s.accepted).length = cost s := by
  have h := (serialize_token_multiset order .level s.accepted).length_eq
  simpa [serialize, traversal, cost, List.length_flatMap] using h

theorem rse_context_safe (c) (source) (depth budget) (order) (out)
    (h : rse c source depth budget order = some out) :
    out.length ≤ c.contextLimit := by
  dsimp only [rse] at h
  split at h
  · simp only [Option.some.injEq] at h
    rw [← h]
    simp only [List.length_append, List.length_singleton, serialize_length]
    have hb := select_budget_safe c.bank (c.resolve source) depth
      (effectiveBudget c (c.tokenize source) budget)
    have hc := Nat.min_le_right budget (c.contextLimit - (c.tokenize source).length - 1)
    have hcap : effectiveBudget c (c.tokenize source) budget ≤
        c.contextLimit - (c.tokenize source).length - 1 := hc
    omega
  · contradiction

theorem rse_zero_depth (c : Config) (source budget order)
    (h : (c.tokenize source).length + 1 ≤ c.contextLimit) :
    rse c source 0 budget order = some (c.tokenize source ++ [.eos]) := by
  cases order <;> simp [rse, h, select, layers, serialize, traversal]

end RSE
