import RSE.Serialization

namespace RSE.Predictive

/-- Only the order of accepted blocks changes. Paths and parent IDs still
refer to the original selection. -/
abbrev LegalLayout (accepted : List Acceptance) := {l : List Acceptance // l.Perm accepted}

def body (blocks : List Acceptance) : List Token := blocks.flatMap (·.record.encode)

def document (source : List Token) (blocks : List Acceptance) : List Token :=
  source ++ body blocks ++ [.eos]

def traversalLayout (accepted : List Acceptance) (o : Order) : LegalLayout accepted :=
  ⟨traversal o accepted, traversal_perm o accepted⟩

theorem legal_layout_same_records (l : LegalLayout accepted) :
    decode accepted.length (body l.val) = some (l.val.map (·.record)) ∧
      (l.val.map (·.record)).Perm (accepted.map (·.record)) := by
  refine ⟨?_,l.property.map _⟩
  simpa [body,List.flatMap_map] using
    decode_encode (l.val.map (·.record)) accepted.length (by simp [l.property.length_eq])

theorem legal_layout_same_token_multiset (source : List Token)
    (l r : LegalLayout accepted) : (document source l.val).Perm (document source r.val) := by
  unfold document body
  exact (((l.property.trans r.property.symm).flatMap
    (fun _ _ => List.Perm.refl _)).append_left source).append_right _

theorem legal_layout_preserves_source_and_budget (source : List Token) (s : Selection)
    (l : LegalLayout s.accepted) (budget cap : Nat)
    (fit : cost s ≤ budget) (room : source.length + budget + 1 ≤ cap) :
    (document source l.val).take source.length = source ∧
      (document source l.val).length ≤ cap := by
  have hb : (body l.val).length = cost s := by
    have h : (body l.val).Perm (body s.accepted) := l.property.flatMap (fun _ _ => List.Perm.refl _)
    simpa [body,cost,List.length_flatMap] using h.length_eq
  constructor
  · simp [document,List.append_assoc]
  · simpa [document,hb] using (show source.length + cost s + 1 ≤ cap by omega)

theorem selected_layout_fits_context (c : Config) (source : String) (depth budget : Nat)
    (room : (c.tokenize source).length+1 ≤ c.contextLimit)
    (l : LegalLayout (select c.bank (c.resolve source) depth
      (effectiveBudget c (c.tokenize source) budget)).accepted) :
    (document (c.tokenize source) l.val).length ≤ c.contextLimit := by
  apply (legal_layout_preserves_source_and_budget _ _ l
    (effectiveBudget c (c.tokenize source) budget) _ (select_budget_safe _ _ _ _) ?_).2
  have h := Nat.min_le_right budget (c.contextLimit - (c.tokenize source).length - 1)
  unfold effectiveBudget
  omega

structure BlockSpan where
  id : Sense
  start : Nat
  size : Nat
  deriving DecidableEq, Repr

def blockSpans (offset : Nat) : List Acceptance → List BlockSpan
  | [] => []
  | a :: rest =>
    ⟨a.candidate.id, offset, a.record.encode.length⟩ ::
      blockSpans (offset + a.record.encode.length) rest

theorem record_encoding_nonempty (r : Record) : 0 < r.encode.length := by
  simp [Record.encode]

theorem block_span_recovers_tokens (source : List Token) (blocks : List Acceptance)
    (span : BlockSpan) (h : span ∈ blockSpans source.length blocks) :
    ∃ a ∈ blocks, a.candidate.id = span.id ∧ span.size = a.record.encode.length ∧
      (((document source blocks).drop span.start).take span.size) = a.record.encode := by
  induction blocks generalizing source with
  | nil => simp [blockSpans] at h
  | cons a rest ih =>
    rcases List.mem_cons.mp h with he | he
    · subst span
      refine ⟨a,by simp,rfl,rfl,?_⟩
      simp [document,body,List.append_assoc]
    · have h' : span ∈ blockSpans (source ++ a.record.encode).length rest := by
        simpa using he
      obtain ⟨b,hb₁,hb₂,hb₃,hb₄⟩ := ih (source ++ a.record.encode) h'
      exact ⟨b,List.mem_cons_of_mem _ hb₁,hb₂,hb₃,
        by simpa [document,body,List.append_assoc] using hb₄⟩

end RSE.Predictive
