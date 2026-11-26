import RSE.Core
import Mathlib.Data.List.Nodup
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Data.List.Perm.Basic

namespace RSE

inductive Decision where
  | missing | duplicate | overBudget | accepted
  deriving DecidableEq, Repr

structure Event where
  candidate : Candidate
  depth : Nat
  decision : Decision
  deriving DecidableEq, Repr

structure Selection where
  accepted : List Acceptance := []
  remaining : Nat
  events : List Event := []
  deriving DecidableEq, Repr

def visited (s : Selection) : List Sense :=
  s.accepted.map (·.candidate.id)

def emitEvent (s : Selection) (p : Candidate) (depth : Nat) (decision : Decision) :
    Selection :=
  {s with events := s.events ++ [⟨p, depth, decision⟩]}

def step (bank : Bank) (depth : Nat) (s : Selection) (p : Candidate) :
    Selection × List Candidate :=
  if p.id ∈ visited s then (emitEvent s p depth .duplicate, [])
  else match bank p.id with
    | none => (emitEvent s p depth .missing, [])
    | some r =>
      if r.encode.length ≤ s.remaining then
        ({emitEvent s p depth .accepted with
          accepted := s.accepted ++ [⟨p, r, depth⟩]
          remaining := s.remaining - r.encode.length}, children p r)
      else (emitEvent s p depth .overBudget, [])

-- A FIFO queue can be represented by its current layer and the next layer
-- being accumulated. The outer recursion caps the number of layers drained.
def drain (bank : Bank) (depth : Nat) (s : Selection) :
    List Candidate → Selection × List Candidate
  | [] => (s, [])
  | p :: rest =>
    let (s', emitted) := step bank depth s p
    let (s'', pending) := drain bank depth s' rest
    (s'', emitted ++ pending)

def layers (bank : Bank) : Nat → Nat → Selection → List Candidate → Selection
  | 0, _, s, _ => s
  | fuel + 1, depth, s, queue =>
    let next := drain bank depth s queue
    layers bank fuel (depth + 1) next.1 next.2

def select (bank : Bank) (ids : List Sense) (depth budget : Nat) : Selection :=
  layers bank depth 1 { remaining := budget } (roots ids)

def cost (s : Selection) : Nat :=
  (s.accepted.map (·.record.encode.length)).sum

theorem step_cost (bank) (depth) (s) (p) :
    cost (step bank depth s p).1 + (step bank depth s p).1.remaining =
      cost s + s.remaining := by
  unfold step
  split
  · rfl
  · split
    · rfl
    · split
      · simp [cost, emitEvent, List.sum_append]
        omega
      · rfl

theorem drain_cost (bank) (depth) (s) (queue) :
    cost (drain bank depth s queue).1 + (drain bank depth s queue).1.remaining =
      cost s + s.remaining := by
  induction queue generalizing s with
  | nil => rfl
  | cons p tail ih =>
    simp only [drain]
    rw [ih, step_cost]

theorem layers_cost (bank) (fuel) (depth) (s) (queue) :
    cost (layers bank fuel depth s queue) + (layers bank fuel depth s queue).remaining =
      cost s + s.remaining := by
  induction fuel generalizing depth s queue with
  | zero => rfl
  | succ n ih =>
    rw [layers, ih, drain_cost]

theorem select_budget_safe (bank) (ids) (depth budget) :
    cost (select bank ids depth budget) ≤ budget := by
  have h := layers_cost bank depth 1 { remaining := budget } (roots ids)
  change cost (select bank ids depth budget) +
    (select bank ids depth budget).remaining = cost ({ remaining := budget } : Selection) + budget at h
  have he : cost ({ remaining := budget } : Selection) = 0 := rfl
  rw [he, Nat.zero_add] at h
  omega

theorem step_nodup (bank) (depth) (s) (p) (h : (visited s).Nodup) :
    (visited (step bank depth s p).1).Nodup := by
  unfold step
  split
  · exact h
  · rename_i fresh
    split
    · exact h
    · split
      · simp only [visited] at h fresh ⊢
        simp [List.nodup_append, h, fresh]
      · exact h

theorem drain_nodup (bank) (depth) (s) (queue) (h : (visited s).Nodup) :
    (visited (drain bank depth s queue).1).Nodup := by
  induction queue generalizing s with
  | nil => exact h
  | cons p tail ih => exact ih _ (step_nodup bank depth s p h)

theorem select_nodup (bank) (ids) (depth budget) :
    (visited (select bank ids depth budget)).Nodup := by
  have go : ∀ fuel level s queue, (visited s).Nodup →
      (visited (layers bank fuel level s queue)).Nodup := by
    intro fuel
    induction fuel with
    | zero => intros; assumption
    | succ n ih =>
      intro level s queue h
      exact ih _ _ _ (drain_nodup bank level s queue h)
  exact go depth 1 _ _ List.nodup_nil

theorem step_append (bank) (depth) (s) (p) :
    ∃ added, (step bank depth s p).1.accepted = s.accepted ++ added ∧
      ∀ a ∈ added, a.depth = depth := by
  unfold step
  split
  · exact ⟨[], by simp [emitEvent], by simp⟩
  · split
    · exact ⟨[], by simp [emitEvent], by simp⟩
    · split
      · exact ⟨[_], rfl, by simp⟩
      · exact ⟨[], by simp [emitEvent], by simp⟩

theorem drain_append (bank) (depth) (s) (queue) :
    ∃ added, (drain bank depth s queue).1.accepted = s.accepted ++ added ∧
      ∀ a ∈ added, a.depth = depth := by
  induction queue generalizing s with
  | nil => exact ⟨[], by simp [drain], by simp⟩
  | cons p tail ih =>
    obtain ⟨front, hf, hfront⟩ := step_append bank depth s p
    obtain ⟨back, hb, hback⟩ := ih (step bank depth s p).1
    refine ⟨front ++ back, ?_, ?_⟩
    · simp only [drain]
      rw [hb, hf, List.append_assoc]
    · intro a ha
      rcases List.mem_append.mp ha with ha | ha
      · exact hfront a ha
      · exact hback a ha

theorem layers_append (bank) (fuel) (depth) (s) (queue) :
    ∃ added, (layers bank fuel depth s queue).accepted = s.accepted ++ added ∧
      ∀ a ∈ added, depth ≤ a.depth ∧ a.depth < depth + fuel := by
  induction fuel generalizing depth s queue with
  | zero => exact ⟨[], by simp [layers], by simp⟩
  | succ n ih =>
    obtain ⟨front, hf, hfront⟩ := drain_append bank depth s queue
    obtain ⟨back, hb, hback⟩ :=
      ih (depth + 1) (drain bank depth s queue).1 (drain bank depth s queue).2
    refine ⟨front ++ back, ?_, ?_⟩
    · rw [layers, hb, hf, List.append_assoc]
    · intro a ha
      rcases List.mem_append.mp ha with ha | ha
      · have := hfront a ha
        omega
      · have := hback a ha
        omega

theorem select_depth_safe (bank) (ids) (depth budget) :
    ∀ a ∈ (select bank ids depth budget).accepted, 1 ≤ a.depth ∧ a.depth ≤ depth := by
  obtain ⟨added, he, hd⟩ := layers_append bank depth 1 { remaining := budget } (roots ids)
  intro a ha
  have hs : (select bank ids depth budget).accepted = added := he
  rw [hs] at ha
  have := hd a ha
  omega

theorem select_skip_no_children (bank) (depth) (s) (p)
    (h : ∀ r, bank p.id = some r → s.remaining < r.encode.length) :
    (step bank depth s p).2 = [] := by
  unfold step
  split
  · rfl
  · split
    · rfl
    · rename_i r hr
      simp [not_le.mpr (h r hr)]

theorem select_deterministic (bank) (ids) (depth budget) (a b : Selection)
    (ha : a = select bank ids depth budget) (hb : b = select bank ids depth budget) :
    a = b := ha.trans hb.symm


theorem step_event_count (bank) (depth) (s) (p) :
    (step bank depth s p).1.events.length = s.events.length + 1 := by
  unfold step
  split
  · simp [emitEvent]
  · split
    · simp [emitEvent]
    · split <;> simp [emitEvent]

theorem drain_event_count (bank) (depth) (s) (queue) :
    (drain bank depth s queue).1.events.length = s.events.length + queue.length := by
  induction queue generalizing s with
  | nil => simp [drain]
  | cons p tail ih =>
    simp only [drain, List.length_cons]
    rw [ih, step_event_count]
    omega

theorem select_records_from_bank (bank) (ids) (depth budget) :
    ∀ a ∈ (select bank ids depth budget).accepted, bank a.candidate.id = some a.record := by
  have step_ok (level s p) (hs : ∀ a ∈ s.accepted, bank a.candidate.id = some a.record) :
      ∀ a ∈ (step bank level s p).1.accepted, bank a.candidate.id = some a.record := by
    unfold step
    split
    · exact hs
    · split
      · exact hs
      · rename_i record he
        split
        · intro a ha
          rcases List.mem_append.mp ha with ha | ha
          · exact hs a ha
          · obtain rfl := List.mem_singleton.mp ha
            exact he
        · exact hs
  have drain_ok : ∀ queue level s,
      (∀ a ∈ s.accepted, bank a.candidate.id = some a.record) →
      ∀ a ∈ (drain bank level s queue).1.accepted, bank a.candidate.id = some a.record := by
    intro queue
    induction queue with
    | nil => intro level s hs; exact hs
    | cons p tail ih =>
      intro level s hs
      exact ih level _ (step_ok level s p hs)
  have go : ∀ fuel level s queue,
      (∀ a ∈ s.accepted, bank a.candidate.id = some a.record) →
      ∀ a ∈ (layers bank fuel level s queue).accepted, bank a.candidate.id = some a.record := by
    intro fuel
    induction fuel with
    | zero => intro level s queue hs; exact hs
    | succ fuel ih =>
      intro level s queue hs
      exact ih _ _ _ (drain_ok queue level s hs)
  exact go depth 1 _ _ (by simp)

-- The queue stores paths chosen when the parent was accepted. Eligibility
-- can grow as the acceptance log grows, but existing paths never change.
def Linked (ids : List Sense) (prev : List Acceptance) (p : Candidate) : Prop :=
  p ∈ roots ids ∨ ∃ a ∈ prev, p ∈ children a.candidate a.record

theorem linked_append (ids : List Sense) (prev extra : List Acceptance) (p : Candidate)
    (h : Linked ids prev p) : Linked ids (prev ++ extra) p := by
  rcases h with hr | ⟨a, ha, hp⟩
  · exact Or.inl hr
  · exact Or.inr ⟨a, List.mem_append_left _ ha, hp⟩

inductive Forest (ids : List Sense) : List Acceptance → Prop where
  | empty : Forest ids []
  | push {prev : List Acceptance} {a : Acceptance} :
      Forest ids prev → Linked ids prev a.candidate → Forest ids (prev ++ [a])

theorem step_forest (ids) (bank) (depth) (s) (p)
    (hf : Forest ids s.accepted) (hp : Linked ids s.accepted p) :
    Forest ids (step bank depth s p).1.accepted ∧
      ∀ c ∈ (step bank depth s p).2, Linked ids (step bank depth s p).1.accepted c := by
  unfold step
  split
  · exact ⟨hf, by simp⟩
  · split
    · exact ⟨hf, by simp⟩
    · split
      · refine ⟨Forest.push hf hp, ?_⟩
        intro c hc
        exact Or.inr ⟨_, List.mem_append_right _ (List.mem_singleton_self _), hc⟩
      · exact ⟨hf, by simp⟩

theorem drain_forest (ids) (bank) (depth) (s) (queue)
    (hf : Forest ids s.accepted) (hq : ∀ p ∈ queue, Linked ids s.accepted p) :
    Forest ids (drain bank depth s queue).1.accepted ∧
      ∀ p ∈ (drain bank depth s queue).2, Linked ids (drain bank depth s queue).1.accepted p := by
  induction queue generalizing s with
  | nil => exact ⟨hf, by simp [drain]⟩
  | cons p tail ih =>
    obtain ⟨hf', hnext⟩ := step_forest ids bank depth s p hf (hq p (by simp))
    have htail : ∀ c ∈ tail, Linked ids (step bank depth s p).1.accepted c := by
      intro c hc
      obtain ⟨extra, he, _⟩ := step_append bank depth s p
      rw [he]
      exact linked_append _ _ _ _ (hq c (by simp [hc]))
    obtain ⟨hout, hl⟩ := ih _ hf' htail
    refine ⟨hout, ?_⟩
    intro c hc
    simp only [drain] at hc ⊢
    rcases List.mem_append.mp hc with he | he
    · obtain ⟨extra, hf'', _⟩ := drain_append bank depth (step bank depth s p).1 tail
      rw [hf'']
      exact linked_append _ _ _ _ (hnext c he)
    · exact hl c he

theorem select_parent_acyclic (bank) (ids) (depth budget) :
    Forest ids (select bank ids depth budget).accepted := by
  have go : ∀ fuel level s queue, Forest ids s.accepted →
      (∀ p ∈ queue, Linked ids s.accepted p) →
      Forest ids (layers bank fuel level s queue).accepted := by
    intro fuel
    induction fuel with
    | zero => intros; assumption
    | succ fuel ih =>
      intro level s queue hf hq
      obtain ⟨hf', hq'⟩ := drain_forest ids bank level s queue hf hq
      exact ih _ _ _ hf' hq'
  exact go depth 1 _ _ Forest.empty (fun _ hp => Or.inl hp)

inductive Reached (ids : List Sense) : List Acceptance → Candidate → Prop where
  | root {prev p} : p ∈ roots ids → Reached ids prev p
  | child {prev a p} :
      a ∈ prev → Reached ids prev a.candidate → p ∈ children a.candidate a.record →
      Reached ids prev p

theorem reached_append {ids : List Sense} {prev : List Acceptance} {p : Candidate}
    (h : Reached ids prev p) (extra : List Acceptance) : Reached ids (prev ++ extra) p := by
  induction h with
  | root hr => exact .root hr
  | child ha _ hp ih => exact .child (List.mem_append_left _ ha) ih hp

theorem forest_provenance {ids : List Sense} {acc : List Acceptance} (hf : Forest ids acc) :
    ∀ a ∈ acc, Reached ids acc a.candidate := by
  induction hf with
  | empty => simp
  | @push prev a hf hp ih =>
    intro b hb
    rcases List.mem_append.mp hb with hb | hb
    · exact reached_append (ih b hb) _
    · obtain rfl := List.mem_singleton.mp hb
      rcases hp with hr | ⟨parent, hm, hc⟩
      · exact .root hr
      · exact .child (List.mem_append_left _ hm) (reached_append (ih parent hm) _) hc

theorem select_provenance (bank) (ids) (depth budget) :
    ∀ a ∈ (select bank ids depth budget).accepted,
      Reached ids (select bank ids depth budget).accepted a.candidate :=
  forest_provenance (select_parent_acyclic bank ids depth budget)

end RSE
