import RSE.FiniteProbability
import Mathlib.Algebra.Group.Equiv.Basic
import Mathlib.Data.ZMod.Basic

namespace RSE.Latent

abbrev Library (d : Nat) (A : Type*) := Fin d → A
abbrev Start (d : Nat) := Fin (2*d + 1)

inductive Arm where
  | local | dispersed
  deriving DecidableEq

inductive Side where
  | mask | output
  deriving DecidableEq

inductive Symbol (d : Nat) (A : Type*) where
  | pad
  | value (side : Side) (index : Fin d) (value : A)
  deriving DecidableEq

def position (arm : Arm) (w : Nat) (i : Fin d) (side : Side) : Nat :=
  match arm, side with
  | .local, .mask => 2*i.val
  | .local, .output => 2*i.val + 1
  | .dispersed, .mask => i.val
  | .dispersed, .output => d + w + i.val

def hit (arm : Arm) (w : Nat) (s : Start d) (i : Fin d) (side : Side) : Prop :=
  s.val ≤ position arm w i side ∧ position arm w i side < s.val + w

instance (arm : Arm) (w : Nat) (s : Start d) (i : Fin d) (side : Side) :
    Decidable (hit arm w s i side) := by unfold hit; infer_instance

-- The public start and tags fix the order, padding and membership of all
-- positions; the options carry exactly the variable values in the window.
def window [Add A] (arm : Arm) (w : Nat) (s : Start d)
    (θ x : Library d A) (i : Fin d) : Option A × Option A :=
  (if hit arm w s i .mask then some (x i) else none,
   if hit arm w s i .output then some (x i + θ i) else none)

def pairs [Add A] (θ x : Library d A) (is : List (Fin d)) : List (Symbol d A) :=
  is.flatMap fun i => [.value .mask i (x i), .value .output i (x i + θ i)]

def masks (x : Library d A) (is : List (Fin d)) : List (Symbol d A) :=
  is.map fun i => .value .mask i (x i)

def outputs [Add A] (θ x : Library d A) (is : List (Fin d)) : List (Symbol d A) :=
  is.map fun i => .value .output i (x i + θ i)

def document [Add A] (arm : Arm) (w : Nat) (θ x : Library d A) : List (Symbol d A) :=
  match arm with
  | .local => pairs θ x (List.finRange d) ++ List.replicate w .pad
  | .dispersed => masks x (List.finRange d) ++ List.replicate w .pad ++
      outputs θ x (List.finRange d)

theorem pairs_perm [Add A] (θ x : Library d A) (is : List (Fin d)) :
    (pairs θ x is).Perm (masks x is ++ outputs θ x is) := by
  induction is with
  | nil => exact List.Perm.nil
  | cons i is ih =>
    simp only [pairs, masks, outputs, List.map_cons, List.flatMap_cons,
      List.cons_append, List.nil_append] at ih ⊢
    apply List.Perm.cons
    exact (ih.cons _).trans List.perm_middle.symm

theorem local_disperse_perm [Add A] (w : Nat) (θ x : Library d A) :
    (document .local w θ x).Perm (document .dispersed w θ x) := by
  unfold document
  exact ((pairs_perm θ x _).append_right _).trans (by
    rw [List.append_assoc, List.append_assoc]
    exact (List.perm_append_comm).append_left _)

theorem document_length [Add A] (arm : Arm) (w : Nat) (θ x : Library d A) :
    (document arm w θ x).length = 2*d+w := by
  have h := (local_disperse_perm w θ x).length_eq
  have hd : (document .dispersed w θ x).length = 2*d+w := by
    simp [document, masks, outputs]
    omega
  cases arm
  · exact h.trans hd
  · exact hd

def lookup [DecidableEq A] (side : Side) (i : Fin d) :
    List (Symbol d A) → Option A
  | [] => none
  | .pad :: tail => lookup side i tail
  | .value tag j a :: tail => if tag = side ∧ j = i then some a else lookup side i tail

def Matches (side : Side) (i : Fin d) (value : A) : Symbol d A → Prop
  | .pad => True
  | .value tag j a => tag = side → j = i → a = value

theorem lookup_eq [DecidableEq A] (side : Side) (i : Fin d) (a : A)
    (ls : List (Symbol d A)) (good : ∀ v ∈ ls, Matches side i a v)
    (present : Symbol.value side i a ∈ ls) : lookup side i ls = some a := by
  induction ls with
  | nil => simp at present
  | cons v tail ih =>
    have ht : ∀ v ∈ tail, Matches side i a v :=
      fun v hv => good v (List.mem_cons_of_mem _ hv)
    cases v with
    | pad => exact ih ht (by simpa using present)
    | value tag j b =>
      by_cases hm : tag = side ∧ j = i
      · have hb := good (Symbol.value tag j b) (by simp) hm.1 hm.2
        simp [lookup, hm, hb]
      · have hp : Symbol.value side i a ∈ tail := by
          rcases List.mem_cons.mp present with he | ht'
          · simp_all
          · exact ht'
        simpa [lookup, hm] using ih ht hp

theorem find_document [Add A] [DecidableEq A] (arm : Arm) (w : Nat)
    (θ x : Library d A) (i : Fin d) (side : Side) :
    lookup side i (document arm w θ x) =
      some (match side with | .mask => x i | .output => x i + θ i) := by
  apply lookup_eq
  · intro v hv
    have hp : v ∈ document .dispersed w θ x := by
      cases arm
      · exact (local_disperse_perm w θ x).mem_iff.mp hv
      · exact hv
    simp [document, masks, outputs] at hp
    rcases hp with hv | hv | hv
    · obtain ⟨j, _, rfl⟩ := hv
      cases side <;> (simp [Matches]; try aesop)
    · obtain ⟨_, rfl⟩ := hv
      trivial
    · obtain ⟨j, _, rfl⟩ := hv
      cases side <;> (simp [Matches]; try aesop)
  · have hp :
        Symbol.value side i (match side with | .mask => x i | .output => x i + θ i) ∈
          document .dispersed w θ x := by
      cases side
      · simp [document, masks, outputs]
      · simp [document, masks, outputs]
    cases arm
    · exact (local_disperse_perm w θ x).mem_iff.mpr hp
    · exact hp

def decodeLibrary [AddGroup A] [DecidableEq A] (ls : List (Symbol d A)) :
    Library d A := fun i => (lookup .output i ls).getD 0 - (lookup .mask i ls).getD 0

theorem full_document_recovers_library [AddCommGroup A] [DecidableEq A]
    (arm : Arm) (w : Nat) (θ x : Library d A) :
    decodeLibrary (document arm w θ x) = θ := by
  funext i
  simp [decodeLibrary, find_document, add_sub_cancel_left]

theorem dispersed_no_pair (w : Nat) (s : Start d) (i : Fin d) :
    ¬ (hit .dispersed w s i .mask ∧ hit .dispersed w s i .output) := by
  simp only [hit, position]
  omega

theorem local_pair_recovers_mechanism [AddCommGroup A] (w : Nat) (s : Start d)
    (θ x : Library d A) (i : Fin d)
    (hx : hit .local w s i .mask) (hy : hit .local w s i .output) :
    ((window .local w s θ x i).2.getD 0 - (window .local w s θ x i).1.getD 0) =
      θ i := by
  simp [window, hx, hy, add_sub_cancel_left]

def pairStart (i : Fin d) : Start d := ⟨2*i.val, by omega⟩

theorem local_pair_hit (w : Nat) (hw : 2 ≤ w) (i : Fin d) :
    hit .local w (pairStart i) i .mask ∧ hit .local w (pairStart i) i .output := by
  simp only [hit, position, pairStart]
  omega


theorem pairs_at [Add A] (θ x : Library d A) (is : List (Fin d)) (j : Nat) (i : Fin d)
    (hi : is[j]? = some i) :
    (pairs θ x is)[2*j]? = some (.value .mask i (x i)) ∧
    (pairs θ x is)[2*j+1]? = some (.value .output i (x i + θ i)) := by
  induction is generalizing j with
  | nil => simp at hi
  | cons head tail ih =>
    cases j with
    | zero =>
      have he : head = i := Option.some.inj hi
      subst head
      exact ⟨rfl, rfl⟩
    | succ j =>
      have hx := ih j hi
      have h₁ : 2*(j+1) = (2*j+1)+1 := by omega
      rw [h₁]
      simpa only [pairs, List.flatMap_cons, List.cons_append, List.nil_append,
        List.getElem?_cons_succ] using hx

theorem pairs_length [Add A] (θ x : Library d A) (is : List (Fin d)) :
    (pairs θ x is).length = 2*is.length := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    simp only [pairs, List.flatMap_cons, List.length_append, List.length_cons,
      List.length_nil] at ih ⊢
    omega

theorem finRange_at (i : Fin d) : (List.finRange d)[i.val]? = some i := by
  have h : i.val < (List.finRange d).length := by simp
  rw [List.getElem?_eq_getElem h]
  simp [Fin.ext_iff]

def tagValue [Add A] (θ x : Library d A) (i : Fin d) : Side → A
  | .mask => x i
  | .output => x i + θ i

theorem document_at [Add A] (arm : Arm) (w : Nat) (θ x : Library d A)
    (i : Fin d) (side : Side) :
    (document arm w θ x)[position arm w i side]? = some (.value side i (tagValue θ x i side)) := by
  cases arm <;> cases side
  · simp only [document, position, tagValue]
    rw [List.getElem?_append_left (by rw [pairs_length]; simp)]
    exact (pairs_at θ x _ _ i (finRange_at i)).1
  · simp only [document, position, tagValue]
    rw [List.getElem?_append_left (by rw [pairs_length]; simp; omega)]
    exact (pairs_at θ x _ _ i (finRange_at i)).2
  · simp only [document, position, tagValue]
    rw [List.getElem?_append_left (by simp [masks]; omega)]
    rw [List.getElem?_append_left (by simp [masks])]
    simp [masks, finRange_at]
  · simp only [document, position, tagValue]
    rw [List.getElem?_append_right (by simp [masks])]
    have he : d + w + i.val - (masks x (List.finRange d) ++ List.replicate w (.pad : Symbol d A)).length = i.val := by
      simp [masks]
    rw [he]
    simp [outputs, finRange_at]

def slice [Add A] (arm : Arm) (w : Nat) (s : Start d) (θ x : Library d A) :
    List (Symbol d A) :=
  ((document arm w θ x).drop s.val).take w

theorem slice_at_hit [Add A] (arm : Arm) (w : Nat) (s : Start d) (θ x : Library d A)
    (i : Fin d) (side : Side) (h : hit arm w s i side) :
    (slice arm w s θ x)[position arm w i side - s.val]? =
      some (.value side i (tagValue θ x i side)) := by
  have hlt : position arm w i side - s.val < w := by
    have := h.1
    have := h.2
    omega
  have he : s.val + (position arm w i side - s.val) = position arm w i side := by
    have := h.1
    omega
  simpa only [slice, List.getElem?_take, if_pos hlt, List.getElem?_drop, he] using
    document_at arm w θ x i side


def paddingStart (arm : Arm) (d : Nat) : Nat :=
  match arm with | .local => 2*d | .dispersed => d

theorem document_at_pad [Add A] (arm : Arm) (w : Nat) (θ x : Library d A) (p : Nat)
    (h₁ : paddingStart arm d ≤ p) (h₂ : p < paddingStart arm d + w) :
    (document arm w θ x)[p]? = some .pad := by
  cases arm
  · simp only [paddingStart] at h₁ h₂
    simp only [document]
    rw [List.getElem?_append_right (by simpa [pairs_length] using h₁)]
    rw [pairs_length, List.length_finRange, List.getElem?_replicate_of_lt (by omega)]
  · simp only [paddingStart] at h₁ h₂
    simp only [document]
    rw [List.getElem?_append_left (by simpa [masks] using h₂)]
    rw [List.getElem?_append_right (by simpa [masks] using h₁)]
    simp only [masks, List.length_map, List.length_finRange]
    rw [List.getElem?_replicate_of_lt (by omega)]

theorem position_or_pad (arm : Arm) (w p : Nat) (h : p < 2*d+w) :
    (∃ (i : Fin d) (side : Side), position arm w i side = p) ∨
      (paddingStart arm d ≤ p ∧ p < paddingStart arm d + w) := by
  cases arm
  · by_cases hp : p < 2*d
    · left
      have hi : p/2 < d := by omega
      by_cases he : p % 2 = 0
      · exact ⟨⟨p/2, hi⟩, .mask, by simp only [position]; omega⟩
      · exact ⟨⟨p/2, hi⟩, .output, by simp only [position]; omega⟩
    · right
      exact ⟨Nat.le_of_not_gt hp, h⟩
  · by_cases hp : p < d
    · exact Or.inl ⟨⟨p, hp⟩, .mask, rfl⟩
    · by_cases hq : p < d+w
      · exact Or.inr ⟨Nat.le_of_not_gt hp, hq⟩
      · left
        exact ⟨⟨p-(d+w), by omega⟩, .output, by simp only [position]; omega⟩

theorem slice_eq_of_window_eq [Add A] (arm : Arm) (w : Nat) (s : Start d)
    (θ x φ y : Library d A) (h : window arm w s θ x = window arm w s φ y) :
    slice arm w s θ x = slice arm w s φ y := by
  apply List.ext_getElem?
  intro t
  by_cases ht : t < w
  · have hp : s.val+t < 2*d+w := by have := s.isLt; omega
    rcases position_or_pad arm w (s.val+t) hp with ⟨i, side, he⟩ | ⟨h₁, h₂⟩
    · have hh : hit arm w s i side := by unfold hit; rw [he]; omega
      have hm : position arm w i side - s.val = t := by omega
      rw [← hm, slice_at_hit arm w s θ x i side hh, slice_at_hit arm w s φ y i side hh]
      have hi := congrFun h i
      cases side
      · have e := congrArg Prod.fst hi
        simpa [tagValue, window, hh] using e
      · have e := congrArg Prod.snd hi
        simpa [tagValue, window, hh] using e
    · simp only [slice, List.getElem?_take, if_pos ht, List.getElem?_drop]
      rw [document_at_pad arm w θ x _ h₁ h₂, document_at_pad arm w φ y _ h₁ h₂]
  · simp [slice, List.getElem?_take, ht]


theorem slice_length [Add A] (arm : Arm) (w : Nat) (s : Start d) (θ x : Library d A) :
    (slice arm w s θ x).length = w := by
  have hs := s.isLt
  simp [slice, document_length]
  omega

theorem window_eq_iff_slice_eq [Add A] (arm : Arm) (w : Nat) (s : Start d)
    (θ x φ y : Library d A) :
    window arm w s θ x = window arm w s φ y ↔
      slice arm w s θ x = slice arm w s φ y := by
  refine ⟨slice_eq_of_window_eq arm w s θ x φ y, ?_⟩
  intro h
  have tag (i : Fin d) (side : Side) (hi : hit arm w s i side) :
      tagValue θ x i side = tagValue φ y i side := by
    have hp := slice_at_hit arm w s θ x i side hi
    rw [h, slice_at_hit arm w s φ y i side hi] at hp
    have he := Option.some.inj hp
    let value : Symbol d A → Option A := fun sym =>
      match sym with
      | .pad => none
      | .value _ _ a => some a
    exact Option.some.inj (congrArg value he.symm)
  funext i
  apply Prod.ext
  · by_cases hm : hit arm w s i .mask
    · simpa [window, hm, tagValue] using tag i .mask hm
    · simp [window, hm]
  · by_cases ho : hit arm w s i .output
    · simpa [window, ho, tagValue] using tag i .output ho
    · simp [window, ho]

end RSE.Latent
