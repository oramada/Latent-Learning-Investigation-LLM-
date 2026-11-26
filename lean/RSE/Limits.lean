import RSE.BoundedHistory
import RSE.SampleComplexity

namespace RSE.Latent

open Information

noncomputable section

def decodeMasks [Zero A] [DecidableEq A] (ls : List (Symbol d A)) : Library d A :=
  fun i => (lookup .mask i ls).getD 0

theorem full_access_decoding [AddCommGroup A] [DecidableEq A]
    (arm : Arm) (w : Nat) (θ x : Library d A) :
    (decodeLibrary (document arm w θ x), decodeMasks (document arm w θ x)) = (θ, x) := by
  apply Prod.ext (full_document_recovers_library arm w θ x)
  funext i
  simp [decodeMasks, find_document]

def recode [AddCommGroup A] [DecidableEq A] (target : Arm) (w : Nat)
    (ls : List (Symbol d A)) : List (Symbol d A) :=
  document target w (decodeLibrary ls) (decodeMasks ls)

theorem full_access_equivalence [AddCommGroup A] [DecidableEq A]
    (arm target : Arm) (w : Nat) (θ x : Library d A) (decision : List (Symbol d A) → D) :
    decision (recode target w (document arm w θ x)) = decision (document target w θ x) := by
  have h := full_access_decoding arm w θ x
  have hθ : decodeLibrary (document arm w θ x) = θ := congrArg Prod.fst h
  have hx : decodeMasks (document arm w θ x) = x := congrArg Prod.snd h
  rw [recode, hθ, hx]

theorem full_information_equal [Fintype Ω] [AddCommGroup A] [DecidableEq A]
    (p : Distribution Ω) (b : Ω → B) (query : Ω → Q) (θ x : Ω → Library d A) (w : Nat) :
    conditionalMI p query (fun u => document .local w (θ u) (x u)) b =
      conditionalMI p query (fun u => document .dispersed w (θ u) (x u)) b := by
  have hl : Lossless b (fun u => (θ u, x u)) (fun u => document .local w (θ u) (x u)) :=
    lossless_of_inverse b _ (fun _ p => document .local w p.1 p.2)
      (fun _ ls => (decodeLibrary ls, decodeMasks ls)) (fun u => full_access_decoding _ _ _ _)
  have hd : Lossless b (fun u => (θ u, x u)) (fun u => document .dispersed w (θ u) (x u)) :=
    lossless_of_inverse b _ (fun _ p => document .dispersed w p.1 p.2)
      (fun _ ls => (decodeLibrary ls, decodeMasks ls)) (fun u => full_access_decoding _ _ _ _)
  obtain ⟨h₁, h₂, _, _⟩ := information_equivalence p b query _ _ _ hl hd
  exact h₁.trans h₂.symm

theorem full_library_information [AddCommGroup A] [Fintype A] [DecidableEq A]
    (arm : Arm) (d w : Nat) :
    conditionalMI (uniform (Library d A × Library d A)) Prod.fst
      (fun u => document arm w u.1 u.2) (fun _ => ()) =
      d * Real.log (Fintype.card A) := by
  have huniform := conditionalEntropy_uniform_shift
    (fun u : Library d A × Library d A => u.1) (fun _ => ())
    (fun a => Equiv.prodCongr (Equiv.addRight a) (Equiv.refl (Library d A)))
    (fun _ _ => rfl) (fun _ _ => rfl)
  unfold conditionalMI
  rw [huniform, conditionalEntropy_determined]
  · simp [Fintype.card_fun, Real.log_pow]
  · intro ω v hv
    have he := congrArg Prod.snd hv
    have hr := congrArg decodeLibrary he
    simpa [full_document_recovers_library] using hr

-- Every physical position can be read using some valid start. Reusing
-- the same masks across these windows therefore reveals all the pairs.
theorem covered_position (w : Nat) (hw : 1 ≤ w) (arm : Arm) (i : Fin d) (side : Side) :
    ∃ s : Start d, hit arm w s i side := by
  let p := position arm w i side
  let s : Start d := ⟨min p (2*d), by omega⟩
  refine ⟨s, Nat.min_le_left _ _, ?_⟩
  have hp : p < 2*d+w := by
    have hi := i.isLt
    cases arm <;> cases side <;> simp [p, position] <;> omega
  change p < min p (2*d) + w
  omega

theorem same_document_window_recovery [AddCommGroup A]
    (arm : Arm) (w : Nat) (hw : 1 ≤ w) (θ x φ y : Library d A)
    (h : ∀ s : Start d, slice arm w s θ x = slice arm w s φ y) :
    (θ, x) = (φ, y) := by
  have ht (i : Fin d) (side : Side) : tagValue θ x i side = tagValue φ y i side := by
    obtain ⟨s, hs⟩ := covered_position w hw arm i side
    have e := slice_at_hit arm w s θ x i side hs
    rw [h, slice_at_hit arm w s φ y i side hs] at e
    have he := Option.some.inj e
    exact congrArg (fun v => match v with | .value _ _ a => a | .pad => 0) he.symm
  apply Prod.ext
  · funext i
    have hh := ht i .output
    change x i + θ i = y i + φ i at hh
    have hx : x i = y i := ht i .mask
    rw [hx] at hh
    exact add_left_cancel hh
  · exact funext fun i => ht i .mask

end
end RSE.Latent
