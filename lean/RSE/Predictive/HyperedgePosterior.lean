import RSE.Advanced.MaskedExperiment
import RSE.Advanced.ObservationInformation

open scoped BigOperators

namespace RSE.Predictive

open Advanced Latent

abbrev ShareIndex (r : Nat) := Option (Fin r)

def share [AddCommGroup A] (θ : A) (mask : Fin r → A) : ShareIndex r → A
  | none => θ - ∑ j, mask j
  | some j => mask j

theorem full_share_sum_recovers_mechanism [AddCommGroup A] (θ : A) (mask : Fin r → A) :
    ∑ j, share θ mask j = θ := by
  rw [Fintype.sum_option]
  simp [share]

def seenShares [AddCommGroup A] (S : Finset (ShareIndex r)) (θ : A)
    (mask : Fin r → A) (j : ShareIndex r) : Option A :=
  if j ∈ S then some (share θ mask j) else none

private def shiftMask [AddCommGroup A] (i : Fin r) (Δ : A) : (Fin r → A) ≃ (Fin r → A) :=
  Equiv.piCongrRight fun j => Equiv.addRight (if j = i then Δ else 0)

private theorem shift_mask_apply [AddCommGroup A] (i j : Fin r) (Δ : A) (x : Fin r → A) :
    shiftMask i Δ x j = x j + if j = i then Δ else 0 := rfl

private theorem shift_mask_sum [AddCommGroup A] (i : Fin r) (Δ : A) (x : Fin r → A) :
    ∑ j, shiftMask i Δ x j = (∑ j, x j) + Δ := by
  simp [shift_mask_apply,Finset.sum_add_distrib]

/-- If the final share is visible, an omitted mask absorbs the secret shift.
If the final share is hidden, the original masks already give the same sample. -/
noncomputable def shareReindex [AddCommGroup A] (S : Finset (ShareIndex r)) (θ φ : A) :
    (Fin r → A) ≃ (Fin r → A) := by
  classical
  exact if none ∈ S then
    if h : ∃ i : Fin r, some i ∉ S then shiftMask h.choose (φ-θ) else Equiv.refl _
  else Equiv.refl _

theorem share_reindex_visible [AddCommGroup A] (S : Finset (ShareIndex r))
    (θ φ : A) (h : S = Finset.univ → θ = φ) (mask : Fin r → A) :
    seenShares S θ mask = seenShares S φ (shareReindex S θ φ mask) := by
  classical
  by_cases hnone : none ∈ S
  · by_cases hex : ∃ i : Fin r, some i ∉ S
    · funext j
      change (if j ∈ S then some (share θ mask j) else none) = _
      rw [shareReindex,if_pos hnone,dif_pos hex]
      by_cases hj : j ∈ S
      · simp only [seenShares,if_pos hj]
        cases j with
        | none =>
          simp only [share,shift_mask_sum,Option.some.injEq]
          abel
        | some a =>
          have hne : a ≠ hex.choose := fun he => hex.choose_spec (he ▸ hj)
          simp [share,shift_mask_apply,hne]
      · simp [seenShares,hj]
    · have hall : S = Finset.univ := by
        apply Finset.eq_univ_of_forall
        intro j
        cases j with
        | none => exact hnone
        | some a => by_contra ha; exact hex ⟨a,ha⟩
      rw [shareReindex,if_pos hnone,dif_neg hex,Equiv.refl_apply,h hall]
  · rw [shareReindex,if_neg hnone,Equiv.refl_apply]
    funext j
    cases j <;> simp [seenShares,share,hnone]

theorem proper_share_subset_uniform_independent [AddCommGroup A] [Fintype A]
    (S : Finset (ShareIndex r)) (h : S ≠ Finset.univ) (θ φ : A)
    (f : (ShareIndex r → Option A) → ℝ) :
    mean (Fin r → A) (fun x => f (seenShares S θ x)) =
      mean (Fin r → A) (fun x => f (seenShares S φ x)) := by
  rw [← mean_equiv (shareReindex S θ φ) (fun x => f (seenShares S φ x))]
  exact mean_congr fun x => congrArg f (share_reindex_visible S θ φ (fun he => (h he).elim) x)

/-- Drawing the secret and all masks uniformly is equivalent to drawing a
uniform complete share vector. The inverse takes its sum and ordinary masks. -/
def allSharesEquiv [AddCommGroup A] (r : Nat) :
    (A × (Fin r → A)) ≃ (ShareIndex r → A) where
  toFun p := share p.1 p.2
  invFun x := (∑ j, x j, fun j => x (some j))
  left_inv p := Prod.ext (full_share_sum_recovers_mechanism p.1 p.2) rfl
  right_inv x := by
    funext j
    cases j
    · change (∑ j, x j) - ∑ i, x (some i) = x none
      rw [Fintype.sum_option]
      exact add_sub_cancel_right _ _
    · rfl

theorem proper_share_subset_uniform [AddCommGroup A] [Fintype A] [DecidableEq A]
    (S : Finset (ShareIndex r)) (hS : S ≠ Finset.univ) (θ : A)
    (values : ↥S → A) :
    eventProbability (Fin r → A) (fun x => (fun j : ↥S => share θ x j.val) = values) =
      1 / (Fintype.card A : ℝ)^S.card := by
  classical
  let f (s : ShareIndex r → A) :=
    @bit ((fun j : ↥S => s j.val) = values) (Classical.propDecidable _)
  have hc (φ : A) :
      mean (Fin r → A) (fun x => f (share φ x)) = mean (Fin r → A) (fun x => f (share θ x)) := by
    rw [← mean_equiv (shareReindex S φ θ) (fun x => f (share θ x))]
    apply mean_congr
    intro x
    have he : (fun j : ↥S => share φ x j.val) =
        fun j : ↥S => share θ (shareReindex S φ θ x) j.val := by
      funext j
      have hz := congrFun (share_reindex_visible S φ θ (fun hf => (hS hf).elim) x) j.val
      simpa only [seenShares,if_pos j.property,Option.some.injEq] using hz
    change @bit (_ = values) (Classical.propDecidable _) = @bit (_ = values) (Classical.propDecidable _)
    rw [he]
  change mean (Fin r → A) (fun x => f (share θ x)) = _
  calc
    _ = mean A (fun φ => mean (Fin r → A) (fun x => f (share φ x))) := by
      simp_rw [hc,mean_const]
    _ = mean (ShareIndex r → A) f := by
      rw [← mean_prod (fun φ x => f (share φ x))]
      exact mean_equiv (allSharesEquiv r) f
    _ = _ := by
      let e := Equiv.piEquivPiSubtypeProd (fun j : ShareIndex r => j ∈ S) (fun _ => A)
      rw [← mean_equiv e.symm f]
      have he (p : (↥S → A) × ({i : ShareIndex r // i ∉ S} → A)) :
          f (e.symm p) = @bit (p.1 = values) (Classical.propDecidable _) := by
        have hh : (fun j : ↥S => e.symm p j.val) = p.1 := congrArg Prod.fst (e.apply_symm_apply p)
        by_cases hp : p.1 = values <;> simp [f,hh,bit,hp]
      simp_rw [he]
      rw [mean_prod (fun a (_ : {i : ShareIndex r // i ∉ S} → A) =>
        @bit (a = values) (Classical.propDecidable _))]
      simp only [mean_const]
      change eventProbability (↥S → A) (fun a => a = values) = _
      rw [event_probability_eq,probability_eq_single,Fintype.card_fun,Fintype.card_coe,Nat.cast_pow]


abbrev ShareExposure (n d : Nat) (r : Fin d → Nat) :=
  Fin n → (i : Fin d) → Finset (ShareIndex (r i))

abbrev ShareMasks (n : Nat) {d : Nat} (r : Fin d → Nat) (A : Type*) :=
  Fin n → (i : Fin d) → Fin (r i) → A

abbrev ShareValues (n : Nat) {d : Nat} (r : Fin d → Nat) (A : Type*) :=
  Fin n → (i : Fin d) → ShareIndex (r i) → Option A

def shareObserved [AddCommGroup A] (E : ShareExposure n d r) (θ : Library d A)
    (masks : ShareMasks n r A) : ShareValues n r A :=
  fun j i => seenShares (E j i) (θ i) (masks j i)

def shareRecovered (E : ShareExposure n d r) : Finset (Fin d) :=
  Finset.univ.filter (fun i => ∃ j, E j i = Finset.univ)

@[simp] theorem mem_shareRecovered (E : ShareExposure n d r) (i : Fin d) :
    i ∈ shareRecovered E ↔ ∃ j, E j i = Finset.univ := by simp [shareRecovered]

noncomputable def recoverShares [AddCommGroup A] (E : ShareExposure n d r) (t : ShareValues n r A) : Library d A :=
  fun i => if h : i ∈ shareRecovered E then
    ∑ j, (t (Classical.choose ((mem_shareRecovered E i).mp h)) i j).getD 0
  else 0

theorem recover_shares_correct [AddCommGroup A] (E : ShareExposure n d r)
    (θ : Library d A) (x : ShareMasks n r A) :
    Compatible (shareRecovered E) (recoverShares E (shareObserved E θ x)) θ := by
  intro i hi
  have h := Classical.choose_spec ((mem_shareRecovered E i).mp hi)
  simp only [recoverShares,dif_pos hi,shareObserved,h,seenShares,Finset.mem_univ,if_true,Option.getD_some,
    full_share_sum_recovers_mechanism]

noncomputable def shareTranscriptReindex [AddCommGroup A] (E : ShareExposure n d r) (θ φ : Library d A) :
    ShareMasks n r A ≃ ShareMasks n r A :=
  Equiv.piCongrRight fun j => Equiv.piCongrRight fun i => shareReindex (E j i) (θ i) (φ i)

theorem share_transcript_reindex [AddCommGroup A] (E : ShareExposure n d r)
    (θ φ : Library d A) (h : Compatible (shareRecovered E) θ φ) (x : ShareMasks n r A) :
    shareObserved E θ x = shareObserved E φ (shareTranscriptReindex E θ φ x) := by
  funext j i
  exact share_reindex_visible _ _ _ (fun he => h i ((mem_shareRecovered E i).mpr ⟨j,he⟩)) _

noncomputable section

theorem hyperedge_transcript_constant_likelihood [AddCommGroup A] [Fintype A]
    (E : ShareExposure n d r) (base θ : Library d A) (x : ShareMasks n r A) :
    eventProbability (ShareMasks n r A) (fun y => shareObserved E θ y = shareObserved E base x) =
      @ite ℝ (Compatible (shareRecovered E) θ base) (Classical.propDecidable _)
        (eventProbability (ShareMasks n r A) (fun y => shareObserved E base y = shareObserved E base x)) 0 := by
  classical
  by_cases h : Compatible (shareRecovered E) θ base
  · rw [if_pos h]
    unfold eventProbability probability
    rw [← mean_equiv (shareTranscriptReindex E θ base)
      (fun y => @bit (shareObserved E base y = shareObserved E base x) (Classical.propDecidable _))]
    apply mean_congr
    intro y
    rw [← share_transcript_reindex E θ base h y]
  · rw [if_neg h]
    have he (y : ShareMasks n r A) : shareObserved E θ y ≠ shareObserved E base x := by
      intro ht
      apply h
      intro i hi
      have h₁ := recover_shares_correct E θ y i hi
      rw [ht] at h₁
      exact h₁.symm.trans (recover_shares_correct E base x i hi)
    simp [eventProbability,probability,bit,he,mean_const]

def hyperedgeJoint [AddCommGroup A] [Fintype A] [Fintype P]
    (seed : Law P) (expose : P → ShareExposure n d r) :
    Law (Library d A × (P × ShareValues n r A)) :=
  observationJoint seed (fun p => shareObserved (expose p))

/-- Conditioning on the actual window labels and values gives a uniform law on
compatible libraries. The free coordinates form a full independent product. -/
theorem fresh_hyperedge_transcript_posterior [AddCommGroup A] [Fintype A] [Fintype P]
    (seed : Law P) (expose : P → ShareExposure n d r) (p : P) (hp : 0 < seed.weight p)
    (base θ : Library d A) (x : ShareMasks n r A) :
    jointPosterior (hyperedgeJoint seed expose) (p,shareObserved (expose p) base x) θ =
      @ite ℝ (Compatible (shareRecovered (expose p)) θ base) (Classical.propDecidable _)
        (1 / (Fintype.card A : ℝ) ^ (d-(shareRecovered (expose p)).card)) 0 := by
  classical
  let S := shareRecovered (expose p)
  have h := observation_posterior_uniform_fiber seed (fun p => shareObserved (expose p))
    p hp base θ x (Compatible S · base) (fun _ _ => rfl)
    (fun w => hyperedge_transcript_constant_likelihood (expose p) base w x)
  have hc : (compatibleWorlds (Compatible S · base)).card = Fintype.card A ^ (d-S.card) := by
    rw [compatible_worlds_card,Nat.card_congr (unknown_coordinates_uniform S base),
      Nat.card_eq_fintype_card,Fintype.card_fun,Fintype.card_subtype_compl,
      Fintype.card_fin,Fintype.card_coe]
  rw [hc,Nat.cast_pow] at h
  by_cases ht : Compatible S θ base
  · rw [if_pos ht] at h ⊢
    exact h
  · rw [if_neg ht] at h ⊢
    exact h

theorem hyperedge_posterior_resampling [AddCommGroup A] [Fintype A]
    (E : ShareExposure n d r) (f : Library d A → ShareValues n r A → ℝ) :
    mean (Library d A) (fun θ => mean (ShareMasks n r A) (fun x => f θ (shareObserved E θ x))) =
      mean (Library d A) (fun θ => mean (ShareMasks n r A) (fun x => mean (Library d A)
        (fun free => f (complete (shareRecovered E) θ free) (shareObserved E θ x)))) := by
  let use (p : Library d A × Library d A) :=
    mean (ShareMasks n r A) (fun x => f p.1 (shareObserved E p.1 x))
  calc
    _ = mean (Library d A × Library d A) use := by
      rw [show mean (Library d A × Library d A) use =
        mean (Library d A) (fun θ => mean (Library d A) (fun _ => mean (ShareMasks n r A)
          (fun x => f θ (shareObserved E θ x)))) from mean_prod
          (fun θ (_ : Library d A) => mean (ShareMasks n r A) (fun x => f θ (shareObserved E θ x)))]
      simp only [mean_const]
    _ = mean (Library d A × Library d A) (fun p => use (swapUnknown (shareRecovered E) p)) :=
      (mean_equiv (swapUnknown (shareRecovered E)) use).symm
    _ = mean (Library d A × Library d A) (fun p => mean (ShareMasks n r A)
        (fun x => f (complete (shareRecovered E) p.1 p.2) (shareObserved E p.1 x))) := by
      apply mean_congr
      rintro ⟨θ,free⟩
      let θ' := complete (shareRecovered E) θ free
      let e := shareTranscriptReindex E θ' θ
      change mean (ShareMasks n r A) (fun x => f θ' (shareObserved E θ' x)) = _
      rw [← mean_equiv e (fun x => f θ' (shareObserved E θ x))]
      exact mean_congr fun x =>
        congrArg (f θ') (share_transcript_reindex E θ' θ (complete_agrees _ _ _) x)
    _ = _ := by
      rw [mean_prod (fun θ free => mean (ShareMasks n r A)
        (fun x => f (complete (shareRecovered E) θ free) (shareObserved E θ x)))]
      exact mean_congr fun _ => mean_comm _

end
end RSE.Predictive
