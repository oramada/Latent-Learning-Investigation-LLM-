import RSE.Advanced.AdaptiveLabels

open scoped BigOperators

namespace RSE.Advanced

open Latent

noncomputable section

def swapUnknown (S : Finset (Fin d)) : (Library d A × Library d A) ≃ (Library d A × Library d A) where
  toFun := fun p => (complete S p.1 p.2, complete S p.2 p.1)
  invFun := fun p => (complete S p.1 p.2, complete S p.2 p.1)
  left_inv := by
    rintro ⟨x,y⟩
    apply Prod.ext <;> funext i <;> by_cases h : i ∈ S <;> simp [complete,h]
  right_inv := by
    rintro ⟨x,y⟩
    apply Prod.ext <;> funext i <;> by_cases h : i ∈ S <;> simp [complete,h]

theorem complete_agrees (S : Finset (Fin d)) (base free : Library d A) :
    Compatible S (complete S base free) base := by
  intro i hi
  simp [complete, hi]

theorem complete_congr (S : Finset (Fin d)) (base other free : Library d A)
    (h : Compatible S base other) : complete S base free = complete S other free := by
  funext i
  by_cases hi : i ∈ S
  · simp [complete, hi, h i hi]
  · simp [complete,hi]

theorem posterior_resampling [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (f : Library d A → MaskedValues n d A → ℝ) :
    mean (Library d A) (fun θ => mean (Masks n d A) (fun x => f θ (observed E θ x))) =
      mean (Library d A) (fun θ => mean (Masks n d A) (fun x => mean (Library d A)
        (fun free => f (complete (revealed E) θ free) (observed E θ x)))) := by
  let use (p : Library d A × Library d A) := mean (Masks n d A)
    (fun x => f p.1 (observed E p.1 x))
  calc
    _ = mean (Library d A × Library d A) use := by
      rw [show mean (Library d A × Library d A) use =
        mean (Library d A) (fun θ => mean (Library d A) (fun _ => mean (Masks n d A)
          (fun x => f θ (observed E θ x)))) from mean_prod (fun θ _ =>
            mean (Masks n d A) (fun x => f θ (observed E θ x)))]
      simp only [mean_const]
    _ = mean (Library d A × Library d A) (fun p => use (swapUnknown (revealed E) p)) :=
      (mean_equiv (swapUnknown (revealed E)) use).symm
    _ = mean (Library d A × Library d A) (fun p => mean (Masks n d A)
        (fun x => f (complete (revealed E) p.1 p.2) (observed E p.1 x))) := by
      apply mean_congr
      rintro ⟨θ,free⟩
      let θ' := complete (revealed E) θ free
      let e := reindexMasks E θ' θ
      change mean (Masks n d A) (fun x => f θ' (observed E θ' x)) = _
      rw [← mean_equiv e (fun x => f θ' (observed E θ x))]
      apply mean_congr
      intro x
      exact congrArg (f θ') (observed_reindex E θ' θ (complete_agrees _ _ _) x)
    _ = _ := by
      rw [mean_prod (fun θ free => mean (Masks n d A)
        (fun x => f (complete (revealed E) θ free) (observed E θ x)))]
      apply mean_congr
      intro θ
      exact mean_comm _

def recoverValues [AddGroup A] (E : Exposure n d) (t : MaskedValues n d A) : Library d A :=
  fun i => if hi : i ∈ revealed E then
    let j := Classical.choose ((mem_revealed E i).mp hi)
    (t j i).2.getD 0 - (t j i).1.getD 0
  else 0

theorem recoverValues_correct [AddCommGroup A] (E : Exposure n d) (θ : Library d A) (x : Masks n d A) :
    Compatible (revealed E) (recoverValues E (observed E θ x)) θ := by
  intro i hi
  have h := Classical.choose_spec ((mem_revealed E i).mp hi)
  simp only [recoverValues,dif_pos hi,observed,h.1,h.2,if_true,Option.getD_some]
  abel

def experimentAccuracy [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (w : Fin d → ℝ) (k : Nat) (policy : MaskedValues n d A → Policy d A) : ℝ :=
  mean (Library d A) (fun θ => mean (Masks n d A) (fun x =>
    let p := policy (observed E θ x)
    ∑ i, w i * bit (θ i = p.predict (run p.ask θ k) i)))

theorem experiment_conditioning [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (w : Fin d → ℝ) (k : Nat) (policy : MaskedValues n d A → Policy d A) :
    experimentAccuracy E w k policy =
      mean (Library d A) (fun θ => mean (Masks n d A) (fun x =>
        let t := observed E θ x
        weightedAccuracy (revealed E) (recoverValues E t) w (policy t) k)) := by
  unfold experimentAccuracy
  rw [posterior_resampling E (fun θ t =>
    let p := policy t
    ∑ i, w i * bit (θ i = p.predict (run p.ask θ k) i))]
  apply mean_congr
  intro θ
  apply mean_congr
  intro x
  apply mean_congr
  intro free
  rw [complete_congr (revealed E) (recoverValues E (observed E θ x)) θ free
    (recoverValues_correct E θ x)]

theorem masked_experiment_optimal [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : Exposure n d) (fallback : Fin d) (w : Fin d → ℝ)
    (hn : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : Nat) :
    (∀ policy : MaskedValues n d A → Policy d A,
      experimentAccuracy E w k policy ≤ weightedOpt (chance A) w (revealed E) k) ∧
    ∃ policy : MaskedValues n d A → Policy d A,
      experimentAccuracy E w k policy = weightedOpt (chance A) w (revealed E) k := by
  constructor
  · intro policy
    rw [experiment_conditioning, ← mean_const (Library d A) (weightedOpt _ _ _ _)]
    apply mean_mono
    intro θ
    rw [← mean_const (Masks n d A) (weightedOpt _ _ _ _)]
    exact mean_mono fun x => weighted_upper _ _ _ hn ht _ _
  · have h (t : MaskedValues n d A) := weighted_attained fallback (revealed E)
      (recoverValues E t) w hn ht k
    choose p hp using h
    refine ⟨p, ?_⟩
    rw [experiment_conditioning]
    simp only [hp,mean_const]

end
end RSE.Advanced
