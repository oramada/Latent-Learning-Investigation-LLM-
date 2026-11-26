import RSE.Advanced.GraphDifferenceWorld
import RSE.Advanced.ObservationInformation

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

variable {A V P : Type*}

private theorem coordinate_probability {B : Type*} [Fintype B] [Nonempty B]
    (n : Nat) (test : Fin n → B → Prop) :
    eventProbability (Fin n → B) (fun s => ∀ i, test i (s i)) =
      ∏ i, eventProbability B (test i) := by
  classical
  induction n with
  | zero => simp [eventProbability,probability,bit,mean_const]
  | succ n ih =>
    rw [Fin.prod_univ_succ]
    unfold eventProbability probability at ih ⊢
    rw [mean_fin_succ]
    have split (x : B) (xs : Fin n → B) :
        @bit (∀ i, test i (Fin.cons (α := fun _ => B) x xs i)) (Classical.propDecidable _) =
          @bit (test 0 x) (Classical.propDecidable _) *
            @bit (∀ i, test i.succ (xs i)) (Classical.propDecidable _) := by
      by_cases hx : test 0 x <;> by_cases hs : ∀ i, test i.succ (xs i) <;>
        simp [bit,Fin.forall_fin_succ,hx,hs]
    simp_rw [split,mean_const_mul]
    rw [ih (fun i => test i.succ)]
    exact mean_mul_const _ _

def nonemptyExposures (H : Fin n → Finset V) : Finset (Fin n) :=
  Finset.univ.filter fun j => (H j).Nonempty

theorem difference_mask_likelihood [AddCommGroup A] [Fintype A] [Fintype V] [DecidableEq V]
    [DecidableEq A] (H : Fin n → Finset V) (base : V → A) (x : Fin n → A) :
    probability (Fin n → A) (fun y => differenceObserved H base y = differenceObserved H base x) =
      (1 / (Fintype.card A : ℝ)) ^ (nonemptyExposures H).card := by
  classical
  let test (j : Fin n) (a : A) := (H j).Nonempty → a = x j
  have hr (y : Fin n → A) :
      differenceObserved H base y = differenceObserved H base x ↔ ∀ j, test j (y j) := by
    constructor
    · intro h j hj
      obtain ⟨v,hv⟩ := hj
      have he : base v + y j = base v + x j := by
        simpa [differenceObserved,hv] using congrFun (congrFun h j) v
      exact add_left_cancel he
    · intro h
      funext j v
      by_cases hv : v ∈ H j
      · simp [differenceObserved,hv,h j ⟨v,hv⟩]
      · simp [differenceObserved,hv]
  rw [← event_probability_eq]
  calc
    _ = eventProbability (Fin n → A) (fun y => ∀ j, test j (y j)) :=
      event_probability_congr hr
    _ = ∏ j, eventProbability A (test j) := coordinate_probability n test
    _ = _ := by
      have h (j : Fin n) : eventProbability A (test j) =
          if (H j).Nonempty then 1 / (Fintype.card A : ℝ) else 1 := by
        by_cases he : (H j).Nonempty
        · rw [if_pos he,← probability_eq_single (x j),← event_probability_eq]
          exact event_probability_congr (fun a => by simp [test,he])
        · simp [test,he,eventProbability,probability,bit,mean_const]
      simp_rw [h]
      rw [← Finset.prod_filter]
      simp [nonemptyExposures]

private theorem graph_compatible_count [AddCommGroup A] [Fintype A] [Fintype V] [DecidableEq V]
    (H : Fin n → Finset V) (base : V → A) :
    (compatibleWorlds (fun θ => SameDifferences (graphComponents H) θ base)).card =
      Fintype.card A ^ Nat.card (Quotient (graphComponents H)) := by
  classical
  letI : Fintype (Quotient (graphComponents H)) := Fintype.ofFinite _
  letI : Fintype {θ : V → A // SameDifferences (graphComponents H) θ base} := Fintype.ofFinite _
  rw [compatible_worlds_card,Nat.card_eq_fintype_card,Nat.card_eq_fintype_card]
  exact difference_posterior_cardinality _ _

def differenceJoint [AddCommGroup A] [Fintype A] [Fintype V] [DecidableEq V] [Fintype P]
    (seed : Law P) (H : P → Fin n → Finset V) :
    Law ((V → A) × (P × (Fin n → V → Option A))) :=
  observationJoint seed (fun p => differenceObserved (H p))

theorem difference_posterior_uniform [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype V] [DecidableEq V] [Fintype P]
    (seed : Law P) (H : P → Fin n → Finset V) (p : P) (hp : 0 < seed.weight p)
    (base θ : V → A) (x : Fin n → A) :
    jointPosterior (differenceJoint seed H) (p,differenceObserved (H p) base x) θ =
      @ite ℝ (SameDifferences (graphComponents (H p)) θ base) (Classical.propDecidable _)
        (1 / (Fintype.card A : ℝ) ^ Nat.card (Quotient (graphComponents (H p)))) 0 := by
  classical
  have h := observation_posterior_uniform_fiber seed (fun p => differenceObserved (H p))
    p hp base θ x (fun w => SameDifferences (graphComponents (H p)) w base)
    (show SameDifferences (graphComponents (H p)) base base from fun _ _ _ => rfl)
    (fun w => by simpa only [event_probability_eq] using difference_likelihood (H p) w base x)
  simpa only [graph_compatible_count,Nat.cast_pow,differenceJoint] using h

theorem difference_posterior_surprisal [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype V] [DecidableEq V] [Fintype P]
    (seed : Law P) (H : P → Fin n → Finset V) (p : P) (hp : 0 < seed.weight p)
    (base : V → A) (x : Fin n → A) :
    -Real.log (jointPosterior (differenceJoint seed H) (p,differenceObserved (H p) base x) base) =
      (Nat.card (Quotient (graphComponents (H p))) : ℝ) * Real.log (Fintype.card A) := by
  rw [difference_posterior_uniform seed H p hp base base x,if_pos (show SameDifferences (graphComponents (H p)) base base from fun _ _ _ => rfl)]
  simp [one_div,Real.log_pow]

theorem difference_posterior_entropy [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype V] [DecidableEq V] [Fintype P]
    (seed : Law P) (H : P → Fin n → Finset V) (p : P) (hp : 0 < seed.weight p)
    (base : V → A) (x : Fin n → A) :
    transcriptPosteriorEntropy (differenceJoint seed H) (p,differenceObserved (H p) base x) =
      (Nat.card (Quotient (graphComponents (H p))) : ℝ) * Real.log (Fintype.card A) := by
  classical
  let S := compatibleWorlds (fun y => SameDifferences (graphComponents (H p)) y base)
  have hS : S.Nonempty := ⟨base,(mem_compatibleWorlds _ _).mpr (fun _ _ _ => rfl)⟩
  rw [transcript_posterior_entropy_of_flat _ _ S hS]
  · simp [S,graph_compatible_count,Nat.cast_pow,Real.log_pow]
  · intro y
    rw [difference_posterior_uniform seed H p hp base y x]
    simp [S,graph_compatible_count,Nat.cast_pow]

/-- The exposure draw is public. The mutual information of the whole transcript
is the number of vertices minus the expected component count, in units of log q. -/
theorem difference_information_exact [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype V] [DecidableEq V] [Fintype P] (seed : Law P) (H : P → Fin n → Finset V) :
    fullTranscriptMI (differenceJoint (A := A) seed H) =
      ((Fintype.card V : ℝ) -
        expect seed (fun p => (Nat.card (Quotient (graphComponents (H p))) : ℝ))) *
        Real.log (Fintype.card A) := by
  classical
  let observe := fun p => differenceObserved (A := A) (H p)
  let J := observationJoint seed observe
  let components (p : P) := Nat.card (Quotient (graphComponents (H p)))
  let count : P × (Fin n → V → Option A) → Nat := fun u => Fintype.card A ^ components u.1
  have hflat (θ : V → A) (t : P × (Fin n → V → Option A)) (hs : 0 < J.weight (θ,t)) :
      0 < count t ∧ jointPosterior J t θ = 1 / (count t : ℝ) := by
    rcases t with ⟨p,t⟩
    obtain ⟨hp,x,rfl⟩ := observation_joint_supported seed observe hs
    refine ⟨pow_pos Fintype.card_pos _, ?_⟩
    rw [show J = differenceJoint seed H from rfl,
      difference_posterior_uniform seed H p hp θ θ x,
      if_pos (show SameDifferences (graphComponents (H p)) θ θ from fun _ _ _ => rfl)]
    simp [count,components,Nat.cast_pow]
  change fullTranscriptMI J = _
  rw [uniform_posterior_information J (observation_left_uniform seed observe) count hflat,
    expect_right_marginal,observation_joint_expect, Fintype.card_fun,Nat.cast_pow,Real.log_pow]
  simp only [Function.comp_apply,count,Nat.cast_pow,Real.log_pow,mean_const]
  have hw : expect seed (fun p => (components p : ℝ) * Real.log (Fintype.card A)) =
      expect seed (fun p => (components p : ℝ)) * Real.log (Fintype.card A) := by
    simp only [expect, Finset.sum_mul, mul_assoc]
  rw [hw]
  ring

end
end RSE.Advanced
