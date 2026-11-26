import RSE.Representation.MainResults

open scoped BigOperators
namespace RSE.Representation
open Advanced Latent Predictive
noncomputable section

theorem binary_unobserved_brier_floor :
    brierFloor (point ()) (fun _ => Information.uniform Bool) = 1/2 := by
  norm_num [brierFloor, Information.uniform, Fintype.sum_bool, Fintype.card_bool]

theorem binary_observed_brier_floor (b : Bool) :
    brierFloor (point ()) (fun _ => point b) = 0 := by
  cases b <;> norm_num [brierFloor,point,bit,Fintype.sum_bool,expect]

theorem binary_chance_and_known_accuracy (b : Bool) :
    readoutAccuracy (point ()) (fun _ => Information.uniform Bool) (fun _ => b) = 1/2 ∧
    readoutAccuracy (point ()) (fun _ => point b) (fun _ => b) = 1 := by
  norm_num [readoutAccuracy,Information.uniform,point,bit,Fintype.card_bool,expect]

private def fixtureWeights : Fin 1 → ℝ := fun _ => 1
private def fixtureShares : Fin 1 → ℕ := fun _ => 0
private def fixtureFull (_ : Unit) (i : Fin 1) : Finset (ShareIndex (fixtureShares i)) :=
  Finset.univ
private def fixtureEmpty (_ : Unit) (i : Fin 1) : Finset (ShareIndex (fixtureShares i)) :=
  ∅

private theorem fixture_full_recovered (s : Fin 1 → Unit) :
    recovered (fullyVisible fixtureFull) s = Finset.univ := by
  ext i
  simp [mem_recovered, fullyVisible, fixtureFull, Fin.pos_iff_nonempty]

private theorem fixture_empty_recovered (s : Fin 1 → Unit) :
    recovered (fullyVisible fixtureEmpty) s = ∅ := by
  ext i
  have h (j : Fin 1) : fixtureEmpty (s j) i ≠ Finset.univ := by
    intro he
    have hx : (none : ShareIndex (fixtureShares i)) ∈ fixtureEmpty (s j) i := by
      rw [he]
      simp
    simp [fixtureEmpty] at hx
  simp [mem_recovered, fullyVisible, h]

theorem one_masked_coordinate_public_gap :
    publicCurve (point (fun _ : Fin 1 => ())) fixtureFull (chance (ZMod 2)) fixtureWeights 0 -
      publicCurve (point (fun _ : Fin 1 => ())) fixtureEmpty (chance (ZMod 2)) fixtureWeights 0 = 1/2 := by
  norm_num [publicCurve,fixture_full_recovered,fixture_empty_recovered,
    weightedOpt,topK_zero,coveredWeight,fixtureWeights,chance,ZMod.card]

theorem masked_four_fifths_fixture :
    let f : Bool → ℝ := fun b => if b then 4/5 else 1/5
    sqError f (oneHot true) = 2/25 ∧ argmax f = true ∧
      (1:ℝ)/2 - 2 * sqError f (oneHot true) = 17/50 := by
  let f : Bool → ℝ := fun b => if b then 4/5 else 1/5
  change sqError f (oneHot true) = 2/25 ∧ argmax f = true ∧
      (1:ℝ)/2 - 2 * sqError f (oneHot true) = 17/50
  have hs : sqError f (oneHot true) = 2/25 := by
    norm_num [sqError,Fintype.sum_bool,f,oneHot]
  have hd := best_ge f true
  change f true ≤ f (argmax f) at hd
  have hm : argmax f = true := by
    cases he : argmax f
    · norm_num [f,he] at hd
    · rfl
  exact ⟨hs,hm,by norm_num [hs]⟩

theorem binary_codebook_minimum :
    (∀ a b : Option (ZMod 2), a ≠ b → (1:ℝ)/2 ≤ sqError (code a) (code b)) ∧
    sqError (code (none : Option (ZMod 2))) (code (some (0 : ZMod 2))) = 1/2 := by
  have h : 1 - chance (ZMod 2) = 1/2 := by norm_num [chance,ZMod.card]
  exact ⟨fun a b hn => h ▸ posterior_codebook_separated a b hn, by rw [uniform_oneHot_distance,h]⟩

theorem nonzero_budgets_at_ideal_tie_abstain :
    certify 0 (-(1:ℝ)/10) (1/10) = .abstain := by
  norm_num [certify]

theorem absorbing_two_step_fixture :
    let law := Information.uniform (Fin 10)
    let p := expect law (fun t => bit (t ≠ 0))
    let both := expect (independentLaw law law) (fun u => bit (u.1 ≠ 0) * bit (u.2 ≠ 0))
    p = 9/10 ∧ both = (9/10) * p ∧ both = 81/100 := by
  let law := Information.uniform (Fin 10)
  have h (t : Fin 10) : bit (t ≠ 0) = 1 - bit (t = 0) := by
    by_cases ht : t = 0 <;> simp [bit,ht]
  have hp : expect law (fun t => bit (t ≠ 0)) = 9/10 := by
    simp_rw [h]
    rw [expect_sub,expect_const,uniform_expect_mean]
    change 1 - probability (Fin 10) (fun t => t = 0) = _
    norm_num [probability_eq_single]
  have hb : expect (independentLaw law law) (fun u => bit (u.1 ≠ 0) * bit (u.2 ≠ 0)) =
      (9/10) * (9/10) := by
    rw [expect_independent]
    have hm (t : Fin 10) :
        expect law (fun a => bit (a ≠ 0) * bit (t ≠ 0)) = (9/10) * bit (t ≠ 0) := by
      calc
        _ = expect law (fun a => bit (t ≠ 0) * bit (a ≠ 0)) := by
          exact congrArg (expect law) (funext fun a => mul_comm _ _)
        _ = _ := by rw [expect_scale,hp,mul_comm]
    simp_rw [hm,expect_scale,hp]
  exact ⟨hp,by rw [hb,hp],by rw [hb]; norm_num⟩

theorem chain_intervention_fixture (ε : ℝ) :
    propagated (fun _ => ε) (fun _ _ => 2) (fun j => j == 1) 1 = ε := by
  exact intervention_cuts_error_propagation _ _ _ _ rfl

theorem chain_zero_one_coefficients (ε : ℝ) :
    chainError ε 0 2 = ε ∧ chainError ε 1 2 = 3 * ε := by
  norm_num [chainError]
  ring

/-- The discarded bit occurs in the transcript but the retained bit is the
whole decision-relevant world. The same equality holds for every finite reward. -/
theorem lossy_transcript_exact_summary_fixture {D : Type*} [Fintype D] [Nonempty D]
    (r : Bool → D → ℝ) :
    let J := mapLaw (Information.uniform (Bool × Bool)) (fun t => (t.1,t))
    let E : Bool × Bool → Law Bool := fun t => point t.1
    value J r = value (representationMarginal (represent J E)) r ∧
      ¬Function.Injective (Prod.fst : Bool × Bool → Bool) := by
  let P := Information.uniform (Bool × Bool)
  let J := mapLaw P (fun (t : Bool × Bool) => (t.1,t))
  let E : Bool × Bool → Law Bool := fun t => point t.1
  let s : Bool → D := fun x => best (r x)
  have h₁ : value J r ≤ expect P (fun t => r t.1 (s t.1)) := by
    unfold value decisionScore
    rw [expect_mapLaw]
    exact expect_mono _ (fun t => best_ge (r t.1) _)
  have h₂ : expect P (fun t => r t.1 (s t.1)) ≤ value (representationMarginal (represent J E)) r := by
    have he : decisionScore (representationMarginal (represent J E)) r s =
        expect P (fun t => r t.1 (s t.1)) := by
      simp [decisionScore, representationMarginal, represent, E, J, Function.comp_def]
    exact he ▸ (finite_decision_value_attained _ r).2 s
  refine ⟨le_antisymm (h₁.trans h₂) (representation_value_le_transcript_value J E r), ?_⟩
  intro hinj
  have h : (false,false) = (false,true) := hinj rfl
  exact Bool.false_ne_true (congrArg Prod.snd h)

theorem zero_observations_and_labels_fixture :
    publicCurve (point (fun i : Fin 0 => Fin.elim0 i)) fixtureFull
      (chance (ZMod 2)) fixtureWeights 0 = 1/2 := by
  have h (s : Fin 0 → Unit) : recovered (fullyVisible fixtureFull) s = ∅ := by
    ext i
    simp [mem_recovered]
  norm_num [publicCurve,h,weightedOpt,topK_zero,coveredWeight,chance,ZMod.card]

theorem repeated_legal_label_fixture (θ : Library 1 (ZMod 2)) :
    run (queryPlan (0 : Fin 1) ∅ θ []).ask θ 3 =
      [(0,θ 0),(0,θ 0),(0,θ 0)] ∧
    acquired ∅ (run (queryPlan (0 : Fin 1) ∅ θ []).ask θ 3) = {0} := by
  constructor
  · rfl
  · simp [run, queryPlan, acquired]

theorem zero_weight_recovery_fixture :
    (∑ i : Fin 2, (if i = 0 then (1:ℝ) else 0) *
      (if i = 0 then (0:ℝ) else 1)) = 0 ∧
    (∑ i : Fin 2, if i = 0 then (0:ℝ) else 1) = 1 := by
  norm_num [Fin.sum_univ_two]

theorem zero_label_certificate_verdicts :
    certify 0 (17/50) (1/2) = .first ∧
    certify 0 (-(1:ℝ)/2) (-(17:ℝ)/50) = .second ∧
    certify 0 0 0 = .equivalent ∧
    certify 0 (-(1:ℝ)/10) (1/5) = .abstain := by
  norm_num [certify]

end
end RSE.Representation
