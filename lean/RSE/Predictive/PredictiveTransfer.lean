import RSE.Predictive.HyperedgePosterior
import RSE.Advanced.CoverageScaling
import RSE.SampleComplexity
import RSE.Predictive.Accessibility

open scoped BigOperators

namespace RSE.Predictive

open Advanced Latent

variable {d n : Nat} {r : Fin d → Nat} {A S U : Type*}

noncomputable section

/-- Average over the uniform library and fresh masks for one fixed public
exposure sequence. -/
def accuracyGivenExposure [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : ShareExposure n d r) (w : Fin d → ℝ) (k : Nat)
    (policy : ShareValues n r A → Policy d A) : ℝ :=
  mean (Library d A) (fun θ => mean (ShareMasks n r A) (fun x =>
    let p := policy (shareObserved E θ x)
    ∑ i, w i * bit (θ i = p.predict (run p.ask θ k) i)))

def hyperedgeAccuracy [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype S] [Nonempty S]
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (w : Fin d → ℝ) (k : Nat)
    (policy : (Fin n → S) → ShareValues n r A → Policy d A) : ℝ :=
  mean (Fin n → S) (fun s => accuracyGivenExposure (fun j => expose (s j)) w k (policy s))

def fullyVisible (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (s : S) : Finset (Fin d) :=
  Finset.univ.filter fun i => expose s i = Finset.univ

theorem recovered_eq_hyperedge (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (s : Fin n → S) :
    shareRecovered (fun j => expose (s j)) = recovered (fullyVisible expose) s := by
  ext i
  simp [mem_recovered,fullyVisible]

def hyperedgeCurve [Fintype S] [Nonempty S] (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (c : ℝ) (w : Fin d → ℝ) (n k : Nat) : ℝ :=
  mean (Fin n → S) (fun s => weightedOpt c w (recovered (fullyVisible expose) s) k)

theorem accuracy_given_exposure_conditioning [AddCommGroup A] [Fintype A] [DecidableEq A]
    (E : ShareExposure n d r) (w : Fin d → ℝ) (k : Nat) (policy : ShareValues n r A → Policy d A) :
    accuracyGivenExposure E w k policy =
      mean (Library d A) (fun θ => mean (ShareMasks n r A) (fun x =>
        let t := shareObserved E θ x
        weightedAccuracy (shareRecovered E) (recoverShares E t) w (policy t) k)) := by
  unfold accuracyGivenExposure
  rw [hyperedge_posterior_resampling E (fun θ t =>
    let p := policy t
    ∑ i, w i * bit (θ i = p.predict (run p.ask θ k) i))]
  apply mean_congr
  intro θ
  apply mean_congr
  intro x
  apply mean_congr
  intro free
  rw [complete_congr (shareRecovered E) (recoverShares E (shareObserved E θ x)) θ free
    (recover_shares_correct E θ x)]

private theorem hyperedge_conditioning [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype S] [Nonempty S] (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (w : Fin d → ℝ) (k : Nat) (policy : (Fin n → S) → ShareValues n r A → Policy d A) :
    hyperedgeAccuracy expose w k policy =
      mean (Fin n → S) (fun s => mean (Library d A) (fun θ => mean (ShareMasks n r A) (fun x =>
        let E := fun j => expose (s j)
        let t := shareObserved E θ x
        weightedAccuracy (recovered (fullyVisible expose) s) (recoverShares E t) w (policy s t) k))) := by
  unfold hyperedgeAccuracy
  apply mean_congr
  intro s
  rw [accuracy_given_exposure_conditioning, recovered_eq_hyperedge expose s]

theorem hyperedge_adaptive_topk_optimal [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype S] [Nonempty S] (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (fallback : Fin d) (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (n k : Nat) :
    (∀ policy : (Fin n → S) → ShareValues n r A → Policy d A,
      hyperedgeAccuracy expose w k policy ≤ hyperedgeCurve expose (chance A) w n k) ∧
    ∃ policy : (Fin n → S) → ShareValues n r A → Policy d A,
      hyperedgeAccuracy expose w k policy = hyperedgeCurve expose (chance A) w n k := by
  constructor
  · intro p
    rw [hyperedge_conditioning]
    apply mean_mono
    intro s
    let v := weightedOpt (chance A) w (recovered (fullyVisible expose) s) k
    calc
      _ ≤ mean (Library d A) (fun _ => mean (ShareMasks n r A) (fun _ => v)) :=
        mean_mono fun _ => mean_mono fun _ => weighted_upper _ _ _ hw ht _ _
      _ = _ := by simp only [mean_const,v]
  · have h (s : Fin n → S) (t : ShareValues n r A) :=
      weighted_attained fallback (recovered (fullyVisible expose) s)
        (recoverShares (fun j => expose (s j)) t) w hw ht k
    choose p hp using h
    refine ⟨p,?_⟩
    rw [hyperedge_conditioning]
    simp only [hp,mean_const,hyperedgeCurve]

theorem hyperedge_zero_label_layout_law [Fintype S] [Nonempty S]
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (c : ℝ)
    (w : Fin d → ℝ) (ht : ∑ i, w i = 1) (n : Nat) :
    hyperedgeCurve expose c w n 0 =
      layoutAccuracy c w (oneHit (fullyVisible expose)) n :=
  zero_label_layout_law (fullyVisible expose) w ht c n

def geometricExposure (L W : Nat) (positions : (i : Fin d) → ShareIndex (r i) → Nat)
    (start : Starts L (windowWidth L W)) (i : Fin d) : Finset (ShareIndex (r i)) :=
  Finset.univ.filter fun j => start.val ≤ positions i j ∧ positions i j < start.val+windowWidth L W

theorem geometric_hyperedge_one_hit (L W : Nat) (positions : (i : Fin d) → ShareIndex (r i) → Nat)
    (i : Fin d) :
    oneHit (fullyVisible (geometricExposure L W positions)) i =
      (hyperedgeHit L W (Finset.univ.image (positions i)) : ℝ) := by
  have h : (Finset.univ.image (positions i)).Nonempty := ⟨positions i none,by simp⟩
  rw [hyperedge_hit_probability_exact _ _ _ h]
  unfold oneHit
  rw [← event_probability_eq]
  apply event_probability_congr
  intro s
  simp only [fullyVisible,Finset.mem_filter,Finset.mem_univ,true_and,geometricExposure]
  constructor
  · intro he p hp
    obtain ⟨j,_,rfl⟩ := Finset.mem_image.mp hp
    have hm : j ∈ Finset.univ.filter (fun j : ShareIndex (r i) =>
        s.val ≤ positions i j ∧ positions i j < s.val+windowWidth L W) := by
      rw [he]
      exact Finset.mem_univ _
    exact (Finset.mem_filter.mp hm).2
  · intro he
    apply Finset.eq_univ_of_forall
    intro j
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,he _ (Finset.mem_image.mpr ⟨j,Finset.mem_univ _,rfl⟩)⟩

def saturatedScore (p w : Fin d → ℝ) (n : Nat) : ℝ :=
  ∑ i, w i * (1 - (1 - p i)^n)

theorem layout_accuracy_eq_saturated (c : ℝ) (p w : Fin d → ℝ)
    (ht : ∑ i, w i = 1) (n : Nat) :
    layoutAccuracy c w p n = c + (1-c)*saturatedScore p w n := by
  simp only [layoutAccuracy,saturatedScore,mul_sub,mul_one,Finset.sum_sub_distrib,ht]
  ring

theorem predictive_order_sign_exact (c : ℝ) (hc : c < 1) (p q w : Fin d → ℝ)
    (ht : ∑ i, w i = 1) (n : Nat) :
    layoutAccuracy c w p n - layoutAccuracy c w q n =
      (1-c) * (saturatedScore p w n - saturatedScore q w n) ∧
    (layoutAccuracy c w p n > layoutAccuracy c w q n ↔
      saturatedScore p w n > saturatedScore q w n) ∧
    (layoutAccuracy c w p n = layoutAccuracy c w q n ↔
      saturatedScore p w n = saturatedScore q w n) := by
  simp only [layout_accuracy_eq_saturated _ _ _ ht]
  have hp : 0 < 1-c := by linarith
  refine ⟨by ring,?_,?_⟩
  · exact ⟨fun h => (mul_lt_mul_left hp).mp (lt_of_add_lt_add_left h),
      fun h => add_lt_add_left ((mul_lt_mul_left hp).mpr h) _⟩
  · exact ⟨fun h => mul_left_cancel₀ hp.ne' (add_left_cancel h), fun h => by rw [h]⟩

theorem zero_observations_tie (c : ℝ) (p w : Fin d → ℝ) (ht : ∑ i, w i = 1) :
    layoutAccuracy c w p 0 = c := by
  simp [layoutAccuracy,ht]

theorem one_observation_visibility (p w : Fin d → ℝ) :
    saturatedScore p w 1 = ∑ i, w i * p i := by simp [saturatedScore]

theorem hyperedge_curve_monotone [Fintype S] [Nonempty S]
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (c : ℝ) (hc : c ≤ 1)
    (w : Fin d → ℝ) (n : Nat) : Monotone (hyperedgeCurve expose c w n) := by
  intro k l h
  apply mean_mono
  intro s
  unfold weightedOpt
  exact add_le_add_left (mul_le_mul_of_nonneg_left
    (add_le_add_left (topK_monotone w _ h) _) (sub_nonneg.mpr hc)) _

theorem hyperedge_label_requirement_exact [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype S] [Nonempty S] (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (fallback : Fin d) (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1)
    (a : ℝ) (n k : Nat) :
    reaches (labelComplexity (hyperedgeCurve expose (chance A) w n) a) k ↔
      ∃ policy : (Fin n → S) → ShareValues n r A → Policy d A,
        a ≤ hyperedgeAccuracy expose w k policy := by
  rw [label_complexity_threshold_iff _ (hyperedge_curve_monotone _ _ (chance_le_one A) _ _)]
  obtain ⟨upper,p,hp⟩ := hyperedge_adaptive_topk_optimal (A := A) expose fallback w hw ht n k
  exact ⟨fun ha => ⟨p,ha.trans_eq hp.symm⟩,fun ⟨s,hs⟩ => hs.trans (upper s)⟩

theorem prior_averaged_zero_label_rule [Fintype U] (tasks : Law U) (w : U → Fin d → ℝ)
    (ht : ∀ u, ∑ i, w u i = 1) (c : ℝ) (p : Fin d → ℝ) (n : Nat) :
    expect tasks (fun u => layoutAccuracy c (w u) p n) =
      c + (1-c)*saturatedScore p (fun i => expect tasks (fun u => w u i)) n := by
  simp_rw [layout_accuracy_eq_saturated _ _ _ (ht _)]
  rw [expect_add,expect_const]
  have he (f : U → ℝ) : expect tasks (fun u => (1-c)*f u) = (1-c)*expect tasks f := by
    unfold expect
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun _ _ => by ring)
  rw [he]
  suffices h : expect tasks (fun u => saturatedScore p (w u) n) =
      saturatedScore p (fun i => expect tasks (fun u => w u i)) n by rw [h]
  simp only [expect,saturatedScore,Finset.mul_sum,Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro u _
  ring

end
end RSE.Predictive
