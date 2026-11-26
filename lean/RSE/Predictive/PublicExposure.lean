import RSE.Predictive.PredictiveTransfer

open scoped BigOperators

namespace RSE.Predictive

open Advanced Latent

variable {d n : Nat} {r : Fin d → Nat} {A S : Type*}

noncomputable section

def publicAccuracy [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype S]
    (draws : Law (Fin n → S)) (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (w : Fin d → ℝ) (k : Nat) (policy : (Fin n → S) → ShareValues n r A → Policy d A) : ℝ :=
  expect draws (fun s => accuracyGivenExposure (fun j => expose (s j)) w k (policy s))

def publicCurve [Fintype S] (draws : Law (Fin n → S))
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (c : ℝ)
    (w : Fin d → ℝ) (k : Nat) : ℝ :=
  expect draws (fun s => weightedOpt c w (recovered (fullyVisible expose) s) k)

/-- The draw sequence is public and is sampled independently of the secrets
and fresh masks. Its distribution may put unequal weights on different sequences. -/
theorem public_exposure_adaptive_topk_optimal [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype S]
    (draws : Law (Fin n → S)) (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (fallback : Fin d) (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : Nat) :
    (∀ policy : (Fin n → S) → ShareValues n r A → Policy d A,
      publicAccuracy draws expose w k policy ≤ publicCurve draws expose (chance A) w k) ∧
    ∃ policy : (Fin n → S) → ShareValues n r A → Policy d A,
      publicAccuracy draws expose w k policy = publicCurve draws expose (chance A) w k := by
  constructor
  · intro policy
    apply expect_mono
    intro s
    rw [accuracy_given_exposure_conditioning,recovered_eq_hyperedge expose s]
    let v := weightedOpt (chance A) w (recovered (fullyVisible expose) s) k
    calc
      _ ≤ mean (Library d A) (fun _ => mean (ShareMasks n r A) (fun _ => v)) :=
        mean_mono fun _ => mean_mono fun _ => weighted_upper _ _ _ hw ht _ _
      _ = _ := by simp only [mean_const,v]
  · have h (s : Fin n → S) (t : ShareValues n r A) :=
      weighted_attained fallback (recovered (fullyVisible expose) s)
        (recoverShares (fun j => expose (s j)) t) w hw ht k
    choose policy hp using h
    refine ⟨policy,?_⟩
    unfold publicAccuracy publicCurve
    simp only [accuracy_given_exposure_conditioning,recovered_eq_hyperedge,hp,mean_const]

def iidExposure [Fintype S] (draw : Law S) : (n : Nat) → Law (Fin n → S)
  | 0 => point Fin.elim0
  | n+1 => bind draw fun x => bind (iidExposure draw n) fun xs => point (Fin.cons x xs)

def publicHit [Fintype S] (draw : Law S) (visible : S → Finset (Fin d)) (i : Fin d) : ℝ :=
  expect draw (fun s => bit (i ∈ visible s))

private theorem expect_mul_const [Fintype S] (law : Law S) (f : S → ℝ) (c : ℝ) :
    expect law (fun s => f s * c) = expect law f * c := by
  simp only [expect,mul_assoc,Finset.sum_mul]

/-- This includes simultaneous misses of any fixed set of mechanisms. -/
theorem iid_public_unseen_subset [Fintype S] (law : Law S) (visible : S → Finset (Fin d))
    (T : Finset (Fin d)) (n : Nat) :
    expect (iidExposure law n) (fun s => bit (Disjoint T (recovered visible s))) =
      (expect law (fun s => bit (Disjoint T (visible s))))^n := by
  induction n with
  | zero =>
    have he : recovered visible (Fin.elim0 : Fin 0 → S) = ∅ := by
      ext i
      simp [mem_recovered]
    simp [iidExposure,he,bit]
  | succ n ih =>
    simp only [iidExposure,expect_bind,expect_point,recovered_cons,Finset.disjoint_union_right]
    have he (x : S) :
        expect (iidExposure law n) (fun xs =>
          bit (Disjoint T (visible x) ∧ Disjoint T (recovered visible xs))) =
          bit (Disjoint T (visible x)) *
            (expect law (fun s => bit (Disjoint T (visible s))))^n := by
      by_cases hx : Disjoint T (visible x)
      · simpa [hx,bit] using ih
      · simp [hx,bit,expect_const]
    simp_rw [he]
    rw [expect_mul_const,pow_succ']

private theorem public_hit_complement [Fintype S] (p : Law S)
    (vis : S → Finset (Fin d)) (i : Fin d) :
    expect p (fun s => bit (Disjoint {i} (vis s))) = 1 - publicHit p vis i := by
  have he (s : S) : bit (Disjoint {i} (vis s)) + bit (i ∈ vis s) = 1 := by
    by_cases hs : i ∈ vis s <;> simp [hs,Finset.disjoint_singleton_left,bit]
  have h := congrArg (expect p) (funext he)
  rw [expect_add,expect_const] at h
  exact eq_sub_of_add_eq h

theorem iid_public_one_hit [Fintype S] (law : Law S) (visible : S → Finset (Fin d))
    (i : Fin d) (n : Nat) :
    publicHit (iidExposure law n) (recovered visible) i =
      1 - (1 - publicHit law visible i)^n := by
  have h := iid_public_unseen_subset law visible {i} n
  rw [public_hit_complement (iidExposure law n) (recovered visible) i,
    public_hit_complement law visible i] at h
  linarith

/-- The exact saturated zero-label law holds for any finite IID public law. -/
theorem iid_public_zero_label_layout_law [Fintype S] (law : Law S)
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (c : ℝ)
    (w : Fin d → ℝ) (ht : ∑ i, w i = 1) (n : Nat) :
    publicCurve (iidExposure law n) expose c w 0 =
      layoutAccuracy c w (publicHit law (fullyVisible expose)) n := by
  let vis := fullyVisible expose
  let draws := iidExposure law n
  have he (s : Fin n → S) : coveredWeight w (recovered vis s) =
      ∑ i, w i * bit (i ∈ recovered vis s) := by
    classical
    unfold coveredWeight
    have hf : Finset.univ.filter (fun i => i ∈ recovered vis s) = recovered vis s := by
      ext i
      simp
    rw [← hf, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro i _
    by_cases hi : i ∈ recovered vis s <;> simp [hi,bit]
  have hmean : expect draws (fun s => coveredWeight w (recovered vis s)) =
      ∑ i, w i * publicHit draws (recovered vis) i := by
    simp_rw [he]
    simp only [publicHit,expect,Finset.mul_sum]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro s _
    ring
  change expect draws (fun s => weightedOpt c w (recovered vis s) 0) = _
  simp only [weightedOpt,topK_zero,add_zero]
  rw [expect_add,expect_const]
  simp_rw [mul_comm (1-c) (coveredWeight w _)]
  rw [expect_mul_const,hmean]
  change c + (∑ i, w i * publicHit (iidExposure law n) (recovered vis) i) * (1-c) = _
  simp_rw [iid_public_one_hit]
  rw [layout_accuracy_eq_saturated _ _ _ ht]
  unfold saturatedScore
  ring

theorem iid_public_predictive_order_sign_exact [Fintype S] (first second : Law S)
    (exposeFirst exposeSecond : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (c : ℝ) (hc : c < 1) (w : Fin d → ℝ) (ht : ∑ i, w i = 1) (n : Nat) :
    let a₁ := publicCurve (iidExposure first n) exposeFirst c w 0
    let a₂ := publicCurve (iidExposure second n) exposeSecond c w 0
    let φ₁ := saturatedScore (publicHit first (fullyVisible exposeFirst)) w n
    let φ₂ := saturatedScore (publicHit second (fullyVisible exposeSecond)) w n
    a₁ - a₂ = (1-c) * (φ₁ - φ₂) ∧ (a₂ < a₁ ↔ φ₂ < φ₁) ∧ (a₁ = a₂ ↔ φ₁ = φ₂) := by
  dsimp only
  rw [iid_public_zero_label_layout_law first _ _ _ ht,
    iid_public_zero_label_layout_law second _ _ _ ht]
  exact predictive_order_sign_exact c hc _ _ w ht n

end
end RSE.Predictive
