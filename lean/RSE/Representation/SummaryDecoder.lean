import RSE.Representation.MaskedPredictiveBridge
import RSE.Representation.PrimitiveComposition

open scoped BigOperators
namespace RSE.Representation
open Advanced Latent Predictive
noncomputable section
attribute [local instance] Classical.propDecidable

variable {A : Type*} [AddCommGroup A] [Fintype A] [DecidableEq A]
variable {d n : ℕ} {r : Fin d → ℕ}

theorem uniform_oneHot_distance (a : A) :
    sqError (code (none : Option A)) (code (some a)) = 1 - chance A := by
  have hc : (Fintype.card A : ℝ) * (chance A)^2 = chance A := by
    have h : (Fintype.card A : ℝ) ≠ 0 := (card_pos_real A).ne'
    unfold chance
    field_simp
    ring
  have row (b : A) : (chance A - oneHot a b)^2 =
      (chance A)^2 + if a = b then 1 - 2 * chance A else 0 := by
    by_cases h : a = b
    · simp [oneHot, h]
      ring
    · simp [oneHot, h]
  unfold sqError
  simp only [code_none, code_some, row, Finset.sum_add_distrib]
  simp [hc]
  ring

theorem posterior_codebook_separated (a b : Option A)
    (hne : a ≠ b) : 1 - chance A ≤ sqError (code a) (code b) := by
  cases a with
  | none =>
    cases b with
    | none => exact (hne rfl).elim
    | some y => exact (uniform_oneHot_distance y).ge
  | some x =>
    cases b with
    | none =>
      have he : sqError (code (some x)) (code (none : Option A)) =
          sqError (code (none : Option A)) (code (some x)) := by
        unfold sqError
        exact Finset.sum_congr rfl fun _ _ => by ring
      rw [he, uniform_oneHot_distance]
    | some y =>
      have hxy : x ≠ y := fun h => hne (congrArg some h)
      have he := two_coordinate_bound (oneHot y) (oneHot x) x y hxy
      simp [oneHot,hxy,hxy.symm] at he
      rw [code_some,code_some]
      have hc : 0 ≤ chance A := by unfold chance; positivity
      linarith

/-- Each coordinate is decoded to the closest of the uniform code and the atoms. -/
def decodeMasked (f : Fin d → A → ℝ) (i : Fin d) : Option A := nearest code (f i)

def known (s : Fin d → Option A) : Finset (Fin d) := Finset.univ.filter (fun i => (s i).isSome)

def summaryBase (s : Fin d → Option A) : Library d A := fun i => (s i).getD 0

def topkSummaryPolicy (fallback : Fin d) (w : Fin d → ℝ) (k : ℕ)
    (s : Fin d → Option A) : Policy d A :=
  queryPlan fallback (known s) (summaryBase s) (topSet w (known s) k).val.toList

omit [Fintype A] [DecidableEq A] in
theorem known_summary (E : ShareExposure n d r) (t : ShareValues n r A) :
    known (summary E t) = shareRecovered E := by
  ext i
  simp only [known,Finset.mem_filter,Finset.mem_univ,true_and]
  by_cases h : i ∈ shareRecovered E <;>
    simp only [summary, h, if_true, if_false, Option.isSome_some, Option.isSome_none,
      Bool.false_eq_true]

omit [Fintype A] [DecidableEq A] in
theorem summaryBase_summary (E : ShareExposure n d r) (t : ShareValues n r A) :
    summaryBase (summary E t) = recoverShares E t := by
  funext i
  by_cases h : i ∈ shareRecovered E
  · simp only [summaryBase, summary, h, if_true, Option.getD_some]
  · simp only [summaryBase, summary, h, if_false, Option.getD_none, recoverShares, ↓reduceDIte]

theorem true_summary_policy_attains {S : Type*} [Fintype S]
    (draws : Law (Fin n → S)) (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (fallback : Fin d) (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : ℕ) :
    publicAccuracy draws expose w k
      (fun s (t : ShareValues n r A) => topkSummaryPolicy fallback w k (summary (fun j => expose (s j)) t)) =
      publicCurve draws expose (chance A) w k := by
  unfold publicAccuracy publicCurve
  apply congrArg (expect draws)
  funext s
  rw [accuracy_given_exposure_conditioning]
  let E := fun j => expose (s j)
  have h (t : ShareValues n r A) :
      weightedAccuracy (shareRecovered E) (recoverShares E t) w
        (topkSummaryPolicy fallback w k (summary E t)) k =
        weightedOpt (chance A) w (recovered (fullyVisible expose) s) k := by
    unfold topkSummaryPolicy
    rw [known_summary,summaryBase_summary,
      weighted_queryPlan_attains fallback _ _ w hw ht k]
    rw [recovered_eq_hyperedge expose s]
  dsimp only [E] at h
  simp only [h]
  rw [mean_const,mean_const]

def policyScore (w : Fin d → ℝ) (k : ℕ) (θ : Library d A) (p : Policy d A) : ℝ :=
  ∑ i, w i * bit (θ i = p.predict (run p.ask θ k) i)

omit [AddCommGroup A] [Fintype A] in
theorem policyScore_bounds (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1)
    (k : ℕ) (θ : Library d A) (p : Policy d A) :
    0 ≤ policyScore w k θ p ∧ policyScore w k θ p ≤ 1 := by
  unfold policyScore
  refine ⟨Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (bit_nonneg _)), ?_⟩
  rw [← ht]
  exact Finset.sum_le_sum fun i _ => by
    simpa only [mul_one] using mul_le_mul_of_nonneg_left (bit_le_one _) (hw i)

theorem masked_policy_score_eq {S : Type*} [Fintype S]
    (draws : Law (Fin n → S)) (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (w : Fin d → ℝ) (k : ℕ) (p : (Fin n → S) → ShareValues n r A → Policy d A) :
    maskedExpect draws (fun s j => expose (s j)) (fun θ t => policyScore w k θ (p t.1 t.2)) =
      publicAccuracy draws expose w k p := by
  rw [masked_expect_eq]
  rfl

private theorem coordinate_error_union {Ω I B : Type*} [Fintype Ω] [Fintype I]
    (law : Law Ω) (actual target : Ω → I → B) :
    expect law (fun u => @bit (actual u ≠ target u)
      (@instDecidableNot _ (Classical.propDecidable _))) ≤
      ∑ i, expect law (fun u => bit (actual u i ≠ target u i)) := by
  rw [← expect_sum]
  apply expect_mono
  intro u
  by_cases h : actual u = target u
  · have hb : @bit (actual u ≠ target u) (@instDecidableNot _ (Classical.propDecidable _)) = 0 := if_neg (fun hn => hn h)
    rw [hb]
    exact Finset.sum_nonneg fun i _ => bit_nonneg _
  · have witness : ∃ i, actual u i ≠ target u i :=
      Classical.byContradiction fun hn => h (funext fun i =>
        Classical.byContradiction fun hi => hn ⟨i,hi⟩)
    obtain ⟨i,hi⟩ := witness
    have hl : @bit (actual u ≠ target u) (@instDecidableNot _ (Classical.propDecidable _)) = 1 := if_pos h
    have hr : bit (actual u i ≠ target u i) = 1 := if_pos hi
    rw [hl, ← hr]
    exact Finset.single_le_sum (fun j _ => bit_nonneg (actual u j ≠ target u j)) (Finset.mem_univ i)

/-- Unweighted squared errors control the probability of a wrong full summary. -/
theorem masked_summary_decode_error_bound {P : Type*} [Fintype P]
    (draws : Law P) (E : P → ShareExposure n d r)
    (hq : 1 < Fintype.card A) (f : MaskedObs P n r A → Fin d → A → ℝ) :
    expect (hyperedgeJoint draws E) (fun u => @bit
      (decodeMasked (f u.2) ≠ summary (E u.2.1) u.2.2)
      (@instDecidableNot _ (Classical.propDecidable _))) ≤ min 1
      (4 * (∑ i, maskedExpect draws E (fun _ t =>
        sqError (f t i) (code (summary (E t.1) t.2 i)))) / (1-chance A)) := by
  let J := hyperedgeJoint (A := A) draws E
  let truth (u : Library d A × MaskedObs P n r A) := summary (E u.2.1) u.2.2
  let decoded (u : Library d A × MaskedObs P n r A) := decodeMasked (f u.2)
  change expect J (fun u => @bit (decoded u ≠ truth u)
    (@instDecidableNot _ (Classical.propDecidable _))) ≤ _
  apply le_min
  · refine (expect_mono J ?_).trans_eq (expect_const J 1)
    intro u
    unfold bit
    split <;> norm_num
  · have hd : 0 < 1 - chance A := by
      apply sub_pos.mpr
      unfold chance
      apply (div_lt_one (card_pos_real A)).mpr
      exact_mod_cast hq
    refine (coordinate_error_union J decoded truth).trans ?_
    have hi (i : Fin d) :
        expect J (fun u => @bit (decoded u i ≠ truth u i)
            (@instDecidableNot _ (Classical.propDecidable _))) ≤
          4 * maskedExpect draws E (fun _ t => sqError (f t i) (code (summary (E t.1) t.2 i))) /
            (1-chance A) := by
      exact nearest_code_decoder_error_bound J code (fun u => f u.2 i) (fun u => truth u i)
        _ hd posterior_codebook_separated
    calc
      _ ≤ ∑ i, 4 * maskedExpect draws E
        (fun _ t => sqError (f t i) (code (summary (E t.1) t.2 i))) /
          (1-chance A) := Finset.sum_le_sum fun i _ => hi i
      _ = _ := by simp only [div_eq_mul_inv,Finset.mul_sum,Finset.sum_mul]

theorem masked_decoded_topk_transfer_bound {S : Type*} [Fintype S]
    (draws : Law (Fin n → S)) (expose : S → (i : Fin d) → Finset (ShareIndex (r i)))
    (fallback : Fin d) (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : ℕ)
    (hq : 1 < Fintype.card A) (f : MaskedObs (Fin n → S) n r A → Fin d → A → ℝ) :
    let E := fun s j => expose (s j)
    let B := fun i => maskedExpect draws E
      (fun _ t => sqError (f t i) (code (summary (E t.1) t.2 i)))
    let p := fun s t => topkSummaryPolicy fallback w k (decodeMasked (f (s,t)))
    0 ≤ publicCurve draws expose (chance A) w k - publicAccuracy draws expose w k p ∧
    publicCurve draws expose (chance A) w k - publicAccuracy draws expose w k p ≤
      min 1 (4 * (∑ i, B i) / (1-chance A)) := by
  dsimp only
  refine ⟨sub_nonneg.mpr ((public_exposure_adaptive_topk_optimal draws expose fallback w hw ht k).1 _), ?_⟩
  let E : (Fin n → S) → ShareExposure n d r := fun s j => expose (s j)
  let J := hyperedgeJoint (A := A) draws E
  let truth (u : Library d A × MaskedObs (Fin n → S) n r A) := summary (E u.2.1) u.2.2
  let decoded (u : Library d A × MaskedObs (Fin n → S) n r A) := decodeMasked (f u.2)
  have h := simulate_summary_with_decoder J truth decoded (topkSummaryPolicy fallback w k)
    (fun u => policyScore w k u.1) (fun u => policyScore_bounds w hw ht k u.1)
  change maskedExpect draws E (fun θ t => policyScore w k θ
      (topkSummaryPolicy fallback w k (summary (E t.1) t.2))) -
    maskedExpect draws E (fun θ t => policyScore w k θ
      (topkSummaryPolicy fallback w k (decodeMasked (f t)))) ≤ _ at h
  have hs := masked_policy_score_eq draws expose w k (fun s (t : ShareValues n r A) =>
    topkSummaryPolicy fallback w k (summary (E s) t))
  have hp := masked_policy_score_eq draws expose w k (fun s t =>
    topkSummaryPolicy fallback w k (decodeMasked (f (s,t))))
  dsimp only [E] at h hs hp
  rw [hs,hp,true_summary_policy_attains draws expose fallback w hw ht] at h
  exact h.trans (masked_summary_decode_error_bound draws E hq f)

theorem unweighted_error_le_of_weight_floor {d : ℕ} (w error : Fin d → ℝ) (m : ℝ)
    (positive : 0 < m) (lower : ∀ i, m ≤ w i) (nonneg : ∀ i, 0 ≤ error i) :
    (∑ i, error i) ≤ (∑ i, w i * error i) / m := by
  apply (le_div_iff₀ positive).mpr
  rw [mul_comm, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (lower i) (nonneg i)

theorem uniform_weight_error_identity {d : ℕ} (hd : 0 < d) (error : Fin d → ℝ) :
    (d : ℝ) * (∑ i, (1 / (d : ℝ)) * error i) = ∑ i, error i := by
  have h : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by
    rw [← mul_assoc, mul_one_div_cancel h, one_mul]

theorem weightedOpt_saturated {d : ℕ} (c : ℝ) (w : Fin d → ℝ)
    (hw : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (S : Finset (Fin d)) (k : ℕ)
    (hk : d ≤ k) : weightedOpt c w S k = 1 := by
  have hc : (Sᶜ : Finset (Fin d)).card ≤ k := (Finset.card_le_univ _).trans (by simpa using hk)
  have hd : Disjoint S Sᶜ := Finset.disjoint_left.mpr (by intro i hi hs; simp [hi] at hs)
  have hlo : coveredWeight w Sᶜ ≤ topKWeight w S k :=
    best_ge (fun t : choices S k => coveredWeight w t.val) ⟨Sᶜ,hd,hc⟩
  have hsum := coveredWeight_complement w ht S
  have hhi : coveredWeight w S + topKWeight w S k ≤ 1 := by
    have h := coveredWeight_mono w hw (Finset.subset_univ (S ∪ (topSet w S k).val))
    change coveredWeight _ _ ≤ ∑ i, w i at h
    rw [ht, coveredWeight, Finset.sum_union (topSet w S k).property.1] at h
    exact h
  have he : coveredWeight w S + topKWeight w S k = 1 := le_antisymm hhi (by linarith)
  rw [weightedOpt,he,mul_one]
  ring

end
end RSE.Representation
