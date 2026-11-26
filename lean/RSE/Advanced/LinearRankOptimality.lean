import RSE.Advanced.AdaptiveLinear

open scoped BigOperators
open Module

namespace RSE.Advanced

noncomputable section

variable {F E V O : Type*} [Field F]
variable [AddCommGroup E] [Module F E] [AddCommGroup V] [Module F V]

theorem linear_plan_row_span (H : E →ₗ[F] V)
    (label : O → Module.Dual F E) (p : Plan O k) :
    knownFunctionals (linearPlanMap H label p) =
      knownFunctionals H ⊔ Submodule.span F (Set.range fun i => label (p i)) := by
  rw [Submodule.span_range_eq_iSup]
  unfold linearPlanMap knownFunctionals
  rw [LinearMap.ker_prod, LinearMap.ker_pi, Subspace.dualAnnihilator_inf_eq,
    Subspace.dualAnnihilator_iInf_eq]
  simp only [← LinearMap.range_dualMap_eq_dualAnnihilator_ker,
    LinearMap.range_dualMap_dual_eq_span_singleton]

private theorem finrank_sup_singleton [Module.Finite F E] (R : Submodule F E) (u : E) :
    finrank F (R ⊔ Submodule.span F {u} : Submodule F E) =
      finrank F R + @ite Nat (u ∈ R) (Classical.propDecidable _) 0 1 := by
  classical
  by_cases hu : u ∈ R
  · rw [if_pos hu, add_zero, sup_eq_left.mpr ((Submodule.span_singleton_le_iff_mem u R).mpr hu)]
  · have hzero : u ≠ 0 := fun hz => hu (hz ▸ R.zero_mem)
    have hdis : Disjoint R (Submodule.span F {u}) := by
      rw [disjoint_iff_inf_le]
      rintro x ⟨hx,hs⟩
      obtain ⟨a,rfl⟩ := Submodule.mem_span_singleton.mp hs
      by_cases ha : a = 0
      · simp [ha]
      · exact (hu (by simpa [smul_smul, inv_mul_cancel₀ ha] using R.smul_mem a⁻¹ hx)).elim
    have he := Submodule.finrank_sup_add_finrank_inf_eq R (Submodule.span F {u})
    rw [hdis.eq_bot, finrank_bot, add_zero, finrank_span_singleton hzero] at he
    rwa [if_neg hu]

private def extendedSpan {X : Type*} [AddCommGroup X] [Module F X]
    (R : Submodule F X) (p : Plan X k) :=
  R ⊔ ⨆ i, Submodule.span F {p i}

private theorem extendedSpan_snoc {X : Type*} [AddCommGroup X] [Module F X]
    (R : Submodule F X) (p : Plan X k) (u : X) :
    extendedSpan R (Fin.snoc p u) = extendedSpan R p ⊔ Submodule.span F {u} := by
  have he : (⨆ i, Submodule.span F {Fin.snoc p u i}) =
      (⨆ i, Submodule.span F {p i}) ⊔ Submodule.span F {u} := by
    apply le_antisymm
    · apply iSup_le
      intro i
      induction i using Fin.lastCases with
      | last => simpa only [Fin.snoc_last] using (le_sup_right : _ ≤ _ ⊔ _)
      | cast i =>
        rw [Fin.snoc_castSucc]
        exact (le_iSup (fun i => Submodule.span F {p i}) i).trans le_sup_left
    · apply sup_le
      · refine iSup_le fun i => ?_
        simpa only [Fin.snoc_castSucc] using
          le_iSup (fun i => Submodule.span F {Fin.snoc p u i}) i.castSucc
      · simpa only [Fin.snoc_last] using
          le_iSup (fun i => Submodule.span F {Fin.snoc p u i}) (Fin.last k)
  simp only [extendedSpan, he, sup_assoc]

private theorem linear_rank_budget {X : Type*} [AddCommGroup X] [Module F X] [Module.Finite F X]
    (R : Submodule F X) (k : Nat) :
    (∀ p : Plan X k, finrank F (extendedSpan R p) ≤ min (finrank F X) (finrank F R+k)) ∧
      ∃ p : Plan X k, finrank F (extendedSpan R p) = min (finrank F X) (finrank F R+k) := by
  classical
  induction k with
  | zero =>
    have hr : finrank F R ≤ finrank F X := R.finrank_le
    have he (p : Plan X 0) : extendedSpan R p = R := by
      change R ⊔ (⨆ i : Fin 0, Submodule.span F {p i}) = R
      rw [iSup_of_empty, sup_bot_eq]
    rw [min_eq_right (by simpa using hr)]
    exact ⟨fun p => le_of_eq (congrArg (fun S : Submodule F X => finrank F S) (he p)),
      Fin.elim0, congrArg (fun S : Submodule F X => finrank F S) (he Fin.elim0)⟩
  | succ k ih =>
    obtain ⟨p,hp⟩ := ih.2
    constructor
    · intro s
      have he : Fin.snoc (fun i => s i.castSucc) (s (Fin.last k)) = s := Fin.snoc_init_self s
      apply le_min (extendedSpan R s).finrank_le
      rw [← he, extendedSpan_snoc, finrank_sup_singleton]
      have hu := (ih.1 fun i => s i.castSucc).trans (Nat.min_le_right _ _)
      split_ifs
      · omega
      · omega
    · by_cases hc : finrank F R+k < finrank F X
      · rw [min_eq_right hc.le] at hp
        obtain ⟨u,hu⟩ := (extendedSpan R p).exists_of_finrank_lt (hp ▸ hc)
        refine ⟨Fin.snoc p u, ?_⟩
        rw [extendedSpan_snoc, finrank_sup_singleton, if_neg (by simpa using hu 1 one_ne_zero), hp, min_eq_right (by omega), Nat.add_assoc]
      · refine ⟨Fin.snoc p 0, ?_⟩
        rw [extendedSpan_snoc, finrank_sup_singleton, if_pos (Submodule.zero_mem _),
          add_zero, hp, min_eq_left (by omega), min_eq_left (by omega)]

abbrev NonzeroLinearQuery (F E : Type*) [Field F] [AddCommGroup E] [Module F E] :=
  {l : Module.Dual F E // l ≠ 0}

/-- The accuracy at a known rank for uniformly sampled nonzero functionals. -/
def nonzeroRankValue (q d r : Nat) : ℝ :=
  (1/(q:ℝ)) + (1-1/q) * (((q:ℝ)^r-1)/((q:ℝ)^d-1))

theorem nonzero_rank_value_mono {q d : Nat} (hq : 1 ≤ q) :
    Monotone (nonzeroRankValue q d) := by
  have hqr : (1:ℝ) ≤ q := by exact_mod_cast hq
  have hden : 0 ≤ (q:ℝ)^d-1 := sub_nonneg.mpr (one_le_pow₀ hqr)
  have hc : 0 ≤ 1 - (1:ℝ)/q := sub_nonneg.mpr (div_le_one_of_le₀ hqr (by positivity))
  intro r s hrs
  unfold nonzeroRankValue
  exact add_le_add_left (mul_le_mul_of_nonneg_left
    (div_le_div_of_nonneg_right (sub_le_sub_right (pow_le_pow_right₀ hqr hrs) 1) hden) hc) _

private theorem card_ne_zero (X : Type*) [Zero X] [Fintype X]
    [Fintype {x : X // x ≠ 0}] :
    Fintype.card {x : X // x ≠ 0} = Fintype.card X - 1 := by
  classical
  rw [Fintype.card_subtype,Finset.filter_ne',Finset.card_erase_of_mem (Finset.mem_univ _),
    Finset.card_univ]

private theorem uniform_nonzero_mass [Fintype F] [Fintype (Module.Dual F E)]
    [Fintype (NonzeroLinearQuery F E)] [Nonempty (NonzeroLinearQuery F E)]
    (R : Submodule F (Module.Dual F E)) :
    Information.mass (Information.uniform (NonzeroLinearQuery F E)) (fun l => l.val ∈ R) =
      (((Fintype.card F : ℝ)^finrank F R-1) /
        ((Fintype.card F : ℝ)^finrank F (Module.Dual F E)-1)) := by
  classical
  letI : Fintype R := Fintype.ofFinite _
  letI : Fintype {x : R // x ≠ 0} := Fintype.ofFinite _
  let s := Finset.univ.filter (fun l : NonzeroLinearQuery F E => l.val ∈ R)
  have hc : s.card = Fintype.card {x : R // x ≠ 0} := by
    rw [← Fintype.card_coe]
    exact Fintype.card_congr {
      toFun := fun l => ⟨⟨l.val.val,(Finset.mem_filter.mp l.property).2⟩,
        fun he => l.val.property (congrArg Subtype.val he)⟩
      invFun := fun l => ⟨⟨l.val.val,fun he => l.property (Subtype.ext he)⟩,
        Finset.mem_filter.mpr ⟨Finset.mem_univ _,l.val.property⟩⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }
  rw [Information.uniform_mass, mean_bit_count]
  change (s.card : ℝ) / _ = _
  rw [hc,card_ne_zero R,card_ne_zero (Module.Dual F E),Module.card_eq_pow_finrank (K := F) (V := R),
    Module.card_eq_pow_finrank (K := F) (V := Module.Dual F E)]
  push_cast [Nat.cast_sub (Nat.one_le_pow _ _ Fintype.card_pos)]
  rfl

/-- When every functional is available for supervision, the best adaptive score is
the rank curve at the maximum attainable row rank. -/
theorem uniform_nonzero_query_rank_curve [Fintype E] [Fintype F] [DecidableEq F]
    [Module.Finite F E] [Fintype (Module.Dual F E)] [Fintype (NonzeroLinearQuery F E)]
    [Nonempty (NonzeroLinearQuery F E)] (H : E →ₗ[F] V) (base : E)
    [Fintype (AffineWorld H base)] (k : Nat) :
    let d := finrank F E
    let r := finrank F (LinearMap.range H)
    let law := Information.uniform (NonzeroLinearQuery F E)
    let score := adaptiveScore (linearOracle H base id)
      (linearReward H base Subtype.val law) k
    let value := nonzeroRankValue (Fintype.card F) d (min d (r+k))
    (∀ policy, score policy ≤ value) ∧ ∃ policy, score policy = value := by
  classical
  dsimp only
  let R := knownFunctionals H
  let Q := NonzeroLinearQuery F E
  let law := Information.uniform Q
  let values := linearPlanValue H id (fun l : Q => l.val) law (k := k)
  have he (p : Plan (Module.Dual F E) k) : values p =
      nonzeroRankValue (Fintype.card F) (finrank F E) (finrank F (extendedSpan R p)) := by
    simp only [values, law, Q, linearPlanValue, knownChanceValue, uniform_nonzero_mass,
      Subspace.dual_finrank_eq, linear_plan_row_span, Submodule.span_range_eq_iSup, id_eq,
      extendedSpan, R, nonzeroRankValue]
  obtain ⟨upper,⟨p,hp⟩⟩ := linear_rank_budget R k
  have hr : finrank F R = finrank F (LinearMap.range H) := by
    change finrank F (knownFunctionals H) = _
    rw [known_functionals_row_span,LinearMap.finrank_range_dualMap_eq_finrank_range]
  rw [hr,Subspace.dual_finrank_eq] at upper hp
  have hm := nonzero_rank_value_mono (d := finrank F E) (Fintype.card_pos (α := F))
  have hv : values (best values) =
      nonzeroRankValue (Fintype.card F) (finrank F E)
        (min (finrank F E) (finrank F (LinearMap.range H)+k)) :=
    by
      apply le_antisymm
      · rw [he]
        exact hm (upper _)
      · calc
          _ = values p := by rw [he, hp]
          _ ≤ values (best values) := best_ge values p
  rw [← hv]
  exact adaptive_linear_oracle_optimal H base id Subtype.val law k

/-- The least attainable rank reaching the target, with the witness bounding the
search by the ambient dimension. -/
def targetRank (q d : Nat) (a : ℝ) (h : ∃ r, r ≤ d ∧ a ≤ nonzeroRankValue q d r) : Nat := by
  classical
  exact Nat.find h

theorem rank_target_label_complexity {q d r k : Nat} {a : ℝ} (hq : 1 ≤ q)
    (h : ∃ s, s ≤ d ∧ a ≤ nonzeroRankValue q d s) :
    a ≤ nonzeroRankValue q d (min d (r+k)) ↔ targetRank q d a h - r ≤ k := by
  classical
  have hs : targetRank q d a h ≤ d ∧ a ≤ nonzeroRankValue q d (targetRank q d a h) :=
    Nat.find_spec h
  constructor
  · intro ha
    have hl : targetRank q d a h ≤ min d (r+k) := Nat.find_min' h ⟨Nat.min_le_left _ _,ha⟩
    omega
  · intro hk
    exact hs.2.trans (nonzero_rank_value_mono hq (by omega))

theorem rank_target_exists {q d : Nat} {a : ℝ} (hq : 1 < q) (hd : 0 < d) (ha : a ≤ 1) :
    ∃ r, r ≤ d ∧ a ≤ nonzeroRankValue q d r := by
  have hqr : (1:ℝ) < q := by exact_mod_cast hq
  have hn := (sub_pos.mpr (one_lt_pow₀ hqr hd.ne')).ne'
  exact ⟨d, le_rfl, ha.trans_eq (by simp [nonzeroRankValue, div_self hn])⟩

theorem rank_target_adaptive_label_complexity [Fintype E] [Fintype F] [DecidableEq F]
    [Module.Finite F E] [Fintype (Module.Dual F E)] [Fintype (NonzeroLinearQuery F E)]
    [Nonempty (NonzeroLinearQuery F E)] (H : E →ₗ[F] V) (base : E)
    [Fintype (AffineWorld H base)] (k : Nat) (a : ℝ)
    (h : ∃ s, s ≤ finrank F E ∧ a ≤ nonzeroRankValue (Fintype.card F) (finrank F E) s) :
    let law := Information.uniform (NonzeroLinearQuery F E)
    (∃ policy, a ≤ adaptiveScore (linearOracle H base id)
      (linearReward H base Subtype.val law) k policy) ↔
      targetRank (Fintype.card F) (finrank F E) a h - finrank F (LinearMap.range H) ≤ k := by
  dsimp only
  rw [← rank_target_label_complexity (Fintype.card_pos (α := F)) h]
  obtain ⟨upper,p,hp⟩ := uniform_nonzero_query_rank_curve H base k
  exact ⟨fun ⟨s,hs⟩ => hs.trans (upper s),fun ha => ⟨p,ha.trans_eq hp.symm⟩⟩

/-- At a common supervision budget, pretraining variability averages the
accuracy at the reached rank for each transcript. -/
def expectedLinearRankCurve [Fintype F] [Fintype T] (prior : Law T)
    (H : T → E →ₗ[F] V) (k : Nat) : ℝ :=
  expect prior (fun t => nonzeroRankValue (Fintype.card F) (finrank F E)
    (min (finrank F E) (finrank F (LinearMap.range (H t)) + k)))

theorem expected_linear_rank_curve_mono [Fintype F] [Fintype T] (prior : Law T)
    (H : T → E →ₗ[F] V) : Monotone (expectedLinearRankCurve prior H) := by
  intro k j h
  apply expect_mono
  intro t
  apply nonzero_rank_value_mono (Fintype.card_pos (α := F))
  exact min_le_min_left _ (Nat.add_le_add_left h _)

/-- A single global budget succeeds exactly at the threshold of the expected
accuracy curve, with a policy that may use the pretraining transcript. -/
theorem expected_rank_label_complexity [Fintype E] [Fintype F] [DecidableEq F]
    [Module.Finite F E] [Fintype (Module.Dual F E)] [Fintype (NonzeroLinearQuery F E)]
    [Nonempty (NonzeroLinearQuery F E)] [Fintype T] (prior : Law T)
    (H : T → E →ₗ[F] V) (base : T → E)
    (worlds : ∀ t, Fintype (AffineWorld (H t) (base t))) (a : ℝ) (k : Nat) :
    let law := Information.uniform (NonzeroLinearQuery F E)
    let score (t : T) (p : AdaptiveReadout (Module.Dual F E) F (NonzeroLinearQuery F E → F)) : ℝ :=
      letI := worlds t
      adaptiveScore (linearOracle (H t) (base t) id)
        (linearReward (H t) (base t) Subtype.val law) k p
    reaches (labelComplexity (expectedLinearRankCurve prior H) a) k ↔
      ∃ policy : T → AdaptiveReadout (Module.Dual F E) F (NonzeroLinearQuery F E → F),
        a ≤ expect prior (fun t => score t (policy t)) := by
  classical
  dsimp only
  rw [label_complexity_threshold_iff _ (expected_linear_rank_curve_mono prior H)]
  have h (t : T) :=
    letI := worlds t
    uniform_nonzero_query_rank_curve (H t) (base t) k
  have h' (t : T) := (h t).2
  choose policy hp using h'
  constructor
  · intro ha
    refine ⟨policy, ha.trans_eq ?_⟩
    unfold expectedLinearRankCurve
    exact congrArg (expect prior) (funext fun t => (hp t).symm)
  · rintro ⟨p,hp'⟩
    exact hp'.trans (expect_mono prior (fun t => (h t).1 (p t)))

end
end RSE.Advanced
