import RSE.Predictive.FiniteLabelSearch
import Mathlib.Algebra.Order.Floor.Semiring

open scoped BigOperators

namespace RSE.Predictive

open Advanced

variable {d : Nat} {r : Fin d → Nat}

inductive ResourceStage where
  | bank | teacher | resolution | selection | layout | serialization | storage
  | training | evaluation | labels | inference
  deriving DecidableEq, Repr, Fintype

/-- Resource components retain their native units until explicit prices are supplied. -/
structure PipelineCost (Kind : Type*) where
  reusable : ResourceStage → Kind → ℝ
  perUse : ResourceStage → Kind → ℝ
  research : ResourceStage → Kind → ℝ

noncomputable section

def priced [Fintype Kind] (stages : ResourceStage → Kind → ℝ) (prices : Kind → ℝ) : ℝ :=
  ∑ s, ∑ k, prices k * stages s k

def deploymentCost [Fintype Kind] (p : PipelineCost Kind) (prices : Kind → ℝ) (r : Nat) : ℝ :=
  priced p.reusable prices + (r:ℝ)*priced p.perUse prices

def researchCost [Fintype Kind] (p : PipelineCost Kind) (prices : Kind → ℝ) : ℝ :=
  priced p.research prices

def netSaving (upfront perUse : ℝ) (r : Nat) : ℝ := (r:ℝ)*perUse-upfront

theorem net_saving_identity [Fintype Kind] (baseline optimized : PipelineCost Kind)
    (prices : Kind → ℝ) (r : Nat) :
    deploymentCost baseline prices r - deploymentCost optimized prices r =
      netSaving (priced optimized.reusable prices - priced baseline.reusable prices)
        (priced baseline.perUse prices - priced optimized.perUse prices) r := by
  unfold deploymentCost netSaving
  ring

theorem variable_saving_identity [Fintype U] (F : ℝ) (base optimized : U → ℝ) :
    (∑ u, base u) - (F+∑ u, optimized u) = (∑ u, (base u-optimized u))-F := by
  rw [Finset.sum_sub_distrib]
  ring

def weakBreakEven (F S : ℝ) : Nat := max 1 ⌈F/S⌉₊

def strictBreakEven (F S : ℝ) : Nat := max 1 (⌊F/S⌋₊+1)

theorem amortized_weak_break_even {F S : ℝ} (hs : 0 < S) (r : Nat) :
    weakBreakEven F S ≤ r ↔ 1 ≤ r ∧ 0 ≤ netSaving F S r := by
  rw [weakBreakEven,max_le_iff,Nat.ceil_le,div_le_iff₀ hs]
  simp [netSaving,sub_nonneg]

theorem amortized_strict_break_even {F S : ℝ} (hf : 0 ≤ F) (hs : 0 < S) (r : Nat) :
    strictBreakEven F S ≤ r ↔ 1 ≤ r ∧ 0 < netSaving F S r := by
  rw [strictBreakEven,max_le_iff]
  have h := (Nat.floor_lt (n := r) (div_nonneg hf hs.le)).trans (div_lt_iff₀ hs)
  constructor
  · exact fun ⟨h₁,h₂⟩ => ⟨h₁,sub_pos.mpr (h.mp (by omega))⟩
  · exact fun ⟨h₁,h₂⟩ => ⟨h₁,by have := h.mpr (sub_pos.mp h₂); omega⟩

theorem nonpositive_saving_no_break_even {F S : ℝ} (hf : 0 < F) (hs : S ≤ 0) (r : Nat) :
    netSaving F S r < 0 :=
  sub_neg.mpr ((mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg _) hs).trans_lt hf)

theorem zero_upfront_zero_saving (r : Nat) : netSaving 0 0 r = 0 := by simp [netSaving]

theorem pareto_cost_dominance [Fintype Kind] (a b : ResourceStage → Kind → ℝ) (p : Kind → ℝ)
    (hp : ∀ k, 0 ≤ p k) (h : ∀ s k, a s k ≤ b s k) :
    priced a p ≤ priced b p := by
  unfold priced
  exact Finset.sum_le_sum (fun s _ => Finset.sum_le_sum (fun k _ =>
    mul_le_mul_of_nonneg_left (h s k) (hp k)))

theorem strictly_priced_pareto_cost_dominance [Fintype Kind] (a b : ResourceStage → Kind → ℝ)
    (p : Kind → ℝ) (hp : ∀ k, 0 ≤ p k) (h : ∀ s k, a s k ≤ b s k)
    (strict : ∃ s k, 0 < p k ∧ a s k < b s k) : priced a p < priced b p := by
  obtain ⟨s,k,hp',hk⟩ := strict
  unfold priced
  apply Finset.sum_lt_sum
  · intro t _
    exact Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (h t j) (hp j))
  · refine ⟨s,Finset.mem_univ s,?_⟩
    exact Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (h s j) (hp j))
      ⟨k,Finset.mem_univ k,mul_lt_mul_of_pos_left hk hp'⟩

def attainedCost (target accuracy cost : ℝ) : Option ℝ :=
  if target ≤ accuracy then some cost else none

theorem unreached_target_not_comparable_as_attained (target accuracy cost : ℝ)
    (h : accuracy < target) : attainedCost target accuracy cost = none := by
  simp [attainedCost,not_le_of_gt h]

theorem resource_grid_optimum [Fintype Candidate] (cost accuracy : Candidate → ℝ)
    (within : Candidate → Prop) (target : ℝ)
    (h : ∃ x, within x ∧ target ≤ accuracy x) :
    ∃ x, within x ∧ target ≤ accuracy x ∧
      ∀ y, within y → target ≤ accuracy y → cost x ≤ cost y := by
  classical
  let S := {x // within x ∧ target ≤ accuracy x}
  letI : Fintype S := Fintype.ofFinite _
  letI : Nonempty S := let ⟨x,hx⟩ := h; ⟨⟨x,hx⟩⟩
  let x := best (fun x : S => -cost x.val)
  refine ⟨x.val,x.property.1,x.property.2,?_⟩
  intro y hy ha
  exact neg_le_neg_iff.mp (best_ge (fun x : S => -cost x.val) ⟨y,hy,ha⟩)

example : (5:ℝ) < 10 ∧ (10:ℝ) < 5+6 := by norm_num

theorem negative_per_use_no_break_even {F S : ℝ} (hf : 0 ≤ F) (hs : S < 0) (r : Nat)
    (hr : 1 ≤ r) : netSaving F S r < 0 := by
  have h : 0 < (r : ℝ) := by exact_mod_cast hr
  exact sub_neg.mpr ((mul_neg_of_pos_of_neg h hs).trans_le hf)

end

structure AccessPrices where
  observation : ℚ
  label : ℚ

def accessCost (prices : AccessPrices) (point : Nat × Nat) : ℚ :=
  (point.1 : ℚ)*prices.observation + (point.2 : ℚ)*prices.label

def accessGrid (observations labels : Nat) : List (Nat × Nat) :=
  (List.range (observations+1)).flatMap (fun n => (List.range (labels+1)).map (fun k => (n,k)))

@[simp] theorem mem_accessGrid (m l : Nat) (p : Nat × Nat) :
    p ∈ accessGrid m l ↔ p.1 ≤ m ∧ p.2 ≤ l := by
  rcases p with ⟨n,k⟩
  constructor
  · intro h
    obtain ⟨a,ha,hm⟩ := List.mem_flatMap.mp h
    obtain ⟨j,hj,he⟩ := List.mem_map.mp hm
    obtain ⟨hab,hjk⟩ := Prod.mk.inj he
    exact ⟨by simpa only [List.mem_range,Nat.lt_succ_iff,hab] using ha,
      by simpa only [List.mem_range,Nat.lt_succ_iff,hjk] using hj⟩
  · intro h
    exact List.mem_flatMap.mpr ⟨n,List.mem_range.mpr (by omega),
      List.mem_map.mpr ⟨k,List.mem_range.mpr (by omega),rfl⟩⟩

private def minimumAccess (prices : AccessPrices) : List (Nat × Nat) → Option (Nat × Nat)
  | [] => none
  | p::rest => match minimumAccess prices rest with
    | none => some p
    | some q => if accessCost prices p ≤ accessCost prices q then some p else some q

private theorem minimum_access_correct (prices : AccessPrices) (grid : List (Nat × Nat)) :
    match minimumAccess prices grid with
    | none => grid = []
    | some p => p ∈ grid ∧ ∀ q ∈ grid, accessCost prices p ≤ accessCost prices q := by
  induction grid with
  | nil => rfl
  | cons p rest ih =>
    simp only [minimumAccess]
    cases h : minimumAccess prices rest with
    | none =>
      simp only [h] at ih
      subst rest
      simp
    | some q =>
      simp only [h] at ih ⊢
      by_cases hl : accessCost prices p ≤ accessCost prices q
      · rw [if_pos hl]
        exact ⟨by simp,fun x hx => (List.mem_cons.mp hx).elim
          (fun he => he ▸ le_rfl) (fun he => hl.trans (ih.2 x he))⟩
      · rw [if_neg hl]
        refine ⟨List.mem_cons_of_mem _ ih.1,fun x hx => ?_⟩
        rcases List.mem_cons.mp hx with rfl | hx
        · exact le_of_not_ge hl
        · exact ih.2 _ hx

/-- The finite grid uses exact rational Bayes accuracies. Equal costs keep
the earlier point in the grid, ordered by observations and then by labels. -/
def restrictedResourcePlan [Fintype S] (visible : S → Finset (Fin d))
    (c : ℚ) (w : Fin d → ℚ) (prices : AccessPrices) (target : ℚ)
    (maxObservations maxLabels : Nat) : Option (Nat × Nat) :=
  minimumAccess prices ((accessGrid maxObservations maxLabels).filter
    (fun p => decide (target ≤ exactCurveQ visible c w p.1 p.2)))

theorem restricted_resource_optimum [Fintype S] [Nonempty S]
    (expose : S → (i : Fin d) → Finset (ShareIndex (r i))) (c : ℚ)
    (w : Fin d → ℚ) (prices : AccessPrices) (target : ℚ) (maxObs maxLabels : Nat) :
    let feasible (p : Nat × Nat) :=
      p.1 ≤ maxObs ∧ p.2 ≤ maxLabels ∧ (target : ℝ) ≤
        hyperedgeCurve expose (c : ℝ) (fun i => (w i : ℝ)) p.1 p.2
    match restrictedResourcePlan (fullyVisible expose) c w prices target maxObs maxLabels with
    | none => ∀ p, ¬feasible p
    | some p => feasible p ∧ ∀ q, feasible q → accessCost prices p ≤ accessCost prices q := by
  dsimp only
  unfold restrictedResourcePlan
  let grid := (accessGrid maxObs maxLabels).filter
    (fun p => decide (target ≤ exactCurveQ (fullyVisible expose) c w p.1 p.2))
  let feasible (p : Nat × Nat) :=
    p.1 ≤ maxObs ∧ p.2 ≤ maxLabels ∧ (target : ℝ) ≤
      hyperedgeCurve expose (c : ℝ) (fun i => (w i : ℝ)) p.1 p.2
  have hmem (p : Nat × Nat) : p ∈ grid ↔ feasible p := by
    unfold grid feasible
    rw [List.mem_filter,mem_accessGrid,← exact_curve_q_correct expose c w p.1 p.2,Rat.cast_le]
    simp only [decide_eq_true_eq,and_assoc]
  have h := minimum_access_correct prices grid
  cases he : minimumAccess prices grid with
  | none =>
    simp only [he] at h
    change ∀ p, ¬feasible p
    exact fun p hp => by have hm := (hmem p).mpr hp; simp [h] at hm
  | some p =>
    simp only [he] at h
    change feasible p ∧ ∀ q, feasible q → accessCost prices p ≤ accessCost prices q
    exact ⟨(hmem p).mp h.1,fun q hq => h.2 q ((hmem q).mpr hq)⟩

end RSE.Predictive
