import RSE.Representation.RepresentationSpec
import Mathlib.Data.Real.Sqrt

open scoped BigOperators
namespace RSE.Representation
open Advanced
noncomputable section
attribute [local instance] Classical.propDecidable

variable {Y C : Type*} [Fintype Y] [Fintype C]

def sqError (a b : Y → ℝ) : ℝ := ∑ y, (a y - b y)^2

def oneHot (y : Y) : Y → ℝ := fun z => if y = z then 1 else 0

def brier (law : Law C) (target : C → Law Y) (f : C → Y → ℝ) : ℝ :=
  expect law (fun c => expect (target c) (fun y => sqError (f c) (oneHot y)))

def brierFloor (law : Law C) (target : C → Law Y) : ℝ :=
  expect law (fun c => 1 - ∑ y, ((target c).weight y)^2)

def posteriorError (law : Law C) (target : C → Law Y) (f : C → Y → ℝ) : ℝ :=
  expect law (fun c => sqError (f c) (target c).weight)

theorem sqError_nonneg (a b : Y → ℝ) : 0 ≤ sqError a b :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- The unnormalized multiclass Brier loss is in [0,2] on the probability simplex. -/
theorem brier_oneHot_le_two (f : Y → ℝ) (y : Y)
    (nonneg : ∀ a, 0 ≤ f a) (total : ∑ a, f a = 1) :
    sqError f (oneHot y) ≤ 2 := by
  classical
  have unit (a : Y) : f a ≤ 1 := by
    rw [← total]
    exact Finset.single_le_sum (fun b _ => nonneg b) (Finset.mem_univ a)
  have row (a : Y) : (f a - oneHot y a)^2 = f a^2 + if y = a then 1 - 2*f a else 0 := by
    by_cases h : y = a <;> simp [oneHot,h]
    ring
  have squares : ∑ a, f a^2 ≤ 1 := by
    calc
      _ ≤ ∑ a, f a := Finset.sum_le_sum fun a _ => by nlinarith [mul_nonneg (nonneg a) (sub_nonneg.mpr (unit a))]
      _ = 1 := total
  simp [sqError, row, Finset.sum_add_distrib, eq_comm]
  linarith [nonneg y]

theorem expect_nonneg (p : Law C) (f : C → ℝ) (h : ∀ c, 0 ≤ f c) : 0 ≤ expect p f :=
  Finset.sum_nonneg fun x _ => mul_nonneg (p.nonnegative x) (h x)

theorem brier_row (p : Law Y) (f : Y → ℝ) :
    expect p (fun y => sqError f (oneHot y)) =
      1 - (∑ y, p.weight y ^ 2) + sqError f p.weight := by
  classical
  have he (y : Y) (z : Y) : (f z - oneHot y z)^2 =
      f z^2 + (if y = z then 1 - 2*f z else 0) := by
    by_cases h : y = z <;> simp [oneHot,h]
    ring
  simp only [sqError, he, expect_sum, expect_add, expect_const]
  have h₁ (z : Y) :
      expect p (fun y => if y = z then 1 - 2*f z else 0) = p.weight z * (1-2*f z) := by
    simp [expect, mul_ite]
  simp only [h₁]
  have hd (z : Y) : f z^2 + p.weight z * (1 - 2 * f z) =
      (f z - p.weight z)^2 - p.weight z^2 + p.weight z := by ring
  simp_rw [hd, Finset.sum_add_distrib, Finset.sum_sub_distrib, p.total]
  ring

theorem brier_excess_risk_identity (law : Law C) (target : C → Law Y) (f : C → Y → ℝ) :
    brier law target f = brierFloor law target + posteriorError law target f := by
  simp only [brier, brier_row, expect_add, brierFloor, posteriorError]

theorem brier_conditional_mean_optimal (law : Law C) (target : C → Law Y) (f : C → Y → ℝ) :
    brier law target (fun c => (target c).weight) = brierFloor law target ∧
      brierFloor law target ≤ brier law target f := by
  constructor
  · simp [brier_excess_risk_identity, posteriorError, sqError, expect_const]
  · rw [brier_excess_risk_identity]
    exact le_add_of_nonneg_right (expect_nonneg _ _ fun _ => sqError_nonneg _ _)

variable [Nonempty Y]

/-- Coarsening a transcript through a world-independent channel increases
the Bayes Brier floor by exactly the squared conditional-mean loss. -/
theorem brier_representation_loss_identity {Z : Type*} [Fintype Z]
    (J : Law (Y × C)) (E : C → Law Z) :
    let Jz := representationMarginal (represent J E)
    brierFloor (rightMarginal Jz) (posterior Jz) -
      brierFloor (rightMarginal J) (posterior J) =
      expect (rightMarginal J) (fun c => expect (E c) (fun z =>
        sqError (posterior Jz z).weight (posterior J c).weight)) := by
  let Jz := representationMarginal (represent J E)
  let f (z : Z) := (posterior Jz z).weight
  change brierFloor (rightMarginal Jz) (posterior Jz) - _ = _
  rw [← (brier_conditional_mean_optimal (rightMarginal Jz) (posterior Jz) f).1]
  have hz : brier (rightMarginal Jz) (posterior Jz) f =
      expect Jz (fun yz => sqError (f yz.2) (oneHot yz.1)) := by
    conv_rhs => rw [← jointOf_posterior Jz]
    rw [expect_jointOf]
    rfl
  rw [hz]
  have hj : expect Jz (fun yz => sqError (f yz.2) (oneHot yz.1)) =
      expect J (fun yc => expect (E yc.2) (fun z => sqError (f z) (oneHot yc.1))) := by
    simp [Jz, representationMarginal, represent, Function.comp_def]
  rw [hj]
  conv_lhs => lhs; rw [← jointOf_posterior J]
  simp only [expect_jointOf]
  have commute (c : C) :
      expect (posterior J c) (fun y => expect (E c) (fun z => sqError (f z) (oneHot y))) =
        expect (E c) (fun z => expect (posterior J c) (fun y => sqError (f z) (oneHot y))) :=
    expect_comm _ _ _
  simp only [commute, brier_row, expect_add, expect_const, brierFloor, add_sub_cancel_left, f, Jz]

def argmax (f : Y → ℝ) : Y := best f

omit [Nonempty Y] in
theorem two_coordinate_bound (p f : Y → ℝ) (a b : Y) (hne : a ≠ b) :
    (p a-f a)^2 + (f b-p b)^2 ≤ sqError f p := by
  have ha : (p a-f a)^2 = (f a-p a)^2 := by ring
  rw [ha]
  calc
    _ = ∑ y ∈ ({a,b} : Finset Y), (f y-p y)^2 := by
      rw [Finset.sum_insert (by simpa using hne), Finset.sum_singleton]
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => sq_nonneg _)

theorem argmax_pointwise_squared (p f : Y → ℝ) :
    (p (argmax p) - p (argmax f))^2 ≤ 2 * sqError f p := by
  let a := argmax p
  let b := argmax f
  change (p a - p b)^2 ≤ 2 * sqError f p
  by_cases h : a = b
  · rw [h, sub_self, zero_pow (by decide : (2:ℕ) ≠ 0)]
    exact mul_nonneg (by norm_num) (sqError_nonneg f p)
  have h1 : 0 ≤ p a - p b := sub_nonneg.mpr (best_ge p b)
  have h2 : p a - p b ≤ (p a - f a) + (f b - p b) := by
    have hmax : f a ≤ f b := best_ge f a
    linarith
  calc
    _ ≤ ((p a - f a) + (f b - p b))^2 := by gcongr
    _ ≤ 2 * ((p a - f a)^2 + (f b - p b)^2) := by nlinarith [sq_nonneg ((p a-f a)-(f b-p b))]
    _ ≤ _ := by gcongr; exact two_coordinate_bound _ _ _ _ h

theorem expected_square_lower (law : Law C) (f : C → ℝ) :
    (expect law f)^2 ≤ expect law (fun x => f x^2) := by
  let m := expect law f
  have h := expect_nonneg law (fun c => (f c - m)^2) (fun _ => sq_nonneg _)
  have hh : expect law (fun c => (f c - m)^2) = expect law (fun c => f c^2) - m^2 := by
    simp_rw [show ∀ c, (f c - m)^2 = f c^2 - (2*m)*f c + m^2 from fun _ => by ring]
    rw [expect_add, expect_sub, expect_scale, expect_const]
    change _ - 2*m*m + m^2 = _
    ring
  linarith

def readoutAccuracy (law : Law C) (target : C → Law Y) (read : C → Y) : ℝ :=
  expect law (fun c => (target c).weight (read c))

theorem argmax_accuracy_regret_le_sqrt_excess (law : Law C) (target : C → Law Y)
    (f : C → Y → ℝ) :
    readoutAccuracy law target (fun c => argmax (target c).weight) -
      readoutAccuracy law target (fun c => argmax (f c)) ≤
      Real.sqrt (2 * (brier law target f - brierFloor law target)) := by
  let gap (c : C) := (target c).weight (argmax (target c).weight) - (target c).weight (argmax (f c))
  unfold readoutAccuracy
  rw [← expect_sub, brier_excess_risk_identity, add_sub_cancel_left]
  apply Real.le_sqrt_of_sq_le
  change (expect law gap)^2 ≤ _
  calc
    _ ≤ expect law (fun c => gap c ^ 2) := expected_square_lower _ _
    _ ≤ expect law (fun c => 2 * sqError (f c) (target c).weight) :=
      expect_mono _ fun c => argmax_pointwise_squared (target c).weight (f c)
    _ = _ := expect_scale _ _ _

theorem argmax_margin_error_bound (p f : Y → ℝ) (margin : ℝ)
    (uniqueGap : ∀ y ≠ argmax p, margin ≤ p (argmax p) - p y)
    (hm : 0 ≤ margin) (different : argmax f ≠ argmax p) :
    margin^2 ≤ 2 * sqError f p :=
  (pow_le_pow_left₀ hm (uniqueGap _ different) 2).trans (argmax_pointwise_squared _ _)

/-- Selects one nearest codeword, including a fixed choice on ties. -/
def nearest {K : Type*} [Fintype K] [Nonempty K] (code : K → Y → ℝ) (v : Y → ℝ) : K :=
  best (fun k => -sqError v (code k))

omit [Nonempty Y] in
theorem sqError_triangle_two (a b c : Y → ℝ) :
    sqError a c ≤ 2 * (sqError b a + sqError b c) := by
  unfold sqError
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun y _ => by nlinarith [sq_nonneg (a y + c y - 2*b y)]

omit [Nonempty Y] in
theorem nearest_wrong_cost {K : Type*} [Fintype K] [Nonempty K] (code : K → Y → ℝ)
    (v : Y → ℝ) (truth : K) (D : ℝ)
    (separated : ∀ i j, i ≠ j → D ≤ sqError (code i) (code j))
    (wrong : nearest code v ≠ truth) : D ≤ 4 * sqError v (code truth) := by
  have h := best_ge (fun k => -sqError v (code k)) truth
  change -sqError v (code truth) ≤ -sqError v (code (nearest code v)) at h
  have ht := sqError_triangle_two (code (nearest code v)) v (code truth)
  linarith [separated _ _ wrong]

omit [Nonempty Y] in
theorem nearest_code_decoder_error_bound {K : Type*} [Fintype K] [Nonempty K]
    (law : Law C) (code : K → Y → ℝ) (v : C → Y → ℝ) (truth : C → K)
    (D : ℝ) (positive : 0 < D) (separated : ∀ i j, i ≠ j → D ≤ sqError (code i) (code j)) :
    expect law (fun c => bit (nearest code (v c) ≠ truth c)) ≤
      4 * expect law (fun c => sqError (v c) (code (truth c))) / D := by
  apply (le_div_iff₀ positive).mpr
  rw [mul_comm, ← expect_scale, ← expect_scale]
  apply expect_mono; intro c
  by_cases h : nearest code (v c) ≠ truth c
  · simpa [bit,h] using nearest_wrong_cost code (v c) (truth c) D separated h
  · simpa [bit,h] using mul_nonneg (by norm_num : (0:ℝ) ≤ 4) (sqError_nonneg (v c) (code (truth c)))

end
end RSE.Representation
