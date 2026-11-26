import RSE.Advanced.RobustLeakage
import RSE.Predictive.Accessibility

namespace RSE.Predictive

open Advanced

noncomputable section

theorem surrogate_regret_bound (S U : L → ℝ) (a b ε δ : ℝ) (hb : 0 ≤ b)
    (calibrated : ∀ l, |U l - (a+b*S l)| ≤ ε)
    (chosen alternative : L) (gap : S alternative ≤ S chosen + δ) :
    U alternative - U chosen ≤ b*δ+2*ε := by
  have h₁ := (abs_le.mp (calibrated alternative)).2
  have h₂ := (abs_le.mp (calibrated chosen)).1
  have hg := mul_le_mul_of_nonneg_left gap hb
  linarith

theorem surrogate_margin_sign_certificate (S U : L → ℝ) (a b ε : ℝ) (hb : 0 < b)
    (calibrated : ∀ l, |U l - (a+b*S l)| ≤ ε) (x y : L)
    (margin : 2*ε/b < S x - S y) : U y < U x := by
  have hx := (abs_le.mp (calibrated x)).1
  have hy := (abs_le.mp (calibrated y)).2
  have hm := (div_lt_iff₀ hb).mp margin
  linarith

theorem weight_tv_visibility_stability [Fintype I] (w w' : Law I) (v : I → ℝ)
    (h : ∀ i, 0 ≤ v i ∧ v i ≤ 1) :
    |expect w v - expect w' v| ≤ tv w w' :=
  joint_tv_policy_contraction _ _ _ le_rfl v h

theorem window_mixture_tv_stability [Fintype W] (mix₁ mix₂ : Law W) (visible : W → ℝ)
    (h : ∀ w, 0 ≤ visible w ∧ visible w ≤ 1) :
    |expect mix₁ visible - expect mix₂ visible| ≤ tv mix₁ mix₂ :=
  weight_tv_visibility_stability _ _ _ h

theorem perturbed_margin_order (S S' : L → ℝ) (δ : ℝ) (h : ∀ l, |S l - S' l| ≤ δ)
    (x y : L) (hm : 2*δ < S x - S y) : S' y < S' x := by
  have hx := (abs_le.mp (h x)).2
  have hy := (abs_le.mp (h y)).1
  linarith

private theorem unit_pow_lipschitz (x y : ℝ) (hx : 0 ≤ x ∧ x ≤ 1) (hy : 0 ≤ y ∧ y ≤ 1)
    (n : Nat) : |x^n-y^n| ≤ (n:ℝ)*|x-y| := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ',pow_succ']
    calc
      _ ≤ |x*x^n - x*y^n| + |x*y^n - y*y^n| := abs_sub_le _ _ _
      _ = x * |x^n-y^n| + y^n * |x-y| := by
        rw [← mul_sub,← sub_mul,abs_mul,abs_mul,abs_of_nonneg hx.1,
          abs_of_nonneg (pow_nonneg hy.1 _),mul_comm |x-y|]
      _ ≤ (n:ℝ)*|x-y| + |x-y| := by
        apply add_le_add
        · have hm : x*|x^n-y^n| ≤ |x^n-y^n| := by
            simpa only [one_mul] using mul_le_mul_of_nonneg_right hx.2 (abs_nonneg (x^n-y^n))
          exact hm.trans ih
        · simpa using mul_le_mul_of_nonneg_right (pow_le_one₀ hy.1 hy.2) (abs_nonneg (x-y))
      _ = _ := by push_cast; ring

theorem saturation_lipschitz (p q : ℝ) (hp : 0 ≤ p ∧ p ≤ 1) (hq : 0 ≤ q ∧ q ≤ 1)
    (n : Nat) :
    |(1-(1-p)^n) - (1-(1-q)^n)| ≤ (n:ℝ)*|p-q| := by
  have h := unit_pow_lipschitz (1-p) (1-q) ⟨by linarith [hp.2],by linarith [hp.1]⟩
    ⟨by linarith [hq.2],by linarith [hq.1]⟩ n
  rw [show (1-p)-(1-q) = q-p by ring,abs_sub_comm q p] at h
  rw [show (1-(1-p)^n) - (1-(1-q)^n) = (1-q)^n - (1-p)^n by ring,
    abs_sub_comm ((1-q)^n) ((1-p)^n)]
  exact h

def saturation (n : Nat) (p : ℝ) : ℝ := 1-(1-p)^n

theorem saturated_task_channel_stability [Fintype I] (w v : Law I)
    (p q : I → ℝ) (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1) (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (n : Nat) :
    |expect w (fun i => saturation n (p i)) - expect v (fun i => saturation n (q i))| ≤
      tv w v + expect v (fun i => (n:ℝ)*|p i-q i|) := by
  have h (i : I) : 0 ≤ saturation n (p i) ∧ saturation n (p i) ≤ 1 := by
    unfold saturation
    exact ⟨sub_nonneg.mpr (pow_le_one₀ (sub_nonneg.mpr (hp i).2)
      (by linarith [(hp i).1])), sub_le_self _ (pow_nonneg (sub_nonneg.mpr (hp i).2) _)⟩
  apply (abs_sub_le _ (expect v (fun i => saturation n (p i))) _).trans
  apply add_le_add (weight_tv_visibility_stability w v _ h)
  unfold expect
  rw [← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro i _
  rw [← mul_sub,abs_mul,abs_of_nonneg (v.nonnegative i)]
  exact mul_le_mul_of_nonneg_left (saturation_lipschitz _ _ (hp i) (hq i) n) (v.nonnegative i)

def worstScore [Fintype Scenario] [Nonempty Scenario] (score : Scenario → L → ℝ) (l : L) : ℝ :=
  score (best (fun s => -score s l)) l

theorem robust_layout_optimum_attained [Fintype Scenario] [Nonempty Scenario]
    [Fintype L] [Nonempty L] (score : Scenario → L → ℝ) (nominal : L → ℝ) (δ : ℝ)
    (h : ∀ s l, |score s l - nominal l| ≤ δ) :
    ∃ l, (∀ l', worstScore score l' ≤ worstScore score l) ∧
      nominal (best nominal) - δ ≤ worstScore score l := by
  refine ⟨best (worstScore score),best_ge _,?_⟩
  have h₀ := (abs_le.mp (h (best (fun s => -score s (best nominal))) (best nominal))).1
  exact (show nominal (best nominal) - δ ≤ worstScore score (best nominal) by
    unfold worstScore; linarith).trans (best_ge _ _)

def scenarioRegret [Fintype L] [Nonempty L] (score : Scenario → L → ℝ)
    (s : Scenario) (l : L) : ℝ := score s (best (score s)) - score s l

def worstRegret [Fintype Scenario] [Nonempty Scenario] [Fintype L] [Nonempty L]
    (score : Scenario → L → ℝ) (l : L) : ℝ :=
  scenarioRegret score (best (fun s => scenarioRegret score s l)) l

theorem minimax_layout_regret_attained [Fintype Scenario] [Nonempty Scenario]
    [Fintype L] [Nonempty L] (score : Scenario → L → ℝ) (nominal : L → ℝ) (δ : ℝ)
    (h : ∀ s l, |score s l - nominal l| ≤ δ) :
    ∃ l, (∀ l', worstRegret score l ≤ worstRegret score l') ∧ worstRegret score l ≤ 2*δ := by
  let l := best (fun x => -worstRegret score x)
  have opt (x : L) : worstRegret score l ≤ worstRegret score x :=
    neg_le_neg_iff.mp (best_ge (fun y => -worstRegret score y) x)
  refine ⟨l,opt,(opt (best nominal)).trans ?_⟩
  let s := best (fun s => scenarioRegret score s (best nominal))
  let x := best (score s)
  change score s x - score s (best nominal) ≤ 2*δ
  have hx := (abs_le.mp (h s x)).2
  have hb := (abs_le.mp (h s (best nominal))).1
  have hn := best_ge nominal x
  linarith

end
end RSE.Predictive
