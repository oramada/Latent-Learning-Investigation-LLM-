import RSE.Advanced.RobustLeakage
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Convex.Jensen

open scoped BigOperators
open Set

namespace RSE.Advanced

noncomputable section

def klTerm (p q : ℝ) : ℝ := p * Real.log (p / q)

def relativeEntropy [Fintype A] (p q : Law A) : ℝ :=
  ∑ a, klTerm (p.weight a) (q.weight a)

def Dominated [Fintype A] (p q : Law A) : Prop :=
  ∀ a, q.weight a = 0 → p.weight a = 0

private def binaryEntropyAdjusted (x : ℝ) : ℝ :=
  x * Real.log x + (1-x) * Real.log (1-x) - 2*x^2

private theorem binaryDeriv {x : ℝ} (hx : x ∈ Ioo (0:ℝ) 1) :
    HasDerivAt binaryEntropyAdjusted (Real.log x - Real.log (1-x) - 4*x) x := by
  have h₁ := Real.hasDerivAt_mul_log hx.1.ne'
  have hc : HasDerivAt (fun y : ℝ => 1-y) (-1) x := by
    simpa using (hasDerivAt_const x (1:ℝ)).sub (hasDerivAt_id x)
  have h₂ := (Real.hasDerivAt_mul_log (sub_pos.mpr hx.2).ne').comp x hc
  have h₃ := ((hasDerivAt_id x).pow 2).const_mul (2:ℝ)
  unfold binaryEntropyAdjusted
  convert (h₁.add h₂).sub h₃ using 1
  simp only [id_eq]
  ring

private theorem binarySecondDeriv {x : ℝ} (hx : x ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (deriv binaryEntropyAdjusted) (1/x + 1/(1-x)-4) x := by
  have h₁ := Real.hasDerivAt_log hx.1.ne'
  have hc : HasDerivAt (fun y : ℝ => 1-y) (-1) x := by
    simpa using (hasDerivAt_const x (1:ℝ)).sub (hasDerivAt_id x)
  have h₂ := (Real.hasDerivAt_log (sub_pos.mpr hx.2).ne').comp x hc
  have h₃ := (hasDerivAt_id x).const_mul (4:ℝ)
  have h : HasDerivAt (fun y => Real.log y - Real.log (1-y) - 4*y) (1/x+1/(1-x)-4) x := by
    convert (h₁.sub h₂).sub h₃ using 1
    rw [one_div,one_div]
    ring
  apply h.congr_of_eventuallyEq
  filter_upwards [isOpen_Ioo.mem_nhds hx] with y hy
  exact (binaryDeriv hy).deriv

private theorem binaryConvex : ConvexOn ℝ (Icc (0:ℝ) 1) binaryEntropyAdjusted := by
  apply convexOn_of_deriv2_nonneg (convex_Icc _ _)
  · have hf : Continuous (fun x : ℝ => 1-x) := continuous_const.sub continuous_id
    exact ((Real.continuous_mul_log.add (Real.continuous_mul_log.comp hf)).sub
      (continuous_const.mul (continuous_id.pow 2))).continuousOn
  · rw [interior_Icc]
    exact fun x hx => (binaryDeriv hx).differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    exact fun x hx => (binarySecondDeriv hx).differentiableAt.differentiableWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    change 0 ≤ deriv (deriv binaryEntropyAdjusted) x
    rw [(binarySecondDeriv hx).deriv]
    have hy := sub_pos.mpr hx.2
    have hp : 0 < x*(1-x) := mul_pos hx.1 hy
    apply nonneg_of_mul_nonneg_right _ hp
    have he : (1/x+1/(1-x)-4)*(x*(1-x)) = (2*x-1)^2 := by
      field_simp [hx.1.ne',hy.ne']
      ring
    rw [mul_comm,he]
    exact sq_nonneg _

private theorem binary_kl_ge_sq {p q : ℝ} (hp : p ∈ Icc (0:ℝ) 1)
    (hq : q ∈ Ioo (0:ℝ) 1) (hpq : q ≤ p) :
    2*(p-q)^2 ≤ klTerm p q + klTerm (1-p) (1-q) := by
  have hq' : q ∈ Icc (0:ℝ) 1 := ⟨hq.1.le,hq.2.le⟩
  by_cases h : p=q
  · subst p
    simp [klTerm, hq.1.ne', (sub_pos.mpr hq.2).ne']
  have hlt : q < p := lt_of_le_of_ne hpq (Ne.symm h)
  have hs := binaryConvex.le_slope_of_hasDerivAt hq' hp hlt (binaryDeriv hq)
  rw [slope_def_field] at hs
  have he := (le_div_iff₀ (sub_pos.mpr hlt)).mp hs
  unfold binaryEntropyAdjusted at he
  have log_term (a b : ℝ) (hb : b ≠ 0) : klTerm a b = a*Real.log a-a*Real.log b := by
    by_cases ha : a=0
    · simp [ha,klTerm]
    · rw [klTerm,Real.log_div ha hb, mul_sub]
  rw [log_term p q hq.1.ne',log_term (1-p) (1-q) (sub_pos.mpr hq.2).ne']
  linear_combination he

private theorem klTerm_swap (a b : ℝ) : b * ((a/b) * Real.log (a/b)) = klTerm a b := by
  by_cases h : b = 0
  · simp [h,klTerm]
  · unfold klTerm
    field_simp

private theorem log_sum [Fintype A] (p q : Law A) (hd : Dominated p q) (s : Finset A) :
    klTerm (∑ a ∈ s, p.weight a) (∑ a ∈ s, q.weight a) ≤
      ∑ a ∈ s, klTerm (p.weight a) (q.weight a) := by
  let b := ∑ a ∈ s, q.weight a
  have hb : 0 ≤ b := Finset.sum_nonneg fun a _ => q.nonnegative a
  by_cases hz : b = 0
  · have hq (a : A) (ha : a ∈ s) : q.weight a = 0 := by
      have h := Finset.single_le_sum (fun x _ => q.nonnegative x) ha
      change q.weight a ≤ b at h
      rw [hz] at h
      exact le_antisymm h (q.nonnegative a)
    have hp (a : A) (ha : a ∈ s) := hd a (hq a ha)
    rw [Finset.sum_eq_zero hp, Finset.sum_eq_zero hq]
    rw [Finset.sum_eq_zero (fun i hi => by simp [klTerm,hp i hi])]
    simp [klTerm]
  · have sum_div (f : A → ℝ) : (∑ i ∈ s, f i/b) = (∑ i ∈ s, f i)/b := by
      simp only [div_eq_mul_inv, Finset.sum_mul]
    have hsum : (∑ i ∈ s, q.weight i / b) = 1 := by
      rw [sum_div]
      exact div_self hz
    have he (i : A) :
        (q.weight i/b) * (p.weight i/q.weight i) = p.weight i/b := by
      by_cases h : q.weight i = 0
      · simp [h,hd i h]
      · field_simp
        ring
    have h := Real.convexOn_mul_log.map_sum_le (t := s)
      (w := fun i => q.weight i/b) (p := fun i => p.weight i/q.weight i)
      (fun i _ => div_nonneg (q.nonnegative i) hb) hsum
      (fun i _ => div_nonneg (p.nonnegative i) (q.nonnegative i))
    simp only [smul_eq_mul,he,sum_div] at h
    have heq (i : A) : b*((q.weight i/b)*((p.weight i/q.weight i)*Real.log (p.weight i/q.weight i))) =
        klTerm (p.weight i) (q.weight i) := by
      have hc : b*(q.weight i/b)=q.weight i := by field_simp
      rw [← mul_assoc, hc, klTerm_swap]
    have h := mul_le_mul_of_nonneg_left h hb
    rw [Finset.mul_sum] at h
    simp only [heq,klTerm_swap] at h
    exact h

theorem finite_pinsker_squared [Fintype A] (p q : Law A) (hd : Dominated p q) :
    2 * tv p q ^ 2 ≤ relativeEntropy p q := by
  classical
  let s := Finset.univ.filter fun a => q.weight a ≤ p.weight a
  let x := ∑ a ∈ s, p.weight a
  let y := ∑ a ∈ s, q.weight a
  have hsum (r : Law A) : (∑ a ∈ s, r.weight a) + (∑ a ∈ sᶜ, r.weight a) = 1 := by
    have hdis : Disjoint s sᶜ := disjoint_compl_right
    rw [← Finset.sum_union hdis, Finset.union_compl, r.total]
  have hx : x ∈ Icc (0:ℝ) 1 := ⟨Finset.sum_nonneg fun a _ => p.nonnegative a,
    by have hn := Finset.sum_nonneg (s := sᶜ) (fun a _ => p.nonnegative a)
       have ht := hsum p
       change x + _ = _ at ht
       linarith⟩
  have hy : y ∈ Icc (0:ℝ) 1 := ⟨Finset.sum_nonneg fun a _ => q.nonnegative a,
    by have hn := Finset.sum_nonneg (s := sᶜ) (fun a _ => q.nonnegative a)
       have ht := hsum q
       change y + _ = _ at ht
       linarith⟩
  have htv : tv p q = x-y := by
    unfold tv
    rw [← Finset.sum_sub_distrib, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro a _
    by_cases h : q.weight a ≤ p.weight a
    · simp [h,max_eq_left (sub_nonneg.mpr h)]
    · simp [h,max_eq_right (sub_nonpos.mpr (le_of_not_ge h))]
  have hge : klTerm x y + klTerm (1-x) (1-y) ≤ relativeEntropy p q := by
    have hx' : (∑ a ∈ sᶜ, p.weight a) = 1-x := eq_sub_of_add_eq' (hsum p)
    have hy' : (∑ a ∈ sᶜ, q.weight a) = 1-y := eq_sub_of_add_eq' (hsum q)
    have h := add_le_add (log_sum p q hd s) (log_sum p q hd sᶜ)
    rw [hx',hy',← Finset.sum_union disjoint_compl_right,Finset.union_compl] at h
    exact h
  have hmono : y ≤ x := Finset.sum_le_sum fun a ha => (Finset.mem_filter.mp ha).2
  have hzero (r : Finset A) (h : ∑ a ∈ r, q.weight a = 0) :
      ∑ a ∈ r, p.weight a = 0 := by
    apply Finset.sum_eq_zero
    intro a ha
    apply hd a
    have hb := Finset.single_le_sum (fun b _ => q.nonnegative b) ha
    rw [h] at hb
    exact le_antisymm hb (q.nonnegative a)
  rw [htv]
  by_cases h₀ : y = 0
  · have hx' : x = 0 := hzero s h₀
    simpa [hx',h₀,klTerm] using hge
  · by_cases h₁ : y=1
    · have he : x=1 := le_antisymm hx.2 (h₁ ▸ hmono)
      simpa [he,h₁,klTerm] using hge
    · exact (binary_kl_ge_sq hx ⟨lt_of_le_of_ne hy.1 (Ne.symm h₀),lt_of_le_of_ne hy.2 h₁⟩ hmono).trans hge

theorem finite_pinsker [Fintype A] (p q : Law A) (hd : Dominated p q) :
    tv p q ≤ Real.sqrt (relativeEntropy p q / 2) :=
  Real.le_sqrt_of_sq_le (by linarith [finite_pinsker_squared p q hd])

/-- The two marginals retain the entire transcript as their second coordinate. -/
def leftMarginal [Fintype A] [Fintype T] (p : Law (A × T)) : Law A where
  weight a := ∑ t, p.weight (a,t)
  nonnegative a := Finset.sum_nonneg fun t _ => p.nonnegative (a,t)
  total := by rw [← Fintype.sum_prod_type]; exact p.total

def rightMarginal [Fintype A] [Fintype T] (p : Law (A × T)) : Law T where
  weight t := ∑ a, p.weight (a,t)
  nonnegative t := Finset.sum_nonneg fun a _ => p.nonnegative (a,t)
  total := by rw [Finset.sum_comm, ← Fintype.sum_prod_type]; exact p.total

def independentLaw [Fintype A] [Fintype T] (p : Law A) (q : Law T) : Law (A × T) :=
  bind q (fun t => bind p (fun a => point (a,t)))

@[simp] theorem independentLaw_weight [Fintype A] [Fintype T]
    (p : Law A) (q : Law T) (a : A) (t : T) :
    (independentLaw p q).weight (a,t) = p.weight a * q.weight t := by
  classical
  simp [independentLaw,bind,expect,point,bit,Prod.mk.injEq,ite_and,ite_mul,mul_ite,mul_comm]

theorem dominated_marginals [Fintype A] [Fintype T] (p : Law (A × T)) :
    Dominated p (independentLaw (leftMarginal p) (rightMarginal p)) := by
  classical
  rintro ⟨a,t⟩ h
  rw [independentLaw_weight, mul_eq_zero] at h
  have ha : p.weight (a,t) ≤ (leftMarginal p).weight a :=
    Finset.single_le_sum (fun j _ => p.nonnegative (a,j)) (Finset.mem_univ t)
  have ht : p.weight (a,t) ≤ (rightMarginal p).weight t :=
    Finset.single_le_sum (fun i _ => p.nonnegative (i,t)) (Finset.mem_univ a)
  exact le_antisymm (h.elim (fun h => h ▸ ha) (fun h => h ▸ ht)) (p.nonnegative _)

/-- Mutual information in nats, in its finite joint-density form. -/
def fullTranscriptMI [Fintype A] [Fintype T] (p : Law (A × T)) : ℝ :=
  ∑ u, klTerm (p.weight u)
    ((leftMarginal p).weight u.1 * (rightMarginal p).weight u.2)

theorem relative_entropy_product_marginals [Fintype A] [Fintype T]
    (p : Law (A × T)) :
    relativeEntropy p (independentLaw (leftMarginal p) (rightMarginal p)) =
      fullTranscriptMI p := by
  unfold relativeEntropy fullTranscriptMI
  apply Finset.sum_congr rfl
  rintro ⟨a,t⟩ _
  rw [independentLaw_weight]

theorem full_transcript_mi_eq_conditional_mi [Fintype A] [Fintype T] (p : Law (A × T)) :
    fullTranscriptMI p = Information.conditionalMI p Prod.fst Prod.snd (fun _ => ()) := by
  classical
  have hl (a : A) (t : T) :
      Information.outcome p (fun v => ((),v.1)) (a,t) = (leftMarginal p).weight a := by
    simp only [Information.outcome,Information.mass,Fintype.sum_prod_type,leftMarginal,
      Prod.mk.injEq,true_and]
    rw [Finset.sum_comm]
    simp
  have hr (a : A) (t : T) :
      Information.outcome p (fun v => ((),v.2)) (a,t) = (rightMarginal p).weight t := by
    simp [Information.outcome,Information.mass,Fintype.sum_prod_type,rightMarginal]
  have hone (u : A × T) : Information.outcome p (fun _ => ()) u = 1 := by
    simp [Information.outcome,Information.mass,p.total]
  have hfst (a : A) (t : T) :
      Information.conditionalMass p Prod.fst (fun _ => ()) (a,t) = (leftMarginal p).weight a := by
    rw [Information.conditionalMass,hone]
    simpa only [div_one] using hl a t
  have hcond (a : A) (t : T) :
      Information.conditionalMass p Prod.fst (fun u => ((),u.2)) (a,t) =
        p.weight (a,t) / (rightMarginal p).weight t := by
    unfold Information.conditionalMass
    congr 1
    · simp [Information.outcome,Information.mass,Fintype.sum_prod_type,
        Finset.sum_ite_irrel,Prod.mk.injEq,ite_and]
    · exact hr a t
  unfold fullTranscriptMI Information.conditionalMI Information.conditionalEntropy
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  rintro ⟨a,t⟩ _
  rw [hfst,hcond]
  by_cases hz : p.weight (a,t) = 0
  · simp [hz,klTerm]
  · have hn := lt_of_le_of_ne (p.nonnegative (a,t)) (Ne.symm hz)
    have h₁ : 0 < (leftMarginal p).weight a :=
      hn.trans_le (Finset.single_le_sum (fun j _ => p.nonnegative (a,j)) (Finset.mem_univ t))
    have h₂ : 0 < (rightMarginal p).weight t :=
      hn.trans_le (Finset.single_le_sum (fun i _ => p.nonnegative (i,t)) (Finset.mem_univ a))
    rw [klTerm,Real.log_div hz (mul_ne_zero h₁.ne' h₂.ne'),
      Real.log_mul h₁.ne' h₂.ne',Real.log_div hz h₂.ne']
    ring

theorem full_transcript_pinsker [Fintype A] [Fintype T] (p : Law (A × T)) :
    tv p (independentLaw (leftMarginal p) (rightMarginal p)) ≤
      Real.sqrt (fullTranscriptMI p / 2) := by
  rw [← relative_entropy_product_marginals]
  exact finite_pinsker _ _ (dominated_marginals p)

theorem full_transcript_policy_bound [Fintype A] [Fintype T] (p : Law (A × T))
    (score : A × T → ℝ) (h : ∀ u, 0 ≤ score u ∧ score u ≤ 1) :
    |expect p score - expect (independentLaw (leftMarginal p) (rightMarginal p)) score| ≤
      Real.sqrt (fullTranscriptMI p / 2) :=
  joint_tv_policy_contraction _ _ _ (full_transcript_pinsker p) score h

theorem mutual_information_leakage_corollary [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype T] (p : Law (Latent.Library d A × T))
    (prior : leftMarginal p = Information.uniform (Latent.Library d A))
    (hd : 0 < d) (k : Nat) (policy : T → Latent.Policy d A) :
    let δ := Real.sqrt (fullTranscriptMI p / 2)
    let acc := expect p (fun u => mean (Fin d) fun i =>
      bit (u.1 i = (policy u.2).predict (Latent.run (policy u.2).ask u.1 k) i))
    acc ≤ min 1 (Latent.curve d k (Latent.chance A) + δ) ∧
    (∀ a, Latent.chance A < 1 → a ≤ acc →
      Latent.labelThreshold d (Latent.chance A) (a-δ) ≤ k) := by
  dsimp only
  have htv := full_transcript_pinsker p
  rw [prior] at htv
  have h := leaky_dispersed_label_lower_bound p (rightMarginal p) _ hd k policy htv
  constructor
  · apply le_min _ h
    rw [← expect_const p 1]
    apply expect_mono
    intro u
    haveI : Nonempty (Fin d) := ⟨⟨0,hd⟩⟩
    rw [← mean_const (Fin d) 1]
    exact mean_mono fun _ => bit_le_one _
  · intro a hc ha
    exact leaky_label_threshold hd hc k (ha.trans h)

end
end RSE.Advanced
