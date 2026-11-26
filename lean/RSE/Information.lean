import RSE.FiniteProbability
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open scoped BigOperators

namespace RSE.Information

noncomputable section

-- Arbitrary finite probability space. Observations can have infinite
-- codomains because only their finite images contribute to the entropy.
structure Distribution (Ω : Type*) [Fintype Ω] where
  weight : Ω → ℝ
  nonnegative : ∀ ω, 0 ≤ weight ω
  total : ∑ ω, weight ω = 1

def mass [Fintype Ω] (p : Distribution Ω) (event : Ω → Prop) : ℝ := by
  classical
  exact ∑ ω, if event ω then p.weight ω else 0

theorem mass_congr [Fintype Ω] (p : Distribution Ω) {a b : Ω → Prop}
    (h : ∀ ω, a ω ↔ b ω) : mass p a = mass p b := by
  exact congrArg (mass p) (funext fun ω => propext (h ω))

def outcome [Fintype Ω] (p : Distribution Ω) (x : Ω → A) (ω : Ω) : ℝ :=
  mass p (fun v => x v = x ω)

def conditionalMass [Fintype Ω] (p : Distribution Ω) (x : Ω → A) (b : Ω → B)
    (ω : Ω) : ℝ :=
  outcome p (fun v => (b v, x v)) ω / outcome p b ω

def entropy [Fintype Ω] (p : Distribution Ω) (x : Ω → A) : ℝ :=
  ∑ ω, p.weight ω * (-Real.log (outcome p x ω))

def conditionalEntropy [Fintype Ω] (p : Distribution Ω) (x : Ω → A) (b : Ω → B) : ℝ :=
  ∑ ω, p.weight ω * (-Real.log (conditionalMass p x b ω))

def conditionalMI [Fintype Ω] (p : Distribution Ω)
    (q : Ω → Q) (x : Ω → A) (b : Ω → B) : ℝ :=
  conditionalEntropy p q b - conditionalEntropy p q (fun v => (b v, x v))

def Lossless (b : Ω → B) (x : Ω → A) (s : Ω → S) : Prop :=
  ∀ v ω, b v = b ω → (x v = x ω ↔ s v = s ω)

theorem lossless_of_inverse (b : Ω → B) (x : Ω → A)
    (encode : B → A → S) (decode : B → S → A)
    (left : ∀ ω, decode (b ω) (encode (b ω) (x ω)) = x ω) :
    Lossless b x (fun ω => encode (b ω) (x ω)) := by
  intro v ω hb
  dsimp only []
  constructor
  · intro h
    rw [hb, h]
  · intro h
    have hl := left v
    rw [← hb] at h
    have he : encode (b v) (x v) = encode (b v) (x ω) := h
    rw [he, hb, left ω] at hl
    exact hl.symm

theorem conditionalEntropy_invariant [Fintype Ω] (p : Distribution Ω)
    (b : Ω → B) (x : Ω → A) (s : Ω → S) (h : Lossless b x s) :
    conditionalEntropy p x b = conditionalEntropy p s b := by
  apply Finset.sum_congr rfl
  intro ω _
  congr 3
  unfold conditionalMass
  congr 1
  apply mass_congr
  intro v
  simp only [Prod.mk.injEq]
  exact and_congr_right (h v ω)

theorem conditioning_invariant [Fintype Ω] (p : Distribution Ω)
    (b : Ω → B) (q : Ω → Q) (x : Ω → A) (s : Ω → S) (h : Lossless b x s) :
    conditionalEntropy p q (fun v => (b v, x v)) =
      conditionalEntropy p q (fun v => (b v, s v)) := by
  apply Finset.sum_congr rfl
  intro ω _
  have h₁ : outcome p (fun v => (b v, x v)) ω = outcome p (fun v => (b v, s v)) ω := by
    apply mass_congr
    intro v
    simp only [Prod.mk.injEq]
    exact and_congr_right (h v ω)
  have h₂ : outcome p (fun v => ((b v, x v), q v)) ω =
      outcome p (fun v => ((b v, s v), q v)) ω := by
    apply mass_congr
    intro v
    simp only [Prod.mk.injEq]
    exact and_congr_left' (and_congr_right (h v ω))
  simp only [conditionalMass, h₁, h₂]

theorem information_equivalence [Fintype Ω] (p : Distribution Ω)
    (b : Ω → B) (q : Ω → Q) (x : Ω → A) (tree : Ω → S) (level : Ω → T)
    (ht : Lossless b x tree) (hl : Lossless b x level) :
    conditionalMI p q tree b = conditionalMI p q x b ∧
      conditionalMI p q level b = conditionalMI p q x b ∧
      conditionalEntropy p tree b = conditionalEntropy p x b ∧
      conditionalEntropy p level b = conditionalEntropy p x b := by
  refine ⟨?_, ?_, (conditionalEntropy_invariant p b x tree ht).symm,
    (conditionalEntropy_invariant p b x level hl).symm⟩
  · unfold conditionalMI
    rw [conditioning_invariant p b q x tree ht]
  · unfold conditionalMI
    rw [conditioning_invariant p b q x level hl]

theorem mass_self_positive [Fintype Ω] (p : Distribution Ω) (x : Ω → A) (ω : Ω)
    (h : 0 < p.weight ω) : 0 < outcome p x ω := by
  classical
  unfold outcome mass
  apply lt_of_lt_of_le h
  have hω := Finset.single_le_sum
    (f := fun v => if x v = x ω then p.weight v else 0)
    (fun v _ => by dsimp only []; split; exact p.nonnegative v; exact le_rfl) (Finset.mem_univ ω)
  simpa using hω

theorem entropy_chain [Fintype Ω] (p : Distribution Ω) (b : Ω → B) (x : Ω → A) :
    entropy p (fun v => (b v, x v)) = entropy p b + conditionalEntropy p x b := by
  unfold entropy conditionalEntropy
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro ω _
  by_cases h : p.weight ω = 0
  · simp [h]
  · have hp := lt_of_le_of_ne (p.nonnegative ω) (Ne.symm h)
    rw [conditionalMass, Real.log_div (mass_self_positive p _ _ hp).ne'
      (mass_self_positive p _ _ hp).ne']
    ring

theorem access_penalty [Fintype Ω] (p : Distribution Ω) (t : Ω → T)
    (c : Ω → C) (d : Ω → D) :
    conditionalEntropy p t c - conditionalEntropy p t (fun ω => (c ω, d ω)) =
      conditionalMI p t d c := rfl

theorem deterministic_expansion [Fintype Ω] (p : Distribution Ω)
    (b : Ω → B) (q : Ω → Q) (x : B → A) :
    conditionalMI p q (x ∘ b) b = 0 := by
  have h : Lossless b (x ∘ b) (fun _ => ()) := by
    intro v ω hb
    simp [Function.comp_def, hb]
  unfold conditionalMI
  rw [conditioning_invariant p b q _ _ h]
  have hc : conditionalEntropy p q (fun ω => (b ω, ())) = conditionalEntropy p q b := by
    apply Finset.sum_congr rfl
    intro ω _
    unfold conditionalMass
    have h₁ : outcome p (fun v => (b v, ())) ω = outcome p b ω := by
      apply mass_congr
      simp
    have h₂ : outcome p (fun v => ((b v, ()), q v)) ω =
        outcome p (fun v => (b v, q v)) ω := by
      apply mass_congr
      simp
    rw [h₁, h₂]
  rw [hc, sub_self]

def logLoss [Fintype A] (p r : A → ℝ) : ℝ :=
  ∑ a, p a * (-Real.log (r a))

-- The proposed model can be a subprobability law, as with a predictor
-- on the finite set of terminating suffixes. Positive true mass requires
-- positive model mass for finite log loss.
theorem bayes_log_loss [Fintype A] (p r : A → ℝ)
    (hp : ∀ a, 0 ≤ p a) (hr : ∀ a, 0 ≤ r a)
    (ht : ∑ a, p a = 1) (hs : ∑ a, r a ≤ 1)
    (support : ∀ a, 0 < p a → 0 < r a) :
    logLoss p p ≤ logLoss p r := by
  have h (a : A) : p a * (-Real.log (p a)) - p a * (-Real.log (r a)) ≤ r a - p a := by
    by_cases hz : p a = 0
    · simpa [hz] using hr a
    · have hpos : 0 < p a := lt_of_le_of_ne (hp a) (Ne.symm hz)
      have hmodel := support a hpos
      calc
        _ = p a * Real.log (r a / p a) := by
          rw [Real.log_div hmodel.ne' hz]
          ring
        _ ≤ p a * (r a / p a - 1) :=
          mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos hmodel hpos)) (hp a)
        _ = _ := by field_simp
  have hsum := Finset.sum_le_sum (fun a _ => h a) (s := Finset.univ)
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ht] at hsum
  unfold logLoss
  linarith


theorem mass_nonnegative [Fintype Ω] (p : Distribution Ω) (e : Ω → Prop) :
    0 ≤ mass p e := by
  classical
  unfold mass
  exact Finset.sum_nonneg fun ω _ => by split; exact p.nonnegative ω; exact le_rfl

theorem mass_mono [Fintype Ω] (p : Distribution Ω) (e f : Ω → Prop)
    (h : ∀ ω, e ω → f ω) : mass p e ≤ mass p f := by
  classical
  unfold mass
  apply Finset.sum_le_sum
  intro ω _
  by_cases he : e ω
  · simp [he, h ω he]
  · by_cases hf : f ω <;> simp [he, hf, p.nonnegative ω]

def lawInContext [Fintype Ω] (p : Distribution Ω) (x : Ω → A) (b : Ω → B)
    (c : B) (a : A) : ℝ :=
  mass p (fun ω => b ω = c ∧ x ω = a) / mass p (fun ω => b ω = c)

theorem mass_sum_output [Fintype Ω] [Fintype A] (p : Distribution Ω)
    (x : Ω → A) (e : Ω → Prop) :
    ∑ a, mass p (fun ω => e ω ∧ x ω = a) = mass p e := by
  classical
  unfold mass
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro ω _
  by_cases h : e ω
  · simp [h, eq_comm]
  · simp [h]

theorem lawInContext_total [Fintype Ω] [Fintype A] (p : Distribution Ω)
    (x : Ω → A) (b : Ω → B) (c : B) :
    ∑ a, lawInContext p x b c a = if mass p (fun ω => b ω = c) = 0 then 0 else 1 := by
  unfold lawInContext
  simp only [div_eq_mul_inv, ← Finset.sum_mul, mass_sum_output]
  split <;> simp_all

theorem lawInContext_nonneg [Fintype Ω] (p : Distribution Ω)
    (x : Ω → A) (b : Ω → B) (c : B) (a : A) :
    0 ≤ lawInContext p x b c a :=
  div_nonneg (mass_nonnegative _ _) (mass_nonnegative _ _)

def conditionalRisk [Fintype Ω] (p : Distribution Ω) (x : Ω → A) (b : Ω → B)
    (predict : B → A → ℝ) : ℝ :=
  ∑ ω, p.weight ω * (-Real.log (predict (b ω) (x ω)))

theorem conditionalEntropy_eq_risk [Fintype Ω] (p : Distribution Ω)
    (x : Ω → A) (b : Ω → B) :
    conditionalEntropy p x b = conditionalRisk p x b (lawInContext p x b) := by
  unfold conditionalEntropy conditionalRisk
  apply Finset.sum_congr rfl
  intro ω _
  congr 3
  unfold conditionalMass lawInContext
  congr 1
  apply mass_congr
  simp

theorem risk_by_context [Fintype Ω] [Fintype A] [Fintype B] (p : Distribution Ω)
    (x : Ω → A) (b : Ω → B) (predict : B → A → ℝ) :
    conditionalRisk p x b predict =
      ∑ c, mass p (fun ω => b ω = c) * logLoss (lawInContext p x b c) (predict c) := by
  classical
  have hm (c : B) (a : A) : mass p (fun ω => b ω = c) * lawInContext p x b c a =
      mass p (fun ω => b ω = c ∧ x ω = a) := by
    unfold lawInContext
    by_cases h : mass p (fun ω => b ω = c) = 0
    · have he := mass_mono p (fun ω => b ω = c ∧ x ω = a) (fun ω => b ω = c)
        (fun ω h => h.1)
      have hz := le_antisymm (he.trans_eq h) (mass_nonnegative p _)
      simp [h, hz]
    · rw [mul_comm, div_mul_cancel₀ _ h]
  symm
  unfold logLoss
  simp_rw [Finset.mul_sum, ← mul_assoc, hm]
  unfold mass conditionalRisk
  simp_rw [Finset.sum_mul]
  conv_lhs =>
    arg 2
    intro c
    rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro ω _
  have hs (c : B) : (∑ a : A,
      (@ite ℝ (b ω = c ∧ x ω = a) (Classical.propDecidable _) (p.weight ω) 0) * -Real.log (predict c a)) =
        if b ω = c then p.weight ω * -Real.log (predict c (x ω)) else 0 := by
    by_cases hc : b ω = c
    · simp [hc, ite_mul, eq_comm]
    · simp [hc]
  calc
    _ = ∑ c : B, if b ω = c then p.weight ω * -Real.log (predict c (x ω)) else 0 :=
      Finset.sum_congr rfl (fun c _ => hs c)
    _ = _ := by simp [eq_comm]

theorem conditional_bayes_optimal [Fintype Ω] [Fintype A] [Fintype B]
    (p : Distribution Ω) (x : Ω → A) (b : Ω → B) (predict : B → A → ℝ)
    (nonnegative : ∀ c a, 0 ≤ predict c a)
    (subprobability : ∀ c, ∑ a, predict c a ≤ 1)
    (support : ∀ c a, 0 < lawInContext p x b c a → 0 < predict c a) :
    conditionalEntropy p x b ≤ conditionalRisk p x b predict := by
  rw [conditionalEntropy_eq_risk, risk_by_context, risk_by_context]
  apply Finset.sum_le_sum
  intro c _
  by_cases hz : mass p (fun ω => b ω = c) = 0
  · simp [hz]
  · apply mul_le_mul_of_nonneg_left _ (mass_nonnegative p _)
    apply bayes_log_loss _ _ (lawInContext_nonneg p x b c) (nonnegative c) _
      (subprobability c) (support c)
    simp [lawInContext_total, hz]

theorem conditional_bayes_finite_support [Fintype Ω] [Fintype A]
    (p : Distribution Ω) (x : Ω → A) (b : Ω → B) (predict : B → A → ℝ)
    (nonnegative : ∀ c a, 0 ≤ predict c a)
    (subprobability : ∀ c, ∑ a, predict c a ≤ 1)
    (support : ∀ c a, 0 < lawInContext p x b c a → 0 < predict c a) :
    conditionalEntropy p x b ≤ conditionalRisk p x b predict := by
  classical
  let C := Set.range b
  let bc : Ω → C := fun ω => ⟨b ω, ⟨ω, rfl⟩⟩
  letI : Fintype C := Fintype.ofSurjective bc (by rintro ⟨c, ω, rfl⟩; exact ⟨ω, rfl⟩)
  have hl (c : C) (a : A) : lawInContext p x bc c a = lawInContext p x b c.val a := by
    unfold lawInContext
    congr 1 <;> apply mass_congr <;> intro v <;> simp [bc, Subtype.ext_iff]
  have h := conditional_bayes_optimal p x bc (fun c => predict c.val)
    (fun c => nonnegative c.val) (fun c => subprobability c.val)
    (fun c a hp => support c.val a ((hl c a) ▸ hp))
  rw [conditionalEntropy_eq_risk] at h ⊢
  change conditionalRisk p x bc (lawInContext p x bc) ≤ conditionalRisk p x b predict at h
  refine le_trans (le_of_eq ?_) h
  unfold conditionalRisk
  apply Finset.sum_congr rfl
  intro ω _
  rw [hl]

theorem conditionalMI_nonnegative [Fintype Ω] [Fintype Q] [Fintype A] [Fintype B]
    (p : Distribution Ω) (q : Ω → Q) (x : Ω → A) (b : Ω → B) :
    0 ≤ conditionalMI p q x b := by
  unfold conditionalMI
  apply sub_nonneg.mpr
  rw [conditionalEntropy_eq_risk p q b]
  exact conditional_bayes_optimal p q (fun v => (b v, x v))
    (fun c => lawInContext p q b c.1)
    (fun c => lawInContext_nonneg _ _ _ c.1)
    (fun c => by rw [lawInContext_total]; split <;> norm_num)
    (by
      rintro ⟨c, t⟩ a h
      unfold lawInContext at h ⊢
      have hnum : 0 < mass p (fun ω => (b ω, x ω) = (c, t) ∧ q ω = a) := by
        by_contra! hn
        have he := le_antisymm hn (mass_nonnegative p _)
        rw [he, zero_div] at h
        exact (lt_irrefl _ h)
      have hm : 0 < mass p (fun ω => b ω = c ∧ q ω = a) :=
        hnum.trans_le (mass_mono p _ _ (fun ω h => ⟨congrArg Prod.fst h.1, h.2⟩))
      have hb : 0 < mass p (fun ω => b ω = c) :=
        hm.trans_le (mass_mono p _ _ (fun ω h => h.1))
      exact div_pos hm hb)


theorem conditionalEntropy_eq_sub [Fintype Ω] (p : Distribution Ω) (b : Ω → B) (x : Ω → A) :
    conditionalEntropy p x b = entropy p (fun ω => (b ω, x ω)) - entropy p b := by
  rw [entropy_chain]
  ring

theorem conditionalEntropy_chain [Fintype Ω] (p : Distribution Ω) (b : Ω → B)
    (u : Ω → U) (v : Ω → V) :
    conditionalEntropy p (fun ω => (u ω, v ω)) b =
      conditionalEntropy p u b + conditionalEntropy p v (fun ω => (b ω, u ω)) := by
  have h : entropy p (fun ω => (b ω, (u ω, v ω))) =
      entropy p (fun ω => ((b ω, u ω), v ω)) := by
    apply Finset.sum_congr rfl
    intro ω _
    congr 3
    apply mass_congr
    intro z
    simp [and_assoc]
  simp only [conditionalEntropy_eq_sub, h]
  ring

def appendHistory {Ω A : Type*} (history : Ω → List A) : List (Ω → A) → Ω → List A
  | [], ω => history ω
  | next :: rest, ω => appendHistory (fun v => next v :: history v) rest ω

def autoregressiveBayes [Fintype Ω] (p : Distribution Ω) (b : Ω → B)
    (history : Ω → List A) : List (Ω → A) → ℝ
  | [] => 0
  | next :: rest =>
    conditionalEntropy p next (fun v => (b v, history v)) +
    autoregressiveBayes p b (fun v => next v :: history v) rest

-- Appending EOS as a last symbol is covered by the same chain rule.
theorem autoregressive_chain [Fintype Ω] (p : Distribution Ω) (b : Ω → B)
    (history : Ω → List A) (stream : List (Ω → A)) :
    autoregressiveBayes p b history stream =
      conditionalEntropy p (appendHistory history stream) b - conditionalEntropy p history b := by
  induction stream generalizing history with
  | nil => simp [autoregressiveBayes, appendHistory]
  | cons next rest ih =>
    simp only [autoregressiveBayes]
    change _ = conditionalEntropy p (appendHistory (fun v => next v :: history v) rest) b - _
    rw [ih]
    have he : conditionalEntropy p (fun v => next v :: history v) b =
        conditionalEntropy p (fun v => (history v, next v)) b := by
      apply conditionalEntropy_invariant
      intro v ω _
      simp [and_comm]
    rw [he, conditionalEntropy_chain]
    ring

abbrev Predictor (B A : Type*) := Nat → B → List A → A → ℝ

def sequenceRisk [Fintype Ω] (p : Distribution Ω) (b : Ω → B) (history : Ω → List A) :
    List (Ω → A) → Predictor B A → ℝ
  | [], _ => 0
  | next :: rest, model =>
    conditionalRisk p next (fun v => (b v, history v)) (fun c => model 0 c.1 c.2) +
      sequenceRisk p b (fun v => next v :: history v) rest (fun i => model (i+1))

def admissible [Fintype Ω] [Fintype A] (p : Distribution Ω) (b : Ω → B) (history : Ω → List A) :
    List (Ω → A) → Predictor B A → Prop
  | [], _ => True
  | next :: rest, model =>
    (∀ c h a, 0 ≤ model 0 c h a) ∧ (∀ c h, ∑ a, model 0 c h a ≤ 1) ∧
    (∀ (c : B × List A) a, 0 < lawInContext p next (fun v => (b v, history v)) c a →
      0 < model 0 c.1 c.2 a) ∧
    admissible p b (fun v => next v :: history v) rest (fun i => model (i+1))

theorem autoregressive_bayes_optimal [Fintype Ω] [Fintype A]
    (p : Distribution Ω) (b : Ω → B) (history : Ω → List A)
    (stream : List (Ω → A)) (model : Predictor B A)
    (h : admissible p b history stream model) :
    autoregressiveBayes p b history stream ≤ sequenceRisk p b history stream model := by
  induction stream generalizing history model with
  | nil => exact le_rfl
  | cons next rest ih =>
    obtain ⟨hn, ht, hs, hrest⟩ := h
    exact add_le_add
      (conditional_bayes_finite_support p next (fun v => (b v, history v))
        (fun c => model 0 c.1 c.2) (fun c => hn c.1 c.2) (fun c => ht c.1 c.2) hs)
      (ih _ _ hrest)

def bayesPredictor [Fintype Ω] (p : Distribution Ω) (b : Ω → B) (history : Ω → List A) :
    List (Ω → A) → Predictor B A
  | [], _, _, _, _ => 0
  | next :: _, 0, c, h, a => lawInContext p next (fun v => (b v, history v)) (c,h) a
  | next :: rest, i+1, c, h, a =>
    bayesPredictor p b (fun v => next v :: history v) rest i c h a

theorem autoregressive_bayes_attained [Fintype Ω] [Fintype A]
    (p : Distribution Ω) (b : Ω → B) (history : Ω → List A) (stream : List (Ω → A)) :
    admissible p b history stream (bayesPredictor p b history stream) ∧
      sequenceRisk p b history stream (bayesPredictor p b history stream) =
        autoregressiveBayes p b history stream := by
  induction stream generalizing history with
  | nil => exact ⟨trivial, rfl⟩
  | cons next rest ih =>
    obtain ⟨ha, hr⟩ := ih (fun v => next v :: history v)
    constructor
    · change (∀ c h a, 0 ≤ lawInContext p next (fun v => (b v, history v)) (c,h) a) ∧
        (∀ c h, ∑ a, lawInContext p next (fun v => (b v, history v)) (c,h) a ≤ 1) ∧ _ ∧ _
      exact ⟨fun c h a => lawInContext_nonneg _ _ _ _ _, fun c h => by
        rw [lawInContext_total]; split <;> norm_num, fun _ _ hp => hp, ha⟩
    · simp only [sequenceRisk, autoregressiveBayes, bayesPredictor]
      rw [hr, conditionalEntropy_eq_risk]

theorem appendHistory_eq {Ω A : Type*} (history : Ω → List A)
    (stream : List (Ω → A)) (ω : Ω) :
    appendHistory history stream ω = (stream.map (fun f => f ω)).reverse ++ history ω := by
  induction stream generalizing history with
  | nil => rfl
  | cons next rest ih =>
    change appendHistory (fun v => next v :: history v) rest ω = _
    rw [ih]
    simp [List.reverse_cons, List.append_assoc]

def eosStream {Ω A : Type*} (n : Nat) (body : Ω → List A) : List (Ω → Option A) :=
  (List.range n).map fun t ω => (body ω)[t]?

theorem eosStream_lossless {Ω A B : Type*} (b : Ω → B) (body : Ω → List A)
    (n : Nat) (bound : ∀ ω, (body ω).length < n) :
    Lossless b body (appendHistory (fun _ => []) (eosStream n body)) := by
  intro u v _
  simp only [appendHistory_eq, List.append_nil, List.reverse_inj, eosStream, List.map_map]
  constructor
  · intro h
    simp [Function.comp_def, h]
  · intro h
    apply List.ext_getElem?
    intro t
    by_cases ht : t < n
    · have hread := congrArg (fun tokens : List (Option A) => tokens[t]?) h
      have hr : (List.range n)[t]? = some t := by
        have ht' : t < (List.range n).length := by simpa using ht
        rw [List.getElem?_eq_getElem ht']
        simp
      simpa [hr, Function.comp_def] using hread
    · rw [List.getElem?_eq_none (by have := bound u; omega),
        List.getElem?_eq_none (by have := bound v; omega)]

-- Each stream is terminated by its first absent token. The remaining
-- positions are deterministic padding. The loss assertion is a sum.
theorem terminated_suffix_bayes [Fintype Ω] [Fintype A] (p : Distribution Ω)
    (b : Ω → B) (body : Ω → List A) (n : Nat) (bound : ∀ ω, (body ω).length < n) :
    (∃ model, admissible p b (fun _ => []) (eosStream n body) model ∧
      sequenceRisk p b (fun _ => []) (eosStream n body) model = conditionalEntropy p body b) ∧
    (∀ model, admissible p b (fun _ => []) (eosStream n body) model →
      conditionalEntropy p body b ≤ sequenceRisk p b (fun _ => []) (eosStream n body) model) := by
  have hterm := conditionalEntropy_invariant p b body _ (eosStream_lossless b body n bound)
  have hz : conditionalEntropy p (fun _ : Ω => ([] : List (Option A))) b = 0 := by
    unfold conditionalEntropy
    apply Finset.sum_eq_zero
    intro ω _
    have he : outcome p (fun v => (b v, ([] : List (Option A)))) ω = outcome p b ω := by
      apply mass_congr
      simp
    by_cases ho : outcome p b ω = 0 <;> simp [conditionalMass, he, ho]
  have hchain : autoregressiveBayes p b (fun _ => []) (eosStream n body) =
      conditionalEntropy p body b := by
    rw [autoregressive_chain, hz, sub_zero]
    exact hterm.symm
  obtain ⟨hvalid, he⟩ := autoregressive_bayes_attained p b (fun _ => []) (eosStream n body)
  exact ⟨⟨_, hvalid, he.trans hchain⟩, fun model h =>
    hchain ▸ autoregressive_bayes_optimal p b (fun _ => []) (eosStream n body) model h⟩

theorem lossless_corpus {Ω B A S I : Type*} (b : Ω → B)
    (x : Ω → I → A) (s : Ω → I → S)
    (h : ∀ i, Lossless b (fun v => x v i) (fun v => s v i)) : Lossless b x s := by
  intro u v hb
  exact ⟨fun hu => funext (fun i => (h i u v hb).mp (congrFun hu i)),
    fun hv => funext (fun i => (h i u v hb).mpr (congrFun hv i))⟩

theorem deterministic_suffix_step [Fintype Ω] (p : Distribution Ω) (b : Ω → B)
    (history : Ω → List A) (eos : A) :
    autoregressiveBayes p b history [fun _ => eos] = 0 := by
  unfold autoregressiveBayes
  rw [conditionalEntropy_eq_risk]
  simp only [conditionalRisk, lawInContext, eq_self_iff_true, and_true, autoregressiveBayes, add_zero]
  apply Finset.sum_eq_zero
  intro ω _
  by_cases h : mass p (fun v => (b v, history v) = (b ω, history ω)) = 0
  · simp [h]
  · simp [div_self h]


def restrict [Fintype Ω] (p : Distribution Ω) (e : Ω → Prop)
    (positive : 0 < mass p e) : Distribution Ω := by
  classical
  refine ⟨fun ω => (if e ω then p.weight ω else 0) / mass p e, ?_, ?_⟩
  · intro ω
    apply div_nonneg _ positive.le
    split
    · exact p.nonnegative ω
    · exact le_rfl
  · simp only [div_eq_mul_inv, ← Finset.sum_mul]
    change mass p e * (mass p e)⁻¹ = 1
    exact mul_inv_cancel₀ positive.ne'

-- For a variable-length stream, the reaching event includes the position
-- of EOS. The conditional risk of that position must be weighted by its
-- reaching probability. A position of mass zero contributes zero.
theorem reached_position_loss [Fintype Ω] (p : Distribution Ω) (e : Ω → Prop)
    (positive : 0 < mass p e) (loss : Ω → ℝ) :
    (∑ ω, @ite ℝ (e ω) (Classical.propDecidable _) (p.weight ω * loss ω) 0) =
      mass p e * (∑ ω, (restrict p e positive).weight ω * loss ω) := by
  classical
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro ω _
  by_cases h : e ω
  · simp only [if_pos h, restrict]
    rw [← mul_assoc, mul_comm (mass p e), div_mul_cancel₀ _ positive.ne']
  · simp [restrict, h]

theorem causal_prefix_loss_eq (target : List A) (predict : List A → A → ℝ) :
    ∀ (t : Nat) (ht : t < target.length) (suffix₁ suffix₂ : List A),
      predict ((target ++ suffix₁).take t) (target.get ⟨t, ht⟩) =
        predict ((target ++ suffix₂).take t) (target.get ⟨t, ht⟩) := by
  intro t ht suffix₁ suffix₂
  rw [List.take_append_of_le_length (Nat.le_of_lt ht),
    List.take_append_of_le_length (Nat.le_of_lt ht)]

end
end RSE.Information
