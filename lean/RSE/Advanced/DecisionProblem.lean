import RSE.Information
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Sum

open scoped BigOperators

namespace RSE.Advanced

open Information

noncomputable section

abbrev Law := Distribution

def expect [Fintype A] (p : Law A) (f : A → ℝ) : ℝ :=
  ∑ a, p.weight a * f a

theorem expect_const [Fintype A] (p : Law A) (c : ℝ) :
    expect p (fun _ => c) = c := by
  rw [expect, ← Finset.sum_mul, p.total, one_mul]

theorem expect_mono [Fintype A] (p : Law A) {f g : A → ℝ}
    (h : ∀ a, f a ≤ g a) : expect p f ≤ expect p g :=
  Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (h a) (p.nonnegative a)

theorem expect_add [Fintype A] (p : Law A) (f g : A → ℝ) :
    expect p (fun a => f a + g a) = expect p f + expect p g := by
  simp only [expect, mul_add, Finset.sum_add_distrib]

theorem expect_comm [Fintype A] [Fintype B] (p : Law A) (q : Law B) (f : A → B → ℝ) :
    expect p (fun a => expect q (f a)) = expect q (fun b => expect p (fun a => f a b)) := by
  simp only [expect, Finset.mul_sum]
  rw [Finset.sum_comm]
  simp only [mul_left_comm]

def point [Fintype A] (a : A) : Law A := by
  classical
  exact ⟨fun x => bit (x = a), fun x => bit_nonneg _, by simp [bit]⟩

@[simp] theorem expect_point [Fintype A] (a : A) (f : A → ℝ) :
    expect (point a) f = f a := by
  classical
  simp [expect, point, bit, ite_mul]

def bind [Fintype A] [Fintype B] (p : Law A) (K : A → Law B) : Law B :=
  ⟨fun b => expect p (fun a => (K a).weight b),
   fun b => Finset.sum_nonneg fun a _ => mul_nonneg (p.nonnegative a) ((K a).nonnegative b),
   by
     simp only [expect]
     rw [Finset.sum_comm]
     simp only [← Finset.mul_sum, Distribution.total, mul_one]
     ⟩

@[simp] theorem expect_bind [Fintype A] [Fintype B] (p : Law A) (K : A → Law B) (f : B → ℝ) :
    expect (bind p K) f = expect p (fun a => expect (K a) f) := by
  simp only [expect, bind, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  simp only [mul_assoc]

def condition [Fintype A] [Fintype T] (prior : Law A) (C : A → Law T) (t : T)
    (positive : 0 < expect prior (fun a => (C a).weight t)) : Law A :=
  ⟨fun a => prior.weight a * (C a).weight t / expect prior (fun a => (C a).weight t),
   fun a => div_nonneg (mul_nonneg (prior.nonnegative a) ((C a).nonnegative t)) positive.le,
   by
     simp only [div_eq_mul_inv, ← Finset.sum_mul]
     exact mul_inv_cancel₀ positive.ne'⟩

structure Problem (Θ Task Query Answer Action : Type*) [Fintype Query] where
  test : Task → Law Query
  target : Θ → Task → Query → Answer
  oracle : Θ → Task → Action → Answer

-- A leaf terminates the label phase. Each internal node chooses an action
-- before branching on its exact oracle answer.
universe u

def Strategy (Query Answer Action : Type u) : Nat → Type u
  | 0 => Query → Answer
  | n+1 => (Query → Answer) ⊕ (Action × (Answer → Strategy Query Answer Action n))

instance strategyFintype [Fintype Q] [Fintype A] [Fintype O] (k : Nat) :
    Fintype (Strategy Q A O k) := by
  classical
  induction k with
  | zero => exact inferInstanceAs (Fintype (Q → A))
  | succ k ih =>
    letI := ih
    exact inferInstanceAs (Fintype ((Q → A) ⊕ (O × (A → Strategy Q A O k))))

def stop {A : Type u} [Nonempty A] (Q O : Type u) (k : Nat) : Strategy Q A O k :=
  match k with
  | 0 => fun _ => Classical.choice ‹Nonempty A›
  | _+1 => Sum.inl (fun _ => Classical.choice ‹Nonempty A›)

def predict (oracle : O → A) : {k : Nat} → Strategy Q A O k → Q → A
  | 0, p => p
  | _+1, Sum.inl g => g
  | _+1, Sum.inr (o, next) => predict oracle (next (oracle o))

def increase : {k : Nat} → Strategy Q A O k → Strategy Q A O (k+1)
  | 0, s => Sum.inl s
  | _+1, Sum.inl g => Sum.inl g
  | _+1, Sum.inr (o, next) => Sum.inr (o, fun a => increase (next a))

theorem predict_increase (oracle : O → A) (k : Nat) (s : Strategy Q A O k) :
    predict oracle (increase s) = predict oracle s := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change (Q → A) ⊕ (O × (A → Strategy Q A O k)) at s
    rcases s with g | ⟨o, next⟩
    · rfl
    · exact ih _

def reward [Fintype Q] (p : Problem Θ U Q A O) (θ : Θ) (u : U)
    {k : Nat} (s : Strategy Q A O k) : ℝ := by
  classical
  exact expect (p.test u) fun j => bit (predict (p.oracle θ u) s j = p.target θ u j)

theorem reward_bounds [Fintype Q] (p : Problem Θ U Q A O) (θ : Θ) (u : U)
    {k : Nat} (s : Strategy Q A O k) : 0 ≤ reward p θ u s ∧ reward p θ u s ≤ 1 := by
  classical
  unfold reward
  exact ⟨(expect_const (p.test u) 0).symm.le.trans (expect_mono _ fun _ => bit_nonneg _),
    (expect_mono _ fun _ => bit_le_one _).trans_eq (expect_const _ _)⟩

theorem exists_maximizer {A : Type*} [Fintype A] [Nonempty A] (f : A → ℝ) :
    ∃ a, ∀ b, f b ≤ f a := by
  classical
  obtain ⟨a, _, ha⟩ := Finset.exists_max_image Finset.univ f Finset.univ_nonempty
  exact ⟨a, fun b => ha b (Finset.mem_univ b)⟩

def best {A : Type*} [Fintype A] [Nonempty A] (f : A → ℝ) : A :=
  Classical.choose (exists_maximizer f)

theorem best_ge {A : Type*} [Fintype A] [Nonempty A] (f : A → ℝ) (a : A) :
    f a ≤ f (best f) := Classical.choose_spec (exists_maximizer f) a

theorem best_mono {A : Type*} [Fintype A] [Nonempty A] {f g : A → ℝ}
    (h : ∀ a, f a ≤ g a) : f (best f) ≤ g (best g) :=
  (h (best f)).trans (best_ge g _)

section Experiment

variable [Fintype Θ] [Fintype T] [Fintype Q] [Fintype A] [Fintype O] [Nonempty A]

def score (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T)
    (u : U) {k : Nat} (s : T → Strategy Q A O k) : ℝ :=
  expect prior fun θ => expect (C θ) fun t => reward p θ u (s t)

def bestPolicy (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T)
    (u : U) (k : Nat) (t : T) : Strategy Q A O k :=
  letI : Nonempty (Strategy Q A O k) := ⟨stop Q O k⟩
  best fun s => ∑ θ, prior.weight θ * (C θ).weight t * reward p θ u s

def bayes (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T) (u : U) (k : Nat) : ℝ :=
  score p prior C u (bestPolicy p prior C u k)

omit [Fintype A] [Fintype O] [Nonempty A] in
theorem score_by_transcript (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T)
    (u : U) {k : Nat} (s : T → Strategy Q A O k) :
    score p prior C u s =
      ∑ t, ∑ θ, prior.weight θ * (C θ).weight t * reward p θ u (s t) := by
  simp only [score, expect, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

theorem bayes_accuracy_finite (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T)
    (u : U) {k : Nat} (s : T → Strategy Q A O k) : score p prior C u s ≤ bayes p prior C u k := by
  classical
  letI : Nonempty (Strategy Q A O k) := ⟨stop Q O k⟩
  rw [bayes, score_by_transcript, score_by_transcript]
  apply Finset.sum_le_sum
  intro t _
  unfold bestPolicy
  exact best_ge (fun s => ∑ θ, prior.weight θ * (C θ).weight t * reward p θ u s) (s t)

theorem bayes_policy_exists (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T)
    (u : U) (k : Nat) : ∃ s : T → Strategy Q A O k, score p prior C u s = bayes p prior C u k :=
  ⟨bestPolicy p prior C u k, rfl⟩

theorem randomization_cannot_improve_bayes_accuracy [Fintype Seed]
    (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T) (seed : Law Seed)
    (u : U) {k : Nat} (s : Seed → T → Strategy Q A O k) :
    expect seed (fun r => score p prior C u (s r)) ≤ bayes p prior C u k := by
  rw [← expect_const seed (bayes p prior C u k)]
  exact expect_mono _ fun r => bayes_accuracy_finite p prior C u (s r)

theorem accuracy_monotone_labels (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T)
    (u : U) : Monotone (bayes p prior C u) := by
  apply monotone_nat_of_le_succ
  intro k
  have h := bayes_accuracy_finite p prior C u
    (fun t => increase (bestPolicy p prior C u k t))
  have he : score p prior C u (fun t => increase (bestPolicy p prior C u k t)) =
      bayes p prior C u k := by
    unfold score bayes
    simp only [score, reward]
    congr 1
    funext θ
    congr 1
    funext t
    rw [predict_increase (p.oracle θ u) k]
  rw [he] at h
  exact h

theorem bayes_nonneg (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T)
    (u : U) (k : Nat) : 0 ≤ bayes p prior C u k := by
  unfold bayes score
  rw [← expect_const prior 0]
  apply expect_mono
  intro θ
  rw [← expect_const (C θ) 0]
  exact expect_mono _ fun t => (reward_bounds p θ u _).1

end Experiment

-- None means the accuracy target is unreachable at any finite budget.
def labelComplexity (curve : Nat → ℝ) (a : ℝ) : Option Nat := by
  classical
  exact if h : ∃ k, a ≤ curve k then some (Nat.find h) else none

def reaches (x : Option Nat) (k : Nat) : Prop := ∃ m, x = some m ∧ m ≤ k

theorem label_complexity_threshold_iff (curve : Nat → ℝ) (hc : Monotone curve)
    (a : ℝ) (k : Nat) : reaches (labelComplexity curve a) k ↔ a ≤ curve k := by
  classical
  unfold labelComplexity
  split
  · rename_i h
    constructor
    · rintro ⟨m, hm, hk⟩
      obtain rfl := Option.some.inj hm
      exact (Nat.find_spec h).trans (hc hk)
    · intro ha
      exact ⟨Nat.find h, rfl, Nat.find_min' h ha⟩
  · rename_i h
    simp [reaches, show ¬ a ≤ curve k from fun hk => h ⟨k, hk⟩]

theorem label_complexity_at_baseline (curve : Nat → ℝ) (hc : Monotone curve)
    (a : ℝ) (h : a ≤ curve 0) : labelComplexity curve a = some 0 := by
  obtain ⟨m, hm, hz⟩ := (label_complexity_threshold_iff curve hc a 0).mpr h
  simpa [Nat.eq_zero_of_le_zero hz] using hm

theorem probability_of_translation [Fintype Ω] [Nonempty Ω]
    [AddGroup A] [Fintype A] [DecidableEq A]
    (f : Ω → A) (shift : A → Ω ≃ Ω)
    (hs : ∀ a ω, f (shift a ω) = f ω + a) (y : A) :
    probability Ω (fun ω => f ω = y) = 1 / Fintype.card A := by
  let g : Ω → ℝ := fun ω => bit (f ω = y)
  change mean Ω g = _
  calc
    _ = mean A (fun a => mean Ω (fun ω => g (shift a ω))) := by
      simp_rw [fun a => mean_equiv (shift a) g]
      exact (mean_const _ _).symm
    _ = mean Ω (fun ω => mean A (fun a => g (shift a ω))) := mean_comm _
    _ = _ := by
      have h (ω : Ω) : mean A (fun a => g (shift a ω)) = 1 / Fintype.card A := by
        simp only [g,hs]
        exact (mean_equiv (Equiv.addLeft (f ω)) (fun a => bit (a = y))).trans
          (probability_eq_single y)
      simp_rw [h]
      exact mean_const _ _

end
end RSE.Advanced
