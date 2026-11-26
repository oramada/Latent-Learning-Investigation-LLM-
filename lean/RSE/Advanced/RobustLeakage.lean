import RSE.Advanced.ChannelOrder
import RSE.SampleComplexity
import RSE.BoundedHistory

namespace RSE.Advanced

open Latent

noncomputable section

theorem joint_tv_policy_contraction [Fintype Ω] (actual ideal : Law Ω) (δ : ℝ)
    (htv : tv actual ideal ≤ δ) (score : Ω → ℝ) (hs : ∀ ω, 0 ≤ score ω ∧ score ω ≤ 1) :
    |expect actual score - expect ideal score| ≤ δ := by
  apply abs_le.mpr
  have hf := (tv_variational actual ideal score hs).trans (add_le_add_left htv _)
  have hr := tv_variational ideal actual score hs
  rw [tv_symmetric ideal actual] at hr
  have hb := hr.trans (add_le_add_left htv _)
  constructor <;> linarith

theorem leaky_dispersed_label_lower_bound [AddCommGroup A] [Fintype A] [DecidableEq A]
    [Fintype T] (actual : Law (Library d A × T)) (priorT : Law T)
    (δ : ℝ) (hd : 0 < d) (k : Nat) (p : T → Policy d A)
    (htv : tv actual (bind priorT (fun t => bind (Information.uniform (Library d A))
      (fun θ => point (θ,t)))) ≤ δ) :
    expect actual (fun u => mean (Fin d) (fun i =>
      bit (u.1 i = (p u.2).predict (run (p u.2).ask u.1 k) i))) ≤ curve d k (chance A) + δ := by
  haveI : Nonempty (Fin d) := ⟨⟨0,hd⟩⟩
  let f : Library d A × T → ℝ := fun u => mean (Fin d) (fun i =>
    bit (u.1 i = (p u.2).predict (run (p u.2).ask u.1 k) i))
  have hb (u) : 0 ≤ f u ∧ f u ≤ 1 := by
    constructor
    · rw [← mean_const (Fin d) 0]; exact mean_mono fun _ => bit_nonneg _
    · rw [← mean_const (Fin d) 1]; exact mean_mono fun _ => bit_le_one _
  have he (g : Library d A → ℝ) :
      expect (Information.uniform (Library d A)) g = mean (Library d A) g := by
    simp only [expect, Information.uniform, ← Finset.mul_sum, mean]
    ring
  have hi : expect (bind priorT (fun t => bind (Information.uniform (Library d A))
      (fun θ => point (θ,t)))) f ≤ curve d k (chance A) := by
    rw [← expect_const priorT (curve d k (chance A))]
    simp only [expect_bind, expect_point, he]
    exact expect_mono _ fun t => dispersed_label_upper hd (p t) k
  exact (tv_variational _ _ f hb).trans (add_le_add hi htv)

theorem leaky_label_threshold (hd : 0 < d) {c a δ : ℝ} (hc : c < 1) (k : Nat)
    (h : a ≤ curve d k c + δ) : labelThreshold d c (a-δ) ≤ k :=
  (labelThreshold_iff hd hc k).mpr (by linarith)

theorem tv_triangle [Fintype A] (p q r : Law A) : tv p r ≤ tv p q + tv q r := by
  obtain ⟨f,hf,hs⟩ := tv_variational_attained p r
  have h₁ := tv_variational p q f hf
  have h₂ := tv_variational q r f hf
  linarith

theorem tv_bind_perturbation [Fintype T] [Fintype U] (p : Law T) (K L : T → Law U)
    (δ : ℝ) (h : ∀ t, tv (K t) (L t) ≤ δ) : tv (bind p K) (bind p L) ≤ δ := by
  obtain ⟨f,hf,hs⟩ := tv_variational_attained (bind p K) (bind p L)
  rw [expect_bind,expect_bind] at hs
  have hl : expect p (fun t => expect (K t) f) ≤ expect p (fun t => expect (L t) f + δ) :=
    expect_mono _ fun t => (tv_variational (K t) (L t) f hf).trans (add_le_add_left (h t) _)
  rw [expect_add,expect_const] at hl
  linarith

def iterateChannel [Fintype T] (K : Nat → T → Law T) (p : Law T) : Nat → Law T
  | 0 => p
  | n+1 => bind (iterateChannel K p n) (K n)

theorem adaptive_channel_hybrid_bound [Fintype T]
    (p : Law T) (K L : Nat → T → Law T) (δ : ℝ)
    (h : ∀ n t, tv (K n t) (L n t) ≤ δ) (n : Nat) :
    tv (iterateChannel K p n) (iterateChannel L p n) ≤ n*δ := by
  induction n with
  | zero => simp [iterateChannel,tv]
  | succ n ih =>
    simp only [iterateChannel]
    calc
      _ ≤ tv (bind (iterateChannel K p n) (K n)) (bind (iterateChannel L p n) (K n)) +
          tv (bind (iterateChannel L p n) (K n)) (bind (iterateChannel L p n) (L n)) :=
        tv_triangle _ _ _
      _ ≤ n*δ+δ := add_le_add ((tv_kernel_contraction _ _ _).trans ih)
        (tv_bind_perturbation _ _ _ δ (h n))
      _ = _ := by push_cast; ring

end
end RSE.Advanced
