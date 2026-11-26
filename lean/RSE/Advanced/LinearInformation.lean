import RSE.Advanced.LinearChannels
import RSE.Advanced.ObservationInformation

open scoped BigOperators
open Module

namespace RSE.Advanced

noncomputable section

universe uF uE uV uX

/-- Along each branch, the next pair of matrices is a function of the previously
observed responses. A public random seed can select the tree before the scan. -/
inductive MaskedLinearProtocol (F : Type uF) (E : Type uE) (V : Type uV) (X : Type uX)
    [Field F] [AddCommGroup E] [Module F E] [AddCommGroup V] [Module F V]
    [AddCommGroup X] [Module F X] : Nat → Type (max uF uE uV uX) where
  | done : MaskedLinearProtocol F E V X 0
  | measure (A : E →ₗ[F] V) (B : X →ₗ[F] V) (next : V → MaskedLinearProtocol F E V X n) :
      MaskedLinearProtocol F E V X (n+1)

variable {F E V X P : Type*} [Field F] [AddCommGroup E] [Module F E]
variable [AddCommGroup V] [Module F V] [AddCommGroup X] [Module F X]

namespace MaskedLinearProtocol

def run (θ : E) : {n : Nat} → MaskedLinearProtocol F E V X n → (Fin n → X) → (Fin n → V)
  | 0, .done, _ => Fin.elim0
  | _+1, .measure A B next, mask =>
    let y := maskedLinear A B θ (mask 0)
    Fin.cons y (run θ (next y) (Fin.tail mask))

def pathMaps : {n : Nat} → MaskedLinearProtocol F E V X n → (Fin n → V) →
      Fin n → (E →ₗ[F] V) × (X →ₗ[F] V)
  | 0, .done, _ => Fin.elim0
  | _+1, .measure A B next, t =>
    Fin.cons (A,B) (pathMaps (next (t 0)) (Fin.tail t))

/-- Stack the noiseless quotient measurements along the observed path. -/
def stack (policy : MaskedLinearProtocol F E V X n) (t : Fin n → V) :
    E →ₗ[F] ((i : Fin n) → V ⧸ LinearMap.range (policy.pathMaps t i).2) :=
  LinearMap.pi fun i => quotientChannel (policy.pathMaps t i).1 (policy.pathMaps t i).2

def pathKernel : {n : Nat} → MaskedLinearProtocol F E V X n → (Fin n → V) → Submodule F E
  | 0, .done, _ => ⊤
  | _+1, .measure A B next, t =>
    LinearMap.ker (quotientChannel A B) ⊓ pathKernel (next (t 0)) (Fin.tail t)

theorem stack_ker (policy : MaskedLinearProtocol F E V X n) (t : Fin n → V) :
    LinearMap.ker (policy.stack t) = policy.pathKernel t := by
  induction n with
  | zero =>
    cases policy
    ext θ
    simp only [LinearMap.mem_ker,pathKernel,Submodule.mem_top,iff_true]
    exact funext (fun i => Fin.elim0 i)
  | succ n ih =>
    cases policy with
    | measure A B next =>
      ext θ
      rw [pathKernel, Submodule.mem_inf, ← ih (next (t 0)) (Fin.tail t)]
      simp only [LinearMap.mem_ker, funext_iff, stack, LinearMap.pi_apply, Pi.zero_apply,
        Fin.forall_fin_succ,pathMaps,Fin.cons_zero,Fin.cons_succ]
      rfl

def rank (policy : MaskedLinearProtocol F E V X n) (t : Fin n → V) : Nat :=
  finrank F (LinearMap.range (policy.stack t))

theorem rank_add_kernel [Module.Finite F E]
    (policy : MaskedLinearProtocol F E V X n) (t : Fin n → V) :
    policy.rank t + finrank F (policy.pathKernel t) = finrank F E := by
  rw [rank,← stack_ker]
  exact LinearMap.finrank_range_add_finrank_ker _

private theorem observation_probability [Fintype X]
    (A : E →ₗ[F] V) (B : X →ₗ[F] V) (θ base : E) (x : X) :
    eventProbability X (fun ξ => maskedLinear A B θ ξ = maskedLinear A B base x) =
      @ite ℝ (θ-base ∈ LinearMap.ker (quotientChannel A B)) (Classical.propDecidable _)
        (eventProbability X (fun ξ => maskedLinear A B base ξ = maskedLinear A B base x)) 0 := by
  classical
  have he : θ-base ∈ LinearMap.ker (quotientChannel A B) ↔
      quotientChannel A B θ = quotientChannel A B base := by
    rw [LinearMap.mem_ker,map_sub,sub_eq_zero]
  by_cases h : θ-base ∈ LinearMap.ker (quotientChannel A B)
  · rw [if_pos h]
    simpa only [event_probability_eq] using quotient_equal_likelihood A B θ base (he.mp h) (maskedLinear A B base x)
  · rw [if_neg h]
    unfold eventProbability probability
    trans mean X (fun _ => 0)
    · apply mean_congr
      intro y
      refine if_neg fun hy => h (he.mpr ?_)
      change maskedLinear A B θ y = maskedLinear A B base x at hy
      have hz (w : X) : maskedLinear A B θ w = maskedLinear A B base (x+(w-y)) := by
        have hy' : A θ + B y = A base + B x := hy
        unfold maskedLinear
        rw [map_add,map_sub,← add_assoc,← hy']
        abel
      exact (quotient_observation_sufficient A B θ base).mpr (fun w => ⟨_,hz w⟩)
    · exact mean_const _ _

private theorem head_probability [Fintype X] (A : E →ₗ[F] V) (B : X →ₗ[F] V)
    (next : V → MaskedLinearProtocol F E V X n) (θ : E) (t : Fin (n+1) → V) :
    eventProbability (Fin (n+1) → X) (fun x => run θ (.measure A B next) x = t) =
      (eventProbability X (fun x => maskedLinear A B θ x = t 0)) *
      (eventProbability (Fin n → X) (fun xs => run θ (next (t 0)) xs = Fin.tail t)) := by
  classical
  unfold eventProbability probability
  rw [mean_fin_succ]
  have hs (x : X) (xs : Fin n → X) :
      @bit (run θ (.measure A B next) (Fin.cons x xs) = t) (Classical.propDecidable _) =
        @bit (maskedLinear A B θ x = t 0) (Classical.propDecidable _) *
        @bit (run θ (next (t 0)) xs = Fin.tail t) (Classical.propDecidable _) := by
    have he : run θ (.measure A B next) (Fin.cons x xs) = t ↔
        maskedLinear A B θ x = t 0 ∧ run θ (next (t 0)) xs = Fin.tail t := by
      rw [run]
      simp only [Fin.cons_zero,Fin.tail_cons]
      conv_lhs => rhs; rw [← Fin.cons_self_tail t]
      rw [Fin.cons_inj]
      exact and_congr_right fun h => by rw [h]
    by_cases h : maskedLinear A B θ x = t 0 <;>
      by_cases h' : run θ (next (t 0)) xs = Fin.tail t <;> simp [bit,he,h,h']
  simp_rw [hs,mean_const_mul]
  exact mean_mul_const _ _

/-- The full adaptive transcript has the same likelihood for every compatible
world, and zero likelihood off its affine constraint. -/
theorem transcript_likelihood [Fintype X] (policy : MaskedLinearProtocol F E V X n)
    (θ base : E) (x : Fin n → X) :
    let t := run base policy x
    eventProbability (Fin n → X) (fun y => run θ policy y = t) =
      @ite ℝ (θ-base ∈ policy.pathKernel t) (Classical.propDecidable _)
        (eventProbability (Fin n → X) (fun y => run base policy y = t)) 0 := by
  classical
  induction n with
  | zero =>
    cases policy
    simp [pathKernel,run]
  | succ n ih =>
    cases policy with
    | measure A B next =>
      dsimp only
      rw [head_probability,head_probability]
      simp only [run,Fin.cons_zero,Fin.tail_cons,pathKernel,Submodule.mem_inf]
      have htail := ih (next (maskedLinear A B base (x 0))) (Fin.tail x)
      dsimp only at htail
      rw [observation_probability,htail]
      by_cases h : θ-base ∈ LinearMap.ker (quotientChannel A B) <;>
        by_cases h' : θ-base ∈ (next (maskedLinear A B base (x 0))).pathKernel
          (run base (next (maskedLinear A B base (x 0))) (Fin.tail x)) <;>
        simp [h,h']

private theorem compatible_count [Fintype E] [Fintype F] [Module.Finite F E]
    (K : Submodule F E) (base : E) :
    (compatibleWorlds (fun θ => θ-base ∈ K)).card = Fintype.card F ^ finrank F K := by
  classical
  letI : Fintype K := Fintype.ofFinite _
  let e : {θ : E // θ-base ∈ K} ≃ K :=
    { toFun := fun θ => ⟨θ.val-base,θ.property⟩
      invFun := fun δ => ⟨δ.val+base,by simp [δ.property]⟩
      left_inv := fun θ => Subtype.ext (sub_add_cancel _ _)
      right_inv := fun δ => Subtype.ext (add_sub_cancel_right _ _) }
  rw [compatible_worlds_card,Nat.card_congr e,Nat.card_eq_fintype_card,
    Module.card_eq_pow_finrank (K := F) (V := K)]

end MaskedLinearProtocol

def linearJoint [Fintype E] [Fintype X] [Fintype V] [Fintype P] (seed : Law P)
    (protocol : P → MaskedLinearProtocol F E V X n) : Law (E × (P × (Fin n → V))) :=
  observationJoint seed (fun p θ => (protocol p).run θ)

theorem adaptive_linear_uniform_posterior [Fintype E] [Fintype F] [Fintype X] [Fintype V]
    [Fintype P] [Module.Finite F E] (seed : Law P) (protocol : P → MaskedLinearProtocol F E V X n)
    (p : P) (hp : 0 < seed.weight p) (base θ : E) (mask : Fin n → X) :
    let t := (protocol p).run base mask
    jointPosterior (linearJoint seed protocol) (p,t) θ =
      @ite ℝ ((protocol p).stack t θ = (protocol p).stack t base) (Classical.propDecidable _)
        (1 / (Fintype.card F : ℝ)^(finrank F E - (protocol p).rank t)) 0 := by
  classical
  dsimp only
  let t := (protocol p).run base mask
  let K := (protocol p).pathKernel t
  have he : θ-base ∈ K ↔ (protocol p).stack t θ = (protocol p).stack t base := by
    rw [show K = LinearMap.ker ((protocol p).stack t) from ((protocol p).stack_ker t).symm,
      LinearMap.mem_ker,map_sub,sub_eq_zero]
  have hb : base-base ∈ K := by simp
  have hk := (protocol p).rank_add_kernel t
  have hc : finrank F K = finrank F E - (protocol p).rank t := by
    change (protocol p).rank t + finrank F K = _ at hk
    omega
  unfold linearJoint
  rw [observation_posterior_uniform_fiber seed (fun p θ => (protocol p).run θ) p hp base θ mask
    (fun w => w-base ∈ K) hb (fun w => (protocol p).transcript_likelihood w base mask),
    MaskedLinearProtocol.compatible_count,Nat.cast_pow,hc]
  by_cases hz : θ-base ∈ K
  · rw [if_pos hz,if_pos (he.mp hz)]
  · rw [if_neg hz,if_neg (fun h => hz (he.mpr h))]

theorem linear_transcript_support_cardinality [Fintype E] [Fintype F] [Module.Finite F E]
    (protocol : MaskedLinearProtocol F E V X n) (t : Fin n → V) (base : E) :
    (compatibleWorlds (fun θ => protocol.stack t θ = protocol.stack t base)).card =
      Fintype.card F ^ (finrank F E - protocol.rank t) := by
  classical
  letI : Fintype (LinearMap.ker (protocol.stack t)) := Fintype.ofFinite _
  letI : Fintype {θ : E // protocol.stack t θ = protocol.stack t base} := Fintype.ofFinite _
  rw [compatible_worlds_card,Nat.card_eq_fintype_card,affine_support_cardinality]
  rfl

theorem linear_posterior_entropy [Fintype E] [Fintype F] [Fintype X] [Fintype V]
    [Fintype P] [Module.Finite F E] (seed : Law P) (protocol : P → MaskedLinearProtocol F E V X n)
    (p : P) (hp : 0 < seed.weight p) (base : E) (mask : Fin n → X) :
    let t := (protocol p).run base mask
    transcriptPosteriorEntropy (linearJoint seed protocol) (p,t) =
      ((finrank F E - (protocol p).rank t : Nat) : ℝ) * Real.log (Fintype.card F) := by
  classical
  dsimp only
  let t := (protocol p).run base mask
  let S := compatibleWorlds (fun θ => (protocol p).stack t θ = (protocol p).stack t base)
  have hS : S.Nonempty := ⟨base,(mem_compatibleWorlds _ _).mpr rfl⟩
  rw [transcript_posterior_entropy_of_flat _ _ S hS]
  · simp [S,linear_transcript_support_cardinality,Nat.cast_pow,Real.log_pow,t]
  · intro y
    rw [adaptive_linear_uniform_posterior seed protocol p hp base y mask]
    have hs : S.card = Fintype.card F ^ (finrank F E - (protocol p).rank t) :=
      linear_transcript_support_cardinality (protocol p) t base
    have hm : y ∈ S ↔ (protocol p).stack t y = (protocol p).stack t base :=
      mem_compatibleWorlds _ _
    by_cases he : (protocol p).stack t y = (protocol p).stack t base
    · rw [if_pos he,if_pos (hm.mpr he),hs,Nat.cast_pow]
    · rw [if_neg he,if_neg (fun hz => he (hm.mp hz))]

/-- Mutual information of an adaptive masked linear experiment is the expected
rank of the stacked quotient measurements along its actual transcript. -/
theorem linear_information_rank_law [Fintype E] [Fintype F] [Fintype X] [Fintype V]
    [Fintype P] [Module.Finite F E] (seed : Law P)
    (protocol : P → MaskedLinearProtocol F E V X n) :
    fullTranscriptMI (linearJoint seed protocol) =
      expect (rightMarginal (linearJoint seed protocol)) (fun t => ((protocol t.1).rank t.2 : ℝ)) *
        Real.log (Fintype.card F) := by
  classical
  let observe := fun p θ => (protocol p).run θ
  let J := linearJoint seed protocol
  let rank (t : P × (Fin n → V)) := (protocol t.1).rank t.2
  let count (t : P × (Fin n → V)) := Fintype.card F ^ (finrank F E - rank t)
  have hflat (θ : E) (t : P × (Fin n → V)) (hs : 0 < J.weight (θ,t)) :
      0 < count t ∧ jointPosterior J t θ = 1 / (count t : ℝ) := by
    rcases t with ⟨p,t⟩
    obtain ⟨hp,x,rfl⟩ := observation_joint_supported seed observe hs
    refine ⟨pow_pos Fintype.card_pos _,?_⟩
    rw [show J = linearJoint seed protocol from rfl,
      adaptive_linear_uniform_posterior seed protocol p hp θ θ x,if_pos rfl]
    simp [count,rank,Nat.cast_pow,observe]
  have hc : leftMarginal J = Information.uniform E := observation_left_uniform seed observe
  rw [show linearJoint seed protocol = J from rfl, uniform_posterior_information J hc count hflat,
    Module.card_eq_pow_finrank (K := F) (V := E), Nat.cast_pow, Real.log_pow]
  rw [← expect_const (rightMarginal J) ((finrank F E : ℝ) * Real.log (Fintype.card F))]
  unfold expect
  rw [← Finset.sum_sub_distrib,Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro t _
  have hk := (protocol t.1).rank_add_kernel t.2
  have hle : rank t ≤ finrank F E := by
    change (protocol t.1).rank t.2 ≤ _
    omega
  simp [count,Nat.cast_pow,Real.log_pow,Nat.cast_sub hle]
  ring

end
end RSE.Advanced
