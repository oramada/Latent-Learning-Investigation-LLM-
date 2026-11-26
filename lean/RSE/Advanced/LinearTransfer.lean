import RSE.Advanced.LinearChannels
import Mathlib.LinearAlgebra.Dual.Lemmas
import RSE.Advanced.AdaptiveOracle

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

variable {F E V Y : Type*} [Field F]
variable [AddCommGroup E] [Module F E] [AddCommGroup V] [Module F V]
variable [AddCommGroup Y] [Module F Y]

def remainingQuery (H : E →ₗ[F] V) (L : E →ₗ[F] Y) : LinearMap.ker H →ₗ[F] Y :=
  L.comp (LinearMap.ker H).subtype

theorem linear_query_determined_iff_mem_rowspan (H : E →ₗ[F] V) (l : E →ₗ[F] F) (base : E) :
    (∀ θ, H θ = H base → l θ = l base) ↔ LinearMap.ker H ≤ LinearMap.ker l := by
  constructor
  · intro h δ hd
    have he : H (δ+base) = H base := by rw [map_add, LinearMap.mem_ker.mp hd, zero_add]
    have hl := h _ he
    rw [map_add] at hl
    exact LinearMap.mem_ker.mpr (add_right_cancel (hl.trans (zero_add _).symm))
  · intro h θ ht
    have hk : θ-base ∈ LinearMap.ker H := by rw [LinearMap.mem_ker,map_sub,ht,sub_self]
    have hl := LinearMap.mem_ker.mp (h hk)
    rwa [map_sub, sub_eq_zero] at hl

theorem nonzero_linear_functional_surjective {X : Type*} [AddCommGroup X] [Module F X]
    (l : X →ₗ[F] F) (h : l ≠ 0) : Function.Surjective l := by
  have hx : ∃ x, l x ≠ 0 := by
    by_contra! hn
    exact h (LinearMap.ext hn)
  obtain ⟨x,hx⟩ := hx
  intro y
  exact ⟨(y/l x) • x, by simp [map_smul, smul_eq_mul, div_mul_cancel₀ _ hx]⟩

def knownFunctionals (H : E →ₗ[F] V) : Submodule F (Module.Dual F E) :=
  (LinearMap.ker H).dualAnnihilator

theorem linear_query_determined_iff_known (H : E →ₗ[F] V) (l : E →ₗ[F] F) (base : E) :
    (∀ θ, H θ = H base → l θ = l base) ↔ l ∈ knownFunctionals H := by
  rw [linear_query_determined_iff_mem_rowspan, knownFunctionals, Submodule.mem_dualAnnihilator]
  exact ⟨fun h δ hδ => LinearMap.mem_ker.mp (h hδ),
    fun h δ hδ => LinearMap.mem_ker.mpr (h δ hδ)⟩

theorem linear_query_bayes_accuracy [Fintype F] [DecidableEq F]
    (H : E →ₗ[F] V) (l : E →ₗ[F] F) (base : E) [Fintype (LinearMap.ker H)] (y : F) :
    probability (LinearMap.ker H) (fun δ => l (base+δ.val) = y) =
      @ite ℝ (l ∈ knownFunctionals H) (Classical.propDecidable _) (bit (l base = y))
        (1 / Fintype.card F) := by
  classical
  by_cases hk : l ∈ knownFunctionals H
  · rw [if_pos hk]
    unfold probability
    have he (δ : LinearMap.ker H) : l (base+δ.val) = l base := by
      have hh := (Submodule.mem_dualAnnihilator l).mp hk δ.val δ.property
      rw [map_add, hh, add_zero]
    simp_rw [he]
    exact mean_const _ _
  · rw [if_neg hk]
    let f := remainingQuery H l
    have hf : f ≠ 0 := by
      intro h
      apply hk
      apply (Submodule.mem_dualAnnihilator l).mpr
      intro δ hd
      exact DFunLike.congr_fun h (⟨δ,hd⟩ : LinearMap.ker H)
    let shift (a : F) : LinearMap.ker H ≃ LinearMap.ker H :=
      Equiv.addRight (Classical.choose (nonzero_linear_functional_surjective f hf a))
    have hshift (a : F) (δ : LinearMap.ker H) :
        l (base+(shift a δ).val) = l (base+δ.val)+a := by
      have ha := Classical.choose_spec (nonzero_linear_functional_surjective f hf a)
      change l ((Classical.choose (nonzero_linear_functional_surjective f hf a) : LinearMap.ker H).val) = a at ha
      change l (base+(δ.val+(Classical.choose
        (nonzero_linear_functional_surjective f hf a) : LinearMap.ker H).val)) = _
      rw [← add_assoc, map_add, ha]
    exact probability_of_translation _ shift hshift y

-- Exact success under the uniform law on a supported finite affine fiber
-- is a reciprocal image cardinality, also for a joint vector response.
theorem joint_linear_query_bayes_accuracy [Fintype F] [Fintype E]
    [Fintype Y] [DecidableEq Y] [Module.Finite F E]
    (H : E →ₗ[F] V) (L : E →ₗ[F] Y) (base : E)
    [Fintype (LinearMap.ker H)]
    [Fintype (LinearMap.range (remainingQuery H L))] :
    let acc := fun guess =>
      probability (LinearMap.ker H) (fun δ => L (base + δ.val) = guess)
    (∀ guess, acc guess ≤
      1 / (Fintype.card F : ℝ) ^ Module.finrank F (LinearMap.range (remainingQuery H L))) ∧
    acc (L base) =
      1 / (Fintype.card F : ℝ) ^ Module.finrank F (LinearMap.range (remainingQuery H L)) := by
  classical
  let f := remainingQuery H L
  have hsame (x : LinearMap.ker H) :
      probability (LinearMap.ker H) (fun δ => L (base+δ.val) = L (base+x.val)) =
        probability (LinearMap.ker H) (fun δ => L (base+δ.val) = L base) := by
    simpa [maskedLinear, remainingQuery, f] using masked_linear_coset_uniform L f base x 0
  have hf (y : LinearMap.range f) :
      probability (LinearMap.ker H) (fun x => f x = y.val) =
        probability (LinearMap.ker H) (fun x => L (base+x.val) = L base) := by
    obtain ⟨x, hx⟩ := y.property
    rw [← hx, ← hsame x]
    apply mean_congr
    intro δ
    apply bit_congr
    simp [f, remainingQuery, map_add]
  have htotal : (∑ y : LinearMap.range f,
      probability (LinearMap.ker H) (fun x => f x = y.val)) = 1 := by
    unfold probability
    rw [← mean_sum]
    trans mean (LinearMap.ker H) (fun _ => 1)
    · apply mean_congr
      intro x
      have he (y : LinearMap.range f) : bit (f x = y.val) =
          bit ((⟨f x, x, rfl⟩ : LinearMap.range f) = y) := by
        apply bit_congr
        constructor
        · intro h
          apply Subtype.ext
          exact h
        · intro h
          exact congrArg (fun u : LinearMap.range f => u.val) h
      simp_rw [he]
      simp [bit]
    · exact mean_const _ _
  simp_rw [hf] at htotal
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at htotal
  have hcard := card_pos_real (LinearMap.range f)
  have hz : probability (LinearMap.ker H) (fun δ => L (base+δ.val) = L base) =
      1 / (Fintype.card (LinearMap.range f) : ℝ) := by
    apply (eq_div_iff hcard.ne').mpr
    exact (mul_comm _ _).trans htotal
  have hpow : (Fintype.card (LinearMap.range f) : ℝ) =
      (Fintype.card F : ℝ) ^ Module.finrank F (LinearMap.range f) := by
    exact_mod_cast Module.card_eq_pow_finrank (K := F) (V := LinearMap.range f)
  rw [hpow] at hz
  refine ⟨fun y => ?_, hz⟩
  by_cases he : ∃ x : LinearMap.ker H, L (base+x.val) = y
  · obtain ⟨x,rfl⟩ := he
    exact (hsame x).le.trans hz.le
  · have hzero : probability (LinearMap.ker H) (fun δ => L (base+δ.val) = y) = 0 := by
      unfold probability
      trans mean (LinearMap.ker H) (fun _ => 0)
      · exact mean_congr fun δ => if_neg (fun h => he ⟨δ,h⟩)
      · exact mean_const _ _
    change probability _ _ ≤ _
    rw [hzero]
    positivity

theorem known_functionals_row_span (H : E →ₗ[F] V) :
    knownFunctionals H = LinearMap.range H.dualMap :=
  (LinearMap.range_dualMap_eq_dualAnnihilator_ker H).symm

def stackTrace (H : E →ₗ[F] V) (t : List ((E →ₗ[F] F) × F)) :
    E →ₗ[F] (V × (Fin t.length → F)) :=
  H.prod (LinearMap.pi fun i => (t.get i).1)

theorem adaptive_linear_transcript_fiber (H : E →ₗ[F] V) (base θ : E)
    (ask : Nat → List ((E →ₗ[F] F) × F) → (E →ₗ[F] F)) (k : Nat) :
    let t := exactTrace ask (fun l => l base) k
    H θ = H base ∧ exactTrace ask (fun l => l θ) k = t ↔
      stackTrace H t θ = stackTrace H t base := by
  dsimp only []
  rw [eq_comm (a := exactTrace ask (fun l => l θ) k), adaptive_trace_fiber]
  let t := exactTrace ask (fun l => l base) k
  change _ ↔ (H θ, fun i : Fin t.length => (t.get i).1 θ) =
    (H base, fun i : Fin t.length => (t.get i).1 base)
  rw [Prod.mk.injEq]
  apply and_congr_right
  intro _
  constructor
  · intro h
    funext i
    have hb := exact_trace_sound ask (fun l => l base) k (t.get i) (List.get_mem t i)
    exact (h (t.get i) (List.get_mem t i)).trans hb.symm
  · intro h pair hp
    obtain ⟨i,hi⟩ := List.get_of_mem hp
    have he := congrFun h i
    change ((exactTrace ask (fun l => l base) k).get i).1 θ =
      ((exactTrace ask (fun l => l base) k).get i).1 base at he
    rw [hi] at he
    exact he.trans (exact_trace_sound ask (fun l => l base) k pair hp)

end
end RSE.Advanced
