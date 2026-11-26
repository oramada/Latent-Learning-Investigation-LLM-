import RSE.Advanced.DecisionProblem
import Mathlib.FieldTheory.Finiteness
import Mathlib.LinearAlgebra.Quotient.Basic
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

variable {F E V X : Type*} [Field F]
variable [AddCommGroup E] [Module F E] [AddCommGroup V] [Module F V]
variable [AddCommGroup X] [Module F X]

def fiberTranslate (H : E →ₗ[F] V) (base : E) :
    {θ : E // H θ = H base} ≃ LinearMap.ker H where
  toFun := fun θ => ⟨θ.val - base, by rw [LinearMap.mem_ker, map_sub, θ.property, sub_self]⟩
  invFun := fun δ => ⟨δ.val + base, by rw [map_add, LinearMap.mem_ker.mp δ.property, zero_add]⟩
  left_inv := by intro θ; apply Subtype.ext; exact sub_add_cancel _ _
  right_inv := by intro δ; apply Subtype.ext; exact add_sub_cancel_right _ _

def maskedLinear (A : E →ₗ[F] V) (B : X →ₗ[F] V) (θ : E) (ξ : X) : V :=
  A θ + B ξ

def quotientChannel (A : E →ₗ[F] V) (B : X →ₗ[F] V) :
    E →ₗ[F] (V ⧸ LinearMap.range B) := (LinearMap.range B).mkQ.comp A

theorem quotient_observation_sufficient (A : E →ₗ[F] V) (B : X →ₗ[F] V)
    (θ φ : E) :
    quotientChannel A B θ = quotientChannel A B φ ↔
      ∀ ξ, ∃ ζ, maskedLinear A B θ ξ = maskedLinear A B φ ζ := by
  have hm : quotientChannel A B θ = quotientChannel A B φ ↔
      A (θ-φ) ∈ LinearMap.range B := by
    change (LinearMap.range B).mkQ (A θ) = (LinearMap.range B).mkQ (A φ) ↔ _
    rw [← sub_eq_zero, ← map_sub, ← map_sub, ← LinearMap.mem_ker, Submodule.ker_mkQ]
  constructor
  · intro h ξ
    obtain ⟨shift,hshift⟩ := LinearMap.mem_range.mp (hm.mp h)
    refine ⟨ξ+shift, ?_⟩
    unfold maskedLinear
    rw [map_add, hshift, map_sub]
    abel
  · intro h
    obtain ⟨shift,he⟩ := h 0
    apply hm.mpr
    refine ⟨shift, ?_⟩
    unfold maskedLinear at he
    rw [map_zero, add_zero] at he
    rw [map_sub, he]
    abel

theorem masked_linear_coset_uniform [Fintype X] [DecidableEq V]
    (A : E →ₗ[F] V) (B : X →ₗ[F] V) (θ : E) (x y : X) :
    probability X (fun ξ => maskedLinear A B θ ξ = maskedLinear A B θ x) =
      probability X (fun ξ => maskedLinear A B θ ξ = maskedLinear A B θ y) := by
  let e : X ≃ X := Equiv.addRight (y-x)
  unfold probability
  rw [← mean_equiv e (fun ξ => bit (maskedLinear A B θ ξ = maskedLinear A B θ y))]
  apply mean_congr
  intro ξ
  apply bit_congr
  change A θ + B ξ = A θ + B x ↔ A θ + B (ξ+(y-x)) = A θ + B y
  rw [add_right_inj, add_right_inj, map_add, map_sub]
  constructor <;> intro h
  · rw [h]; abel
  · calc
      B ξ = (B ξ + (B y - B x)) - (B y - B x) := by abel
      _ = B x := by rw [h]; abel

theorem quotient_equal_likelihood [Fintype X] [DecidableEq V]
    (A : E →ₗ[F] V) (B : X →ₗ[F] V) (θ φ : E) (h : quotientChannel A B θ = quotientChannel A B φ)
    (target : V) :
    probability X (fun ξ => maskedLinear A B θ ξ = target) =
      probability X (fun ξ => maskedLinear A B φ ξ = target) := by
  obtain ⟨shift,hshift⟩ := (quotient_observation_sufficient A B θ φ).mp h 0
  let e : X ≃ X := Equiv.addRight shift
  unfold probability
  rw [← mean_equiv e (fun ξ => bit (maskedLinear A B φ ξ = target))]
  apply mean_congr
  intro ξ
  apply bit_congr
  change A θ + B ξ = target ↔ A φ + B (ξ+shift) = target
  unfold maskedLinear at hshift
  rw [map_zero, add_zero] at hshift
  rw [hshift, map_add, add_right_comm, add_assoc]

def linear_transcript_affine_posterior (H : E →ₗ[F] V) (base : E) :
    {θ : E // H θ = H base} ≃ LinearMap.ker H :=
  fiberTranslate H base

theorem affine_support_cardinality [Fintype F] [Fintype E] [Module.Finite F E]
    (H : E →ₗ[F] V) (base : E) [Fintype {θ : E // H θ = H base}] [Fintype (LinearMap.ker H)] :
    Fintype.card {θ : E // H θ = H base} =
      Fintype.card F ^ (Module.finrank F E - Module.finrank F (LinearMap.range H)) := by
  rw [Fintype.card_congr (fiberTranslate H base), Module.card_eq_pow_finrank (K := F) (V := LinearMap.ker H)]
  have h := LinearMap.finrank_range_add_finrank_ker H
  congr 1
  omega

/-- Every noiseless representation that annihilates exactly the mask image has
the same effective rank. -/
theorem quotient_representation_rank [Module.Finite F E]
    {W : Type*} [AddCommGroup W] [Module F W]
    (A : E →ₗ[F] V) (B : X →ₗ[F] V) (C : V →ₗ[F] W)
    (hC : LinearMap.ker C = LinearMap.range B) :
    Module.finrank F (LinearMap.range (C.comp A)) =
      Module.finrank F (LinearMap.range (quotientChannel A B)) := by
  have hk : LinearMap.ker (C.comp A) = LinearMap.ker (quotientChannel A B) := by
    unfold quotientChannel
    rw [LinearMap.ker_comp,LinearMap.ker_comp,hC,Submodule.ker_mkQ]
  have h₁ := LinearMap.finrank_range_add_finrank_ker (C.comp A)
  have h₂ := LinearMap.finrank_range_add_finrank_ker (quotientChannel A B)
  rw [hk] at h₁
  omega

end
end RSE.Advanced
