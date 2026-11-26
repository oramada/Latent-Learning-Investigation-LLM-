import RSE.Representation.MaskedPredictiveBridge
import Mathlib.Data.ZMod.Basic

open scoped BigOperators
namespace RSE.Representation
open Advanced Latent
noncomputable section

abbrev Nuisance (m : ℕ) := Fin m → ZMod 2

def binarySign (b : ZMod 2) : ℝ := if b = 0 then 1 else -1

def nuisanceCode {m : ℕ} (u : Nuisance m) (i : Fin m) : ℝ := binarySign (u i)

theorem binary_sign_flip (b : ZMod 2) : binarySign (b+1) = -binarySign b := by
  fin_cases b <;> norm_num [binarySign, show (1:ZMod 2)+1=0 by decide]

theorem binary_sign_square (b : ZMod 2) : binarySign b ^ 2 = 1 := by
  unfold binarySign
  split <;> norm_num

abbrev nuisanceLaw (m : ℕ) : Law (Nuisance m) := Information.uniform (Nuisance m)

private theorem nuisance_mean_neg {m : ℕ} (f : Nuisance m → ℝ) :
    mean (Nuisance m) (fun u => - f u) = - mean (Nuisance m) f := by
  simp only [mean, Finset.sum_neg_distrib, neg_div]

theorem nuisance_mean_zero {m : ℕ} (i : Fin m) :
    expect (nuisanceLaw m) (fun u => nuisanceCode u i) = 0 := by
  rw [uniform_expect_mean]
  have h := mean_equiv (changeAt i (1 : ZMod 2)) (fun u => nuisanceCode u i)
  have hs (u : Nuisance m) : nuisanceCode (changeAt i 1 u) i = - nuisanceCode u i := by
    simp [nuisanceCode, changeAt_apply, binary_sign_flip]
  change mean (Nuisance m) (fun u => nuisanceCode (changeAt i 1 u) i) = _ at h
  simp only [hs, nuisance_mean_neg] at h
  change - mean (Nuisance m) (fun u => nuisanceCode u i) =
    mean (Nuisance m) (fun u => nuisanceCode u i) at h
  linarith only [h]

theorem nuisance_second_moment {m : ℕ} (i j : Fin m) :
    expect (nuisanceLaw m) (fun u => nuisanceCode u i * nuisanceCode u j) =
      if i = j then 1 else 0 := by
  rw [uniform_expect_mean]
  by_cases hij : i = j
  · subst j
    simp only [if_true, ← pow_two]
    simp only [nuisanceCode, binary_sign_square]
    exact mean_const (Nuisance m) 1
  · rw [if_neg hij]
    have h := mean_equiv (changeAt i (1:ZMod 2)) (fun u => nuisanceCode u i * nuisanceCode u j)
    have hs (u : Nuisance m) :
        nuisanceCode (changeAt i 1 u) i * nuisanceCode (changeAt i 1 u) j =
          -(nuisanceCode u i * nuisanceCode u j) := by
      simp [nuisanceCode,changeAt_apply,(Ne.symm hij),binary_sign_flip]
    change mean (Nuisance m) (fun u =>
      nuisanceCode (changeAt i 1 u) i * nuisanceCode (changeAt i 1 u) j) = _ at h
    simp only [hs, nuisance_mean_neg] at h
    change - mean (Nuisance m) (fun u => nuisanceCode u i * nuisanceCode u j) =
      mean (Nuisance m) (fun u => nuisanceCode u i * nuisanceCode u j) at h
    linarith only [h]

def nuisanceExperiment (m : ℕ) : Law (ZMod 2 × Nuisance m) :=
  independentLaw (Information.uniform (ZMod 2)) (nuisanceLaw m)

theorem nuisance_chance_accuracy {m : ℕ} (classifier : (Fin m → ℝ) → ZMod 2) :
    expect (nuisanceExperiment m) (fun u => bit (u.1 = classifier (nuisanceCode u.2))) = 1/2 := by
  classical
  unfold nuisanceExperiment
  rw [expect_independent]
  have h (y : ZMod 2) : expect (Information.uniform (ZMod 2)) (fun t => bit (t = y)) = 1/2 := by
    simp [expect,Information.uniform,bit,mul_ite,ZMod.card]
  simp only [h,expect_const]

/-- Context and target share the nuisance vector exactly, with independent hidden
binary decision target. The nuisance moments are those of the identity matrix. -/
theorem full_rank_nuisance_zero_loss_no_transfer (m : ℕ) :
    expect (nuisanceExperiment m) (fun u => sqError (nuisanceCode u.2) (nuisanceCode u.2)) = 0 ∧
    (∀ i, expect (nuisanceLaw m) (fun u => nuisanceCode u i) = 0) ∧
    (∀ i j, expect (nuisanceLaw m) (fun u => nuisanceCode u i * nuisanceCode u j) =
      if i = j then 1 else 0) ∧
    ∀ g : (Fin m → ℝ) → ZMod 2,
      expect (nuisanceExperiment m) (fun u => bit (u.1 = g (nuisanceCode u.2))) = 1/2 := by
  refine ⟨?_, nuisance_mean_zero, nuisance_second_moment, nuisance_chance_accuracy⟩
  simp [sqError,expect_const]

theorem constant_embedding_zero_loss (law : Law (Nuisance m)) (c : Fin m → ℝ) :
    expect law (fun _ => sqError c c) = 0 := by simp [sqError,expect_const]

end
end RSE.Representation
