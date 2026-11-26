import RSE.Information
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Matrix.Notation

namespace RSE.Information

noncomputable section

def uniform (Ω : Type*) [Fintype Ω] [Nonempty Ω] : Distribution Ω :=
  ⟨fun _ => 1 / Fintype.card Ω, fun _ => by positivity,
    by simp [(card_pos_real Ω).ne']⟩

theorem uniform_mass [Fintype Ω] [Nonempty Ω] (e : Ω → Prop) :
    mass (uniform Ω) e = mean Ω (fun ω => @bit (e ω) (Classical.propDecidable _)) := by
  classical
  unfold mass mean
  simp only [div_eq_mul_inv, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro ω _
  by_cases h : e ω <;> simp [uniform, bit, h]

theorem conditionalEntropy_determined [Fintype Ω] (p : Distribution Ω)
    (x : Ω → A) (b : Ω → B) (h : ∀ ω v, b ω = b v → x ω = x v) :
    conditionalEntropy p x b = 0 := by
  unfold conditionalEntropy
  apply Finset.sum_eq_zero
  intro ω _
  have he : outcome p (fun v => (b v, x v)) ω = outcome p b ω := by
    apply mass_congr
    intro v
    simp only [Prod.mk.injEq]
    exact ⟨And.left, fun hh => ⟨hh, h v ω hh⟩⟩
  by_cases hw : p.weight ω = 0
  · simp [hw]
  · have hh := mass_self_positive p b ω (lt_of_le_of_ne (p.nonnegative ω) (Ne.symm hw))
    simp [conditionalMass, he, hh.ne']

-- A family of measure-preserving shifts that fixes the visible context
-- and translates the target forces a uniform target within every fiber.
theorem conditionalEntropy_uniform_shift [Fintype Ω] [Nonempty Ω] [AddGroup A] [Fintype A]
    (x : Ω → A) (b : Ω → B) (shift : A → Ω ≃ Ω)
    (hx : ∀ a ω, x (shift a ω) = x ω + a)
    (hb : ∀ a ω, b (shift a ω) = b ω) :
    conditionalEntropy (uniform Ω) x b = Real.log (Fintype.card A) := by
  classical
  have joint (ω : Ω) :
      outcome (uniform Ω) (fun v => (b v, x v)) ω =
        outcome (uniform Ω) b ω * (1 / Fintype.card A) := by
    unfold outcome
    rw [uniform_mass, uniform_mass]
    let f : Ω → ℝ := fun v => @bit ((b v, x v) = (b ω, x ω)) (Classical.propDecidable _)
    change mean Ω f = _
    calc
      _ = mean A (fun a => mean Ω (fun v => f (shift a v))) := by
        simp_rw [fun a => mean_equiv (shift a) f]
        exact (mean_const _ _).symm
      _ = mean Ω (fun v => mean A (fun a => f (shift a v))) := mean_comm _
      _ = _ := by
        rw [← mean_mul_const]
        apply mean_congr
        intro v
        by_cases h : b v = b ω
        · have he : (fun a => f (shift a v)) = fun a => bit (x v + a = x ω) := by
            funext a
            by_cases ht : x v + a = x ω <;> simp [f, bit, hx, hb, h, ht]
          rw [he]
          have eqn : mean A (fun a => bit (x v + a = x ω)) = 1 / Fintype.card A := by
            calc
              _ = mean A (fun a => bit (a = x ω)) :=
                mean_equiv (Equiv.addLeft (x v)) (fun a => bit (a = x ω))
              _ = _ := probability_eq_single _
          rw [eqn]
          simp [bit, h]
        · have he : (fun a => f (shift a v)) = fun _ => 0 := by
            funext a
            simp [f, bit, hb, h]
          rw [he, mean_const]
          simp [bit, h]
  have hcm (ω : Ω) : conditionalMass (uniform Ω) x b ω = 1 / Fintype.card A := by
    rw [conditionalMass, joint]
    have hn : 0 < (uniform Ω).weight ω := by
      change 0 < 1 / (Fintype.card Ω : ℝ)
      exact one_div_pos.mpr (card_pos_real Ω)
    exact mul_div_cancel_left₀ _ (mass_self_positive _ _ _ hn).ne'
  unfold conditionalEntropy
  simp_rw [hcm, Real.log_div one_ne_zero (card_pos_real A).ne', Real.log_one, zero_sub, neg_neg]
  rw [← Finset.sum_mul, (uniform Ω).total, one_mul]

abbrev Coeff := Fin 4 → ℤ

def linear (q : Nat) (c : Coeff) (ω : Fin 4 → ZMod q) : ZMod q :=
  (c 0 : ZMod q)*ω 0 + (c 1 : ZMod q)*ω 1 + (c 2 : ZMod q)*ω 2 + (c 3 : ZMod q)*ω 3

def scaledShift (q : Nat) (s : Coeff) (a : ZMod q) :
    (Fin 4 → ZMod q) ≃ (Fin 4 → ZMod q) :=
  Equiv.piCongrRight fun i => Equiv.addRight ((s i : ZMod q)*a)

def dot (c s : Coeff) : ℤ := c 0*s 0 + c 1*s 1 + c 2*s 2 + c 3*s 3

theorem linear_shift (q : Nat) (c s : Coeff) (a : ZMod q) (ω : Fin 4 → ZMod q) :
    linear q c (scaledShift q s a ω) = linear q c ω + (dot c s : ZMod q)*a := by
  simp [linear, scaledShift, Equiv.piCongrRight, dot]
  ring

def nextLoss (q : Nat) [NeZero q] (b c x : Coeff) : ℝ :=
  conditionalEntropy (uniform (Fin 4 → ZMod q)) (linear q x)
    (fun ω => (linear q b ω, linear q c ω))

theorem nextLoss_log (q : Nat) [NeZero q] (b c x s : Coeff)
    (h₁ : dot b s = 0) (h₂ : dot c s = 0) (hx : dot x s = 1) :
    nextLoss q b c x = Real.log q := by
  have h := conditionalEntropy_uniform_shift (linear q x)
    (fun ω => (linear q b ω, linear q c ω)) (scaledShift q s)
    (by intro a ω; simp [linear_shift, hx])
    (by intro a ω; simp [linear_shift, h₁, h₂])
  simpa [nextLoss, ZMod.card] using h

theorem nextLoss_zero (q : Nat) [NeZero q] (b c x : Coeff)
    (h : ∀ ω v : Fin 4 → ZMod q, linear q b ω = linear q b v →
      linear q c ω = linear q c v → linear q x ω = linear q x v) :
    nextLoss q b c x = 0 :=
  conditionalEntropy_determined _ _ _ fun ω v hv => h ω v (congrArg Prod.fst hv) (congrArg Prod.snd hv)

def firstLeaf : Coeff := ![1,0,0,0]
def secondLeaf : Coeff := ![0,1,0,0]
def thirdLeaf : Coeff := ![0,0,1,0]
def fourthLeaf : Coeff := ![0,0,0,1]
def leftChild : Coeff := ![1,1,0,0]
def rightChild : Coeff := ![0,0,1,1]
def rootVal : Coeff := ![1,1,1,1]
def zeroVal : Coeff := ![0,0,0,0]
def offsetRoot : Coeff := ![1,1,0,0]

def remainingLoss (q : Nat) [NeZero q] (b c : Coeff) : List Coeff → ℝ
  | [] => 0
  | x :: rest => nextLoss q b c x + remainingLoss q c x rest

theorem determined_second (q : Nat) [NeZero q] :
    nextLoss q leftChild firstLeaf secondLeaf = 0 := by
  apply nextLoss_zero
  intro ω v h₁ h₂
  simp [linear, leftChild, firstLeaf, secondLeaf] at *
  rw [h₂] at h₁
  exact add_left_cancel h₁

theorem determined_fourth (q : Nat) [NeZero q] :
    nextLoss q rightChild thirdLeaf fourthLeaf = 0 := by
  apply nextLoss_zero
  intro ω v h₁ h₂
  simp [linear, rightChild, thirdLeaf, fourthLeaf] at *
  rw [h₂] at h₁
  exact add_left_cancel h₁

theorem determined_right (q : Nat) [NeZero q] :
    nextLoss q rootVal leftChild rightChild = 0 := by
  apply nextLoss_zero
  intro ω v h₁ h₂
  simp [linear, rootVal, leftChild, rightChild] at *
  have he : (ω 0 + ω 1) + (ω 2 + ω 3) = (v 0 + v 1) + (v 2 + v 3) := by
    simpa [← add_assoc] using h₁
  rw [h₂] at he
  exact add_left_cancel he

theorem determined_offset (q : Nat) [NeZero q] :
    nextLoss q offsetRoot firstLeaf secondLeaf = 0 := determined_second q

theorem determined_zero (q : Nat) [NeZero q] (a b : Coeff) :
    nextLoss q a b zeroVal = 0 := by
  apply nextLoss_zero
  intro ω v _ _
  simp [linear, zeroVal]

theorem bounded_history_independent_leaves (q : Nat) [NeZero q] :
    remainingLoss q rootVal leftChild [firstLeaf, secondLeaf, rightChild, thirdLeaf, fourthLeaf] =
      3 * Real.log q ∧
    remainingLoss q rootVal leftChild [rightChild, firstLeaf, secondLeaf, thirdLeaf, fourthLeaf] =
      4 * Real.log q := by
  have h₁ := nextLoss_log q rootVal leftChild firstLeaf ![1,-1,0,0] (by decide) (by decide) (by decide)
  have h₂ := nextLoss_log q firstLeaf secondLeaf rightChild ![0,0,1,0] (by decide) (by decide) (by decide)
  have h₃ := nextLoss_log q secondLeaf rightChild thirdLeaf ![0,0,1,-1] (by decide) (by decide) (by decide)
  have h₄ := nextLoss_log q leftChild rightChild firstLeaf ![1,-1,0,0] (by decide) (by decide) (by decide)
  have h₅ := nextLoss_log q rightChild firstLeaf secondLeaf ![0,1,0,0] (by decide) (by decide) (by decide)
  have h₆ := nextLoss_log q firstLeaf secondLeaf thirdLeaf ![0,0,1,0] (by decide) (by decide) (by decide)
  have h₇ := nextLoss_log q secondLeaf thirdLeaf fourthLeaf ![0,0,0,1] (by decide) (by decide) (by decide)
  simp only [remainingLoss, h₁, h₂, h₃, h₄, h₅, h₆, h₇,
    determined_second, determined_fourth, determined_right]
  constructor <;> ring

theorem bounded_history_random_offsets (q : Nat) [NeZero q] :
    remainingLoss q offsetRoot firstLeaf [zeroVal, zeroVal, secondLeaf, zeroVal, zeroVal] =
      Real.log q ∧
    remainingLoss q offsetRoot firstLeaf [secondLeaf, zeroVal, zeroVal, zeroVal, zeroVal] = 0 := by
  have h := nextLoss_log q zeroVal zeroVal secondLeaf ![0,1,0,0] (by decide) (by decide) (by decide)
  simp [remainingLoss, h, determined_zero, determined_offset]

-- Absolute position fixes all header tokens and the final EOS. The
-- immediately preceding values at a value position are exactly ages 1,2.
theorem window_geometry (width age : Nat) (hw : 1 ≤ width) :
    age * width ≤ 3*width - 1 ↔ age ≤ 2 := by
  constructor
  · intro h
    by_contra hn
    have hh := Nat.mul_le_mul_right width (show 3 ≤ age by omega)
    omega
  · intro h
    have hh := Nat.mul_le_mul_right width h
    omega

end
end RSE.Information
