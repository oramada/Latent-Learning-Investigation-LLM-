import RSE.Advanced.ChannelOrder
import RSE.Limits
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FinCases

open scoped BigOperators

namespace RSE.Advanced

abbrev Bits (d : Nat) := Fin d → ZMod 2

def inner (x y : Bits d) : ZMod 2 := ∑ i, x i * y i

noncomputable section

def sign (b : ZMod 2) : ℝ := if b = 0 then 1 else -1

theorem sign_add (a b : ZMod 2) : sign (a+b) = sign a * sign b := by
  fin_cases a <;> fin_cases b <;> (norm_num [sign]; try rfl)

theorem sign_sq (a : ZMod 2) : sign a ^ 2 = 1 := by
  unfold sign
  split <;> norm_num

theorem zmod2_eq_one_of_ne_zero (a : ZMod 2) (h : a ≠ 0) : a = 1 := by
  fin_cases a
  · exact (h rfl).elim
  · rfl

theorem sign_agreement (a b : ZMod 2) :
    bit (a = b) = (1 + sign a * sign b) / 2 := by
  fin_cases a <;> fin_cases b <;> norm_num [sign, bit]

theorem inner_add (x z y : Bits d) : inner (x+z) y = inner x y + inner z y := by
  simp [inner, add_mul, Finset.sum_add_distrib]

theorem inner_translate (x y : Bits d) (i : Fin d) :
    inner x (Latent.changeAt i 1 y) = inner x y + x i := by
  have h (j : Fin d) : x j * Latent.changeAt i 1 y j =
      x j * y j + (if j = i then x i else 0) := by
    by_cases hj : j = i
    · subst j; simp [Latent.changeAt_apply, mul_add]
    · simp [Latent.changeAt_apply, hj]
  simp only [inner, h, Finset.sum_add_distrib]
  simp

theorem binary_character_orthogonality (x z : Bits d) :
    (∑ y : Bits d, sign (inner x y) * sign (inner z y)) =
      if x = z then (Fintype.card (Bits d) : ℝ) else 0 := by
  classical
  by_cases hx : x = z
  · subst z
    simp [← pow_two, sign_sq]
  · rw [if_neg hx]
    have hn : ∃ i, x i ≠ z i := by
      by_contra! hn
      exact hx (funext hn)
    obtain ⟨i, hi⟩ := hn
    let f : Bits d → ℝ := fun y => sign (inner x y) * sign (inner z y)
    have hn (y : Bits d) : f (Latent.changeAt i 1 y) = - f y := by
      unfold f
      rw [inner_translate, inner_translate, sign_add, sign_add]
      have he : sign (x i) * sign (z i) = -1 := by
        have he := sign_agreement (x i) (z i)
        simp [bit, hi] at he
        linarith
      linear_combination (sign (inner x y) * sign (inner z y)) * he
    have hsum : (∑ y, f (Latent.changeAt i 1 y)) = ∑ y, f y :=
      Fintype.sum_equiv (Latent.changeAt i 1) _ _ fun _ => rfl
    simp only [hn, Finset.sum_neg_distrib] at hsum
    change (∑ y, f y) = 0
    linarith

def oneWayAccuracy [Fintype M] (send : Bits d → M) (answer : M → Bits d → ZMod 2) : ℝ :=
  mean (Bits d) fun x => mean (Bits d) fun y => bit (inner x y = answer (send x) y)

def walshCell [DecidableEq M] (send : Bits d → M) (m : M) (y : Bits d) : ℝ :=
  ∑ x, bit (send x = m) * sign (inner x y)

theorem cell_second_moment [DecidableEq M] (send : Bits d → M) (m : M) :
    (∑ y, walshCell send m y ^ 2) =
      (Fintype.card (Bits d) : ℝ) * ∑ x, bit (send x = m) := by
  classical
  have hexpand (y : Bits d) :
      walshCell send m y ^ 2 =
        ∑ x, ∑ z, (bit (send x = m) * bit (send z = m)) *
          (sign (inner x y) * sign (inner z y)) := by
    simp only [walshCell,pow_two,Finset.sum_mul_sum]
    apply Finset.sum_congr rfl
    intro x _
    apply Finset.sum_congr rfl
    intro z _
    ring
  simp_rw [hexpand]
  rw [Finset.sum_comm]
  conv_lhs =>
    arg 2
    intro x
    rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum, binary_character_orthogonality]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro x _
  by_cases h : send x = m <;> simp [bit, h]

theorem one_way_correlation [Fintype M] [DecidableEq M] (send : Bits d → M)
    (answer : M → Bits d → ZMod 2) :
    2 * oneWayAccuracy send answer - 1 =
      (∑ p : M × Bits d, walshCell send p.1 p.2 * sign (answer p.1 p.2)) /
        (Fintype.card (Bits d) : ℝ)^2 := by
  have hexpand (x y : Bits d) :
      sign (inner x y) * sign (answer (send x) y) =
        ∑ m, (bit (send x = m) * sign (inner x y)) * sign (answer m y) := by
    classical
    symm
    simp [bit, ite_mul, eq_comm]
  have h :
      (∑ x : Bits d, ∑ y : Bits d, sign (inner x y) * sign (answer (send x) y)) =
        ∑ p : M × Bits d, walshCell send p.1 p.2 * sign (answer p.1 p.2) := by
    simp_rw [hexpand]
    rw [Fintype.sum_prod_type]
    simp only [walshCell, Finset.sum_mul]
    conv_lhs =>
      arg 2
      intro x
      rw [Finset.sum_comm]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro m _
    exact Finset.sum_comm
  unfold oneWayAccuracy
  simp_rw [sign_agreement, show ∀ r : ℝ, (1+r)/2 = (1/2) + r*(1/2) by intro r; ring,
    mean_add, mean_const, mean_mul_const]
  simp only [mean, div_eq_mul_inv, ← Finset.sum_mul]
  rw [← h]
  ring

theorem message_cell_inner_product_bound [Fintype M] (send : Bits d → M)
    (answer : M → Bits d → ZMod 2) :
    (2 * oneWayAccuracy send answer - 1)^2 ≤
      (Fintype.card M : ℝ) / (Fintype.card (Bits d) : ℝ) := by
  classical
  let D : ℝ := Fintype.card (Bits d)
  have hD : 0 < D := card_pos_real _
  rw [one_way_correlation]
  have hC := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (M × Bits d))
    (fun p => walshCell send p.1 p.2) (fun p => sign (answer p.1 p.2))
  have h₁ : (∑ p : M × Bits d, walshCell send p.1 p.2 ^ 2) = D^2 := by
    rw [Fintype.sum_prod_type]
    simp_rw [cell_second_moment]
    rw [← Finset.mul_sum, Finset.sum_comm]
    have hone (x : Bits d) : (∑ m, bit (send x = m)) = 1 := by simp [bit]
    simp_rw [hone]
    simp [D,pow_two]
  have h₂ : (∑ p : M × Bits d, sign (answer p.1 p.2)^2) = (Fintype.card M : ℝ)*D := by
    simp [sign_sq,D]
  rw [h₁,h₂] at hC
  rw [div_pow]
  apply (div_le_iff₀ (pow_pos (pow_pos hD _) _)).mpr
  calc
    _ ≤ D^2 * ((Fintype.card M : ℝ) * D) := hC
    _ = _ := by
      change D^2 * ((Fintype.card M : ℝ) * D) = _ / D * (D^2)^2
      field_simp [hD.ne']
      ring

theorem dispersed_stream_memory_lower_bound [Fintype M] (send : Bits d → M)
    (answer : M → Bits d → ZMod 2) (S : Nat) (hs : Fintype.card M ≤ 2^S)
    (a : ℝ) (ha : 1/2 < a) (h : a ≤ oneWayAccuracy send answer) :
    (2*a-1)^2 * (2:ℝ)^d ≤ (2:ℝ)^S := by
  have hle := message_cell_inner_product_bound send answer
  have hd : (Fintype.card (Bits d) : ℝ) = (2:ℝ)^d := by simp [Bits, Fintype.card_fun, ZMod.card]
  rw [hd] at hle
  have hc : (Fintype.card M : ℝ) ≤ (2:ℝ)^S := by exact_mod_cast hs
  apply le_trans _ hc
  apply (le_div_iff₀ (by positivity : (0:ℝ) < 2^d)).mp
  exact (pow_le_pow_left₀ (by linarith) (by linarith) 2).trans hle

inductive BitToken
  | left (b : ZMod 2)
  | right (b : ZMod 2)

def transition (s : ZMod 2 × ZMod 2) : BitToken → ZMod 2 × ZMod 2
  | .left b => (s.1,b)
  | .right b => (s.1+s.2*b,s.2)

def interleave (x y : Bits d) (indices : List (Fin d)) : List BitToken :=
  indices.flatMap fun i => [.left (x i),.right (y i)]

theorem interleaved_inner_product_two_bit_correct (x y : Bits d)
    (s : ZMod 2 × ZMod 2) (indices : List (Fin d)) :
    ((interleave x y indices).foldl transition s).1 =
      s.1 + (indices.map (fun i => x i*y i)).sum := by
  induction indices generalizing s with
  | nil => simp [interleave]
  | cons i tail ih =>
    change ((interleave x y tail).foldl transition (s.1+x i*y i,x i)).1 =
      s.1 + (x i*y i + (tail.map (fun i => x i*y i)).sum)
    rw [ih]
    exact add_assoc _ _ _

theorem information_equivalent_streaming_memory_gap [Fintype M] (d S : Nat)
    (hs : Fintype.card M ≤ 2^S) :
    (∀ x y : Bits d,
      ((interleave x y (List.finRange d)).foldl transition (0,0)).1 =
        ((List.finRange d).map (fun i => x i*y i)).sum) ∧
    (∀ (send : Bits d → M) (answer : M → Bits d → ZMod 2) (a : ℝ),
      1/2 < a → a ≤ oneWayAccuracy send answer → (2*a-1)^2 * (2:ℝ)^d ≤ (2:ℝ)^S) := by
  refine ⟨?_, fun send answer a ha h => dispersed_stream_memory_lower_bound send answer S hs a ha h⟩
  intro x y
  rw [interleaved_inner_product_two_bit_correct, zero_add]

theorem inner_product_accuracy_bound [Fintype M] (send : Bits d → M)
    (answer : M → Bits d → ZMod 2) :
    oneWayAccuracy send answer ≤
      (1 + Real.sqrt ((Fintype.card M : ℝ) / (Fintype.card (Bits d) : ℝ))) / 2 := by
  have h := Real.le_sqrt_of_sq_le (message_cell_inner_product_bound send answer)
  linarith

theorem independent_side_information_bound [Fintype M] [Fintype SideInfo]
    (p : Law SideInfo) (send : SideInfo → Bits d → M)
    (answer : SideInfo → M → Bits d → ZMod 2) :
    expect p (fun s => oneWayAccuracy (send s) (answer s)) ≤
      (1 + Real.sqrt ((Fintype.card M : ℝ) / (Fintype.card (Bits d) : ℝ))) / 2 := by
  rw [← expect_const p ((1 + Real.sqrt
    ((Fintype.card M : ℝ) / (Fintype.card (Bits d) : ℝ))) / 2)]
  exact expect_mono _ fun s => inner_product_accuracy_bound (send s) (answer s)

def orderedScan (step : M → Fin d → ZMod 2 → M) (s : M) (x : Bits d) : M :=
  (List.finRange d).foldl (fun m i => step m i (x i)) s

theorem actual_one_pass_level_bound [Fintype M]
    (left right : M → Fin d → ZMod 2 → M) (init : M) (output : M → ZMod 2) :
    mean (Bits d) (fun x => mean (Bits d) (fun y =>
      bit (inner x y = output (orderedScan right (orderedScan left init x) y)))) ≤
      (1 + Real.sqrt ((Fintype.card M : ℝ) / (Fintype.card (Bits d) : ℝ))) / 2 :=
  inner_product_accuracy_bound (orderedScan left init) (fun m y => output (orderedScan right m y))

def GroupState (g : Nat) := (Fin g → ZMod 2) × ZMod 2

def groupStep (st : GroupState g) (i : Fin g) (token : BitToken) : GroupState g :=
  match token with
  | .left a => (st.1,a)
  | .right b => (Function.update st.1 i (st.1 i + st.2*b),st.2)

theorem group_state_count (g : Nat) :
    Fintype.card ((Fin g → ZMod 2) × ZMod 2) = 2^(g+1) := by
  simp [Fintype.card_fun, ZMod.card, pow_succ]

theorem group_scan_correct (i j : Fin g) (st : GroupState g) (x y : Bits d)
    (indices : List (Fin d)) :
    (((interleave x y indices).foldl (fun st b => groupStep st i b) st).1 j) =
      st.1 j + if j = i then (indices.map (fun k => x k*y k)).sum else 0 := by
  induction indices generalizing st with
  | nil => simp [interleave]
  | cons k tail ih =>
    change ((interleave x y tail).foldl _ (groupStep (groupStep st i (.left (x k))) i
      (.right (y k)))).1 j = _
    rw [ih]
    by_cases h : j = i
    · simp [groupStep,h,add_assoc]
    · simp [groupStep,h]

-- The common observation already includes every allowed oracle answer.
-- A downstream prediction with the same observation has no way to
-- distinguish two uniformly weighted worlds with distinct targets.
theorem indistinguishable_worlds_chance [Fintype T] [DecidableEq A] (common : Law T)
    (a b : A) (distinct : a ≠ b) (predict : T → A) :
    (expect common (fun t => bit (predict t = a)) +
      expect common (fun t => bit (predict t = b))) / 2 ≤ 1/2 := by
  rw [← expect_add, div_le_div_iff_of_pos_right (by norm_num : (0:ℝ) < 2),
    ← expect_const common 1]
  apply expect_mono
  intro t
  by_cases h : predict t = a
  · simp [bit,h,distinct]
  · simp only [bit,if_neg h,zero_add]
    exact bit_le_one _

end
end RSE.Advanced
