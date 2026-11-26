import RSE.AccessSeparation

open scoped BigOperators

namespace RSE.Latent

abbrev Answers (d : Nat) (A : Type*) := List (Fin d × A)

-- The complete history is supplied to both choices. A policy is fixed
-- after pretraining and after receiving its independent private seed.
structure Policy (d : Nat) (A : Type*) where
  ask : Nat → Answers d A → Fin d
  predict : Answers d A → Fin d → A

def run (ask : Nat → Answers d A → Fin d) (θ : Library d A) : Nat → Answers d A
  | 0 => []
  | k+1 =>
    let prior := run ask θ k
    let i := ask k prior
    (i, θ i) :: prior

def seen (r : Answers d A) (i : Fin d) : Prop := i ∈ r.map Prod.fst

instance (r : Answers d A) (i : Fin d) : Decidable (seen r i) := by
  unfold seen; infer_instance

theorem seen_succ (ask : Nat → Answers d A → Fin d) (θ : Library d A) (k) (i) :
    seen (run ask θ (k+1)) i ↔ i = ask k (run ask θ k) ∨ seen (run ask θ k) i := by
  simp [run, seen]

theorem run_congr (ask : Nat → Answers d A → Fin d) (θ φ : Library d A) (k : Nat)
    (h : ∀ i, seen (run ask θ k) i → θ i = φ i) :
    run ask θ k = run ask φ k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hh := ih (fun i hi => h i ((seen_succ ask θ k i).mpr (Or.inr hi)))
    have he := h (ask k (run ask θ k)) ((seen_succ ask θ k _).mpr (Or.inl rfl))
    simp only [run]
    rw [← hh, he]

noncomputable section

def changeAt [AddGroup A] (i : Fin d) (a : A) : Library d A ≃ Library d A :=
  Equiv.piCongrRight fun j => if j = i then Equiv.addRight a else Equiv.refl A

theorem changeAt_apply [AddGroup A] (i j : Fin d) (a : A) (θ : Library d A) :
    changeAt i a θ j = if j = i then θ j + a else θ j := by
  by_cases h : j = i <;> simp [changeAt, Equiv.piCongrRight, h]

theorem run_changeAt [AddGroup A] (ask : Nat → Answers d A → Fin d)
    (θ : Library d A) (i : Fin d) (a : A) (k : Nat)
    (h : ¬ seen (run ask θ k) i) :
    run ask (changeAt i a θ) k = run ask θ k := by
  symm
  apply run_congr
  intro j hj
  have hji : j ≠ i := fun he => h (he ▸ hj)
  simp [changeAt_apply, hji]

theorem seen_changeAt [AddGroup A] (ask : Nat → Answers d A → Fin d)
    (θ : Library d A) (i : Fin d) (a : A) (k : Nat) :
    seen (run ask (changeAt i a θ) k) i ↔ seen (run ask θ k) i := by
  apply not_iff_not.mp
  constructor
  · intro h
    have he : run ask (changeAt i a θ) k = run ask θ k := by
      apply run_congr
      intro j hj
      have hji : j ≠ i := fun e => h (e ▸ hj)
      simp [changeAt_apply, hji]
    rwa [he] at h
  · intro h
    rwa [run_changeAt ask θ i a k h]

def chance (A : Type*) [Fintype A] : ℝ := 1 / Fintype.card A

-- Every unqueried coordinate is uniform even against arbitrary functions
-- of the transcript. Taking f to be an event indicator gives the posterior.
theorem unqueried_uniform [AddGroup A] [Fintype A] [DecidableEq A]
    (ask : Nat → Answers d A → Fin d) (k : Nat) (i : Fin d)
    (f : Answers d A → ℝ) (guess : Answers d A → A) :
    mean (Library d A) (fun θ => if seen (run ask θ k) i then 0
      else f (run ask θ k) * bit (θ i = guess (run ask θ k))) =
    mean (Library d A) (fun θ => if seen (run ask θ k) i then 0
      else f (run ask θ k) * chance A) := by
  let g : Library d A → ℝ := fun θ => if seen (run ask θ k) i then 0
    else f (run ask θ k) * bit (θ i = guess (run ask θ k))
  change mean (Library d A) g = _
  have invariant : ∀ a : A, mean (Library d A) (fun θ => g (changeAt i a θ)) =
      mean (Library d A) g := fun a => mean_equiv (changeAt i a) g
  calc
    _ = mean A (fun a => mean (Library d A) (fun θ => g (changeAt i a θ))) := by
      simp_rw [invariant]
      exact (mean_const _ _).symm
    _ = mean (Library d A) (fun θ => mean A (fun a => g (changeAt i a θ))) := mean_comm _
    _ = _ := by
      apply mean_congr
      intro θ
      by_cases h : seen (run ask θ k) i
      · have hh : ∀ a : A, seen (run ask (changeAt i a θ) k) i :=
          fun a => (seen_changeAt ask θ i a k).mpr h
        simp [g, h, hh, mean_const]
      · have hg (a : A) : g (changeAt i a θ) =
            f (run ask θ k) * bit (θ i + a = guess (run ask θ k)) := by
          dsimp only [g]
          rw [run_changeAt ask θ i a k h, if_neg h, changeAt_apply]
          simp
        rw [funext hg, if_neg h, mean_const_mul]
        congr 1
        exact (mean_equiv (Equiv.addLeft (θ i))
          (fun a => bit (a = guess (run ask θ k)))).trans (probability_eq_single _)

def accuracy [Fintype A] [DecidableEq A] (p : Policy d A) (k : Nat) : ℝ :=
  mean (Library d A) (fun θ => mean (Fin d)
    (fun i => bit (θ i = p.predict (run p.ask θ k) i)))

def score [Fintype A] (r : Answers d A) (i : Fin d) : ℝ :=
  if seen r i then 1 else chance A

def curve (d k : Nat) (c : ℝ) : ℝ := c + (k : ℝ) / d * (1 - c)

theorem accuracy_le_oracle [AddGroup A] [Fintype A] [DecidableEq A]
    (p : Policy d A) (k : Nat) :
    accuracy p k ≤ mean (Library d A) (fun θ => mean (Fin d)
      (fun i => score (run p.ask θ k) i)) := by
  unfold accuracy
  rw [mean_comm, mean_comm (fun θ i => score (run p.ask θ k) i)]
  apply mean_mono
  intro i
  calc
    _ ≤ mean (Library d A) (fun θ =>
      bit (seen (run p.ask θ k) i) + (if seen (run p.ask θ k) i then 0
        else (1 : ℝ) * bit (θ i = p.predict (run p.ask θ k) i))) := by
      apply mean_mono
      intro θ
      by_cases h : seen (run p.ask θ k) i
      · simp [bit, h]; split <;> norm_num
      · simp [bit, h]
    _ = _ := by
      rw [mean_add, unqueried_uniform p.ask k i (fun _ => 1) (fun r => p.predict r i)]
      rw [← mean_add]
      apply mean_congr
      intro θ
      by_cases h : seen (run p.ask θ k) i <;> simp [bit, score, h]

theorem mean_score [Fintype A] (hd : 0 < d) (r : Answers d A) :
    mean (Fin d) (score r) =
      curve d (Finset.univ.filter (seen r)).card (chance A) := by
  haveI : Nonempty (Fin d) := ⟨⟨0, hd⟩⟩
  have h : ∀ i, score r i = chance A + bit (seen r i) * (1 - chance A) := by
    intro i
    by_cases hi : seen r i <;> simp [score, bit, hi]
  rw [funext h, mean_add, mean_const, mean_mul_const, mean_bit_count, Fintype.card_fin, curve]

theorem seen_card_le_length (r : Answers d A) :
    (Finset.univ.filter (seen r)).card ≤ r.length := by
  classical
  have h : Finset.univ.filter (seen r) = (r.map Prod.fst).toFinset := by
    ext i
    simp [seen]
  rw [h]
  exact (List.toFinset_card_le _).trans (by simp)

theorem run_length (ask : Nat → Answers d A → Fin d) (θ : Library d A) (k) :
    (run ask θ k).length = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [run, ih]

theorem dispersed_label_upper [AddGroup A] [Fintype A] [DecidableEq A]
    (hd : 0 < d) (p : Policy d A) (k : Nat) :
    accuracy p k ≤ curve d k (chance A) := by
  apply (accuracy_le_oracle p k).trans
  calc
    _ ≤ mean (Library d A) (fun _ => curve d k (chance A)) := by
      apply mean_mono
      intro θ
      rw [mean_score hd]
      unfold curve
      apply add_le_add_left
      apply mul_le_mul_of_nonneg_right
      · apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
        exact_mod_cast (seen_card_le_length (run p.ask θ k)).trans_eq (run_length _ _ _)
      · have h : (1 : ℝ) ≤ Fintype.card A := by
          exact_mod_cast (Fintype.card_pos (α := A))
        unfold chance
        exact sub_nonneg.mpr (div_le_one (by positivity) |>.mpr h)
    _ = _ := mean_const _ _

def remember [Zero A] (i : Fin d) : Answers d A → A
  | [] => 0
  | (j,a) :: tail => if j = i then a else remember i tail

theorem remember_correct [Zero A] (ask : Nat → Answers d A → Fin d)
    (θ : Library d A) (k) (i) (h : seen (run ask θ k) i) :
    remember i (run ask θ k) = θ i := by
  induction k with
  | zero => simp [seen, run] at h
  | succ k ih =>
    rw [seen_succ] at h
    rcases h with h | h
    · simp [run, remember, h]
    · by_cases he : ask k (run ask θ k) = i
      · simp [run, remember, he]
      · simpa [run, remember, he] using ih h


-- Each positive-probability transcript has one completion per assignment
-- of its unseen coordinates. Uniform counting on the fiber is therefore
-- exactly the product of the uniform laws for the unseen coordinates.
def posteriorCompletions [Zero A] (ask : Nat → Answers d A → Fin d)
    (θ : Library d A) (k : Nat) :
    {φ : Library d A // run ask φ k = run ask θ k} ≃
      ({i : Fin d // ¬ seen (run ask θ k) i} → A) where
  toFun := fun φ i => φ.val i.val
  invFun := fun free =>
    let φ : Library d A := fun i => if h : ¬ seen (run ask θ k) i then free ⟨i,h⟩ else θ i
    ⟨φ, (run_congr ask θ φ k (by intro i hi; simp [φ, hi])).symm⟩
  left_inv := by
    intro φ
    apply Subtype.ext
    funext i
    by_cases hi : seen (run ask θ k) i
    · have hφ := remember_correct ask φ.val k i (φ.property.symm ▸ hi)
      rw [φ.property, remember_correct ask θ k i hi] at hφ
      simpa [hi] using hφ
    · simp [hi]
  right_inv := by
    intro free
    funext i
    simp [i.property]

def fixedPolicy [Zero A] (hd : 0 < d) : Policy d A :=
  ⟨fun t _ => ⟨t % d, Nat.mod_lt _ hd⟩, fun r i => remember i r⟩

theorem fixed_seen [Zero A] (hd : 0 < d) (θ : Library d A) (k : Nat) (hk : k ≤ d)
    (i : Fin d) : seen (run (fixedPolicy hd).ask θ k) i ↔ i.val < k := by
  induction k with
  | zero => simp [seen, run]
  | succ k ih =>
    rw [seen_succ, ih (by omega)]
    simp only [fixedPolicy, Fin.ext_iff, Nat.mod_eq_of_lt (show k < d by omega)]
    omega

theorem dispersed_label_attained [AddGroup A] [Fintype A] [DecidableEq A]
    (hd : 0 < d) (k : Nat) (hk : k ≤ d) :
    accuracy (fixedPolicy (A := A) hd) k = curve d k (chance A) := by
  let p : Policy d A := fixedPolicy hd
  change accuracy p k = _
  have fixed : ∀ θ i, seen (run p.ask θ k) i ↔ i.val < k := fun θ i => fixed_seen hd θ k hk i
  have h : accuracy p k = mean (Library d A) (fun θ => mean (Fin d)
      (fun i => score (run p.ask θ k) i)) := by
    unfold accuracy
    rw [mean_comm, mean_comm (fun θ i => score (run p.ask θ k) i)]
    apply mean_congr
    intro i
    calc
      _ = mean (Library d A) (fun θ =>
          bit (seen (run p.ask θ k) i) + (if seen (run p.ask θ k) i then 0
            else (1 : ℝ) * bit (θ i = p.predict (run p.ask θ k) i))) := by
        apply mean_congr
        intro θ
        by_cases hs : seen (run p.ask θ k) i
        · have he : p.predict (run p.ask θ k) i = θ i := remember_correct _ _ _ _ hs
          simp [bit, hs, he]
        · simp [bit, hs]
      _ = _ := by
        rw [mean_add, unqueried_uniform p.ask k i (fun _ => 1) (fun r => p.predict r i), ← mean_add]
        apply mean_congr
        intro θ
        by_cases hs : seen (run p.ask θ k) i <;> simp [bit, score, hs]
  rw [h]
  calc
    _ = mean (Library d A) (fun _ => curve d k (chance A)) := by
      apply mean_congr
      intro θ
      rw [mean_score hd]
      congr 1
      let e : {i : Fin d // i ∈ Finset.univ.filter (seen (run p.ask θ k))} ≃ Fin k :=
        { toFun := fun i => ⟨i.val.val, (fixed _ _).mp ((Finset.mem_filter.mp i.property).2)⟩
          invFun := fun i => ⟨⟨i.val, i.isLt.trans_le hk⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, (fixed _ _).mpr i.isLt⟩⟩
          left_inv := by intro i; rfl
          right_inv := by intro i; rfl }
      rw [← Fintype.card_coe]
      exact (Fintype.card_congr e).trans (Fintype.card_fin k)
    _ = _ := mean_const _ _

-- The oracle answer and the test answer can be relabeled by an arbitrary
-- bijection revealed after training. Subtraction and the inverse relabeling
-- turn either a labeled example or a predicted output into a mechanism.
def taskAnswer [Add A] (relabel : A ≃ A) (θ : Library d A) (i : Fin d) (x : A) : A :=
  relabel (x + θ i)

theorem task_correct_iff [AddCommGroup A] (relabel : A ≃ A)
    (θ : Library d A) (i : Fin d) (x y : A) :
    taskAnswer relabel θ i x = y ↔ θ i = relabel.symm y - x := by
  constructor
  · intro h
    rw [← h]
    simp [taskAnswer, add_sub_cancel_left]
  · intro h
    unfold taskAnswer
    rw [h, add_comm x, sub_add_cancel, relabel.apply_symm_apply]

end
end RSE.Latent
