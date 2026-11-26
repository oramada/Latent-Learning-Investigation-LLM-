import RSE.DelayedTransfer
import Mathlib.Algebra.Order.Floor.Semiring
import Mathlib.Algebra.Order.Archimedean.Basic
import Mathlib.Algebra.Order.Floor.Ring

namespace RSE.Latent

noncomputable section

def learnerAccuracy [Add A] [Fintype A] [DecidableEq A]
    (arm : Arm) (w : Nat) {n : Nat} {Seed : Type*} [Fintype Seed]
    (make : Transcript n d A → Seed → Policy d A) (k : Nat) : ℝ :=
  mean (Fin n → Start d) (fun s => mean (Library d A) (fun θ =>
    mean (Fin n → Library d A) (fun x => mean Seed (fun seed =>
      mean (Fin d) (fun i =>
        let p := make (transcript arm w θ s x) seed
        bit (θ i = p.predict (run p.ask θ k) i))))))

theorem dispersed_adaptive_upper [AddCommGroup A] [Fintype A] [DecidableEq A]
    (hd : 0 < d) (w : Nat) {n : Nat} {Seed : Type*} [Fintype Seed] [Nonempty Seed]
    (make : Transcript n d A → Seed → Policy d A) (k : Nat) :
    learnerAccuracy .dispersed w make k ≤ curve d k (chance A) := by
  unfold learnerAccuracy
  calc
    _ = mean (Fin n → Start d) (fun s => mean (Fin n → Library d A) (fun x =>
        mean Seed (fun seed => accuracy (make (transcript .dispersed w 0 s x) seed) k))) := by
      apply mean_congr
      intro s
      calc
        _ = mean (Library d A) (fun θ =>
            mean (Fin n → Library d A) (fun x => mean Seed (fun seed =>
              mean (Fin d) (fun i =>
                let p := make (transcript .dispersed w 0 s x) seed
                bit (θ i = p.predict (run p.ask θ k) i))))) := by
          apply mean_congr
          intro θ
          exact dispersed_transcript_independent w θ s (fun t =>
            mean Seed (fun seed => mean (Fin d) (fun i =>
              let p := make t seed
              bit (θ i = p.predict (run p.ask θ k) i))))
        _ = _ := by
          rw [mean_comm]
          apply mean_congr
          intro x
          rw [mean_comm]
          rfl
    _ ≤ _ := by
      calc
        _ ≤ mean (Fin n → Start d) (fun _ : Fin n → Start d =>
            mean (Fin n → Library d A) (fun _ : Fin n → Library d A =>
              mean Seed (fun _ : Seed => curve d k (chance A)))) := by
          apply mean_mono
          intro s
          apply mean_mono
          intro x
          apply mean_mono
          intro seed
          exact dispersed_label_upper hd _ _
        _ = _ := by simp only [mean_const]

theorem independent_policy_accuracy [AddGroup A] [Fintype A] [DecidableEq A]
    (arm : Arm) (w k n : Nat) (p : Policy d A) :
    learnerAccuracy (Seed := Unit) arm w (n := n) (fun _ _ => p) k = accuracy p k := by
  simp only [learnerAccuracy, mean_const, accuracy]

def localPolicy [AddCommGroup A] (hd : 0 < d) (w : Nat) (t : Transcript n d A) (g : A) :
    Policy d A :=
  ⟨fun _ _ => ⟨0, hd⟩, fun _ i =>
    if h : ∃ j, pairHit w (t j).1 i then
      let (x,y) := (t (Classical.choose h)).2 i
      y.getD 0 - x.getD 0
    else g⟩

theorem local_prediction [AddCommGroup A] (hd : 0 < d) (w : Nat) (θ : Library d A)
    (s : Fin n → Start d) (x : Fin n → Library d A) (g : A) (i : Fin d) :
    (localPolicy hd w (transcript .local w θ s x) g).predict [] i =
      if missed w s i then g else θ i := by
  classical
  unfold localPolicy
  by_cases he : ∃ j, pairHit w (s j) i
  · have hm : ¬ missed w s i := fun h => h (Classical.choose he) (Classical.choose_spec he)
    change (if h : ∃ j, pairHit w (s j) i then _ else g) = _
    rw [dif_pos he, if_neg hm]
    exact local_pair_recovers_mechanism w _ θ _ i
      (Classical.choose_spec he).1 (Classical.choose_spec he).2
  · have hm : missed w s i := fun j hj => he ⟨j, hj⟩
    change (if h : ∃ j, pairHit w (s j) i then _ else g) = _
    rw [dif_neg he, if_pos hm]

theorem local_zero_label_accuracy [AddCommGroup A] [Fintype A] [DecidableEq A]
    (hd : 0 < d) (w n : Nat) :
    learnerAccuracy .local w (n := n) (localPolicy (A := A) hd w) 0 =
      mean (Fin d) (fun i => 1 - (1 - chance A) * (1 - pHit w i)^n) := by
  haveI : Nonempty (Fin d) := ⟨⟨0, hd⟩⟩
  unfold learnerAccuracy
  have hm : ∀ (s : Fin n → Start d) (θ : Library d A) (x : Fin n → Library d A),
      mean A (fun seed => mean (Fin d) (fun i => bit (θ i =
        (localPolicy hd w (transcript .local w θ s x) seed).predict [] i))) =
      mean (Fin d) (fun i => 1 + bit (missed w s i) * (-(1 - chance A))) := by
    intro s θ x
    rw [mean_comm]
    apply mean_congr
    intro i
    simp_rw [local_prediction]
    by_cases h : missed w s i
    · simp only [if_pos h, bit, one_mul, neg_sub, add_sub_cancel_left]
      have he : (fun g : A => if θ i = g then (1 : ℝ) else 0) =
          (fun g : A => bit (g = θ i)) := by
        funext g
        simp [bit, eq_comm]
      rw [he]
      rw [show 1 + (chance A - 1) = chance A by ring]
      exact probability_eq_single (θ i)
    · simp [h, bit, mean_const]
  change mean (Fin n → Start d) (fun s => mean (Library d A) (fun θ =>
    mean (Fin n → Library d A) (fun x => mean A (fun seed =>
      mean (Fin d) (fun i => bit (θ i =
        (localPolicy hd w (transcript .local w θ s x) seed).predict [] i)))))) = _
  simp_rw [hm, mean_const]
  rw [mean_comm]
  apply mean_congr
  intro i
  rw [mean_add, mean_const, mean_mul_const]
  rw [show mean (Fin n → Start d) (fun s => bit (missed w s i)) =
    (1 - pHit w i)^n from iid_missed w i n]
  ring

theorem chance_le_one (A : Type*) [Fintype A] [Nonempty A] : chance A ≤ 1 := by
  unfold chance
  apply (div_le_one (card_pos_real A)).mpr
  exact_mod_cast Fintype.card_pos (α := A)

theorem local_zero_label_accuracy_bound [AddCommGroup A] [Fintype A] [DecidableEq A]
    (hd : 0 < d) (w n : Nat) :
    1 - (1 - chance A) * (1 - minHit w d hd)^n ≤
      learnerAccuracy .local w (n := n) (localPolicy (A := A) hd w) 0 := by
  haveI : Nonempty (Fin d) := ⟨⟨0, hd⟩⟩
  rw [local_zero_label_accuracy, ← mean_const (Fin d) (1 - (1 - chance A) * (1 - minHit w d hd)^n)]
  apply mean_mono
  intro i
  apply sub_le_sub_left
  apply mul_le_mul_of_nonneg_left
  · exact pow_le_pow_left₀ (sub_nonneg.mpr (pHit_le_one w i))
      (sub_le_sub_left (minHit_le w d hd i) 1) _
  · exact sub_nonneg.mpr (chance_le_one A)

theorem local_finite_exposure [AddCommGroup A] [Fintype A] [DecidableEq A]
    (hd : 0 < d) (w : Nat) (hw : 2 ≤ w) (a : ℝ) (ha : a < 1) :
    ∃ n, ∀ m ≥ n, a ≤ learnerAccuracy .local w (n := m) (localPolicy (A := A) hd w) 0 := by
  let r := 1 - minHit w d hd
  have h0 : 0 ≤ r :=
    sub_nonneg.mpr ((minHit_le w d hd ⟨0, hd⟩).trans (pHit_le_one w _))
  have h1 : r < 1 := by dsimp [r]; linarith [minHit_pos w hw d hd]
  obtain ⟨n, hn⟩ := exists_pow_lt_of_lt_one (sub_pos.mpr ha) h1
  refine ⟨n, fun m hm => ?_⟩
  apply le_trans _ (local_zero_label_accuracy_bound (A := A) hd w m)
  have hp : r^m ≤ r^n := pow_le_pow_of_le_one h0 h1.le hm
  have hc : (1 - chance A) * r^m ≤ r^m := by
    apply mul_le_of_le_one_left (pow_nonneg h0 _)
    exact sub_le_self _ (by unfold chance; positivity)
  change a ≤ 1 - (1 - chance A) * r^m
  linarith

theorem scheduled_local_recovery [AddCommGroup A] (hd : 0 < d) (w : Nat) (hw : 2 ≤ w)
    (θ : Library d A) (masks : Fin d → Library d A) (guess : A) :
    (localPolicy hd w (transcript .local w θ pairStart masks) guess).predict [] = θ := by
  funext i
  rw [local_prediction]
  exact if_neg (fun h => h i (local_pair_hit w hw i))

theorem local_min_hit_exact (w : Nat) (hw : 2 ≤ w) (d : Nat) (hd : 0 < d) :
    minHit w d hd = 1 / (2*(d : ℝ)+1) := by
  let origin : Fin d := ⟨0, hd⟩
  have lower (i : Fin d) : 1 / (Fintype.card (Start d) : ℝ) ≤ pHit w i := by
    rw [← probability_eq_single (pairStart i)]
    apply mean_mono
    intro s
    by_cases h : s = pairStart i
    · subst s
      simp [bit, local_pair_hit w hw i, pairHit]
    · exact (show bit (s = pairStart i) = 0 from if_neg h).symm ▸ bit_nonneg (pairHit w s i)
  have originProb : pHit w origin = 1 / (Fintype.card (Start d) : ℝ) := by
    rw [← probability_eq_single (pairStart origin)]
    apply mean_congr
    intro s
    apply bit_congr
    change pairHit w s origin ↔ s = pairStart origin
    rw [pairHit_iff, Fin.ext_iff]
    simp [origin, pairStart, show 2 - w = 0 by omega]
  have hb : minHit w d hd = 1 / (Fintype.card (Start d) : ℝ) := by
    apply le_antisymm ((minHit_le w d hd origin).trans_eq originProb)
    unfold minHit
    apply Finset.le_min'
    intro p hp
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hp
    exact lower i
  simpa using hb

def labelThreshold (d : Nat) (c a : ℝ) : Nat := ⌈(d : ℝ) * (a - c) / (1 - c)⌉₊

theorem labelThreshold_iff (hd : 0 < d) {c a : ℝ} (hc : c < 1) (k : Nat) :
    labelThreshold d c a ≤ k ↔ a ≤ curve d k c := by
  have h : (0 : ℝ) < d := by exact_mod_cast hd
  rw [labelThreshold, Nat.ceil_le, div_le_iff₀ (sub_pos.mpr hc)]
  unfold curve
  rw [← sub_le_iff_le_add', div_mul_eq_mul_div, le_div_iff₀ h]
  rw [mul_comm (a - c)]

theorem labelThreshold_range (hd : 0 < d) {c a : ℝ} (hc : c < 1) (ha : a ≤ 1) :
    labelThreshold d c a ≤ d := by
  apply (labelThreshold_iff hd hc d).mpr
  have h : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  simpa [curve, h] using ha

theorem labelThreshold_linear (d : Nat) (c a : ℝ) :
    (d : ℝ) * (a - c) / (1 - c) ≤ labelThreshold d c a :=
  Nat.le_ceil _

theorem linear_label_gap (d : Nat) {c a : ℝ} (hc : c < 1) (ha : c < a) :
    let coefficient := (a - c) / (1 - c)
    0 < coefficient ∧
      (d : ℝ) * coefficient ≤ labelThreshold d c a ∧
      (labelThreshold d c a : ℝ) < (d : ℝ) * coefficient + 1 := by
  have hp : 0 < (a - c) / (1 - c) :=
    div_pos (sub_pos.mpr ha) (sub_pos.mpr hc)
  refine ⟨hp, ?_, ?_⟩
  · rw [← mul_div_assoc]
    exact labelThreshold_linear d c a
  · rw [← mul_div_assoc]
    exact Nat.ceil_lt_add_one (div_nonneg (mul_nonneg (Nat.cast_nonneg _) (sub_nonneg.mpr ha.le))
      (sub_nonneg.mpr hc.le))

theorem labelThreshold_at_or_below_chance (hd : 0 < d) {c a : ℝ}
    (hc : c < 1) (ha : a ≤ c) : labelThreshold d c a = 0 := by
  apply Nat.eq_zero_of_le_zero
  exact (labelThreshold_iff hd hc 0).mpr (by simpa [curve] using ha)

theorem labelThreshold_perfect (d : Nat) {c : ℝ}
    (hc : c < 1) : labelThreshold d c 1 = d := by
  unfold labelThreshold
  rw [mul_div_cancel_right₀ _ (sub_ne_zero.mpr hc.ne.symm)]
  exact Nat.ceil_natCast d

theorem dispersed_label_threshold [AddCommGroup A] [Fintype A] [DecidableEq A]
    (hd : 0 < d) (hc : chance A < 1) (w n k : Nat) (hk : k ≤ d) (a : ℝ) :
    (∃ make : Transcript n d A → Unit → Policy d A,
      a ≤ learnerAccuracy .dispersed w make k) ↔ labelThreshold d (chance A) a ≤ k := by
  rw [labelThreshold_iff hd hc k]
  constructor
  · rintro ⟨make, hm⟩
    exact hm.trans (dispersed_adaptive_upper hd w make k)
  · intro h
    refine ⟨fun _ _ => fixedPolicy hd, ?_⟩
    rw [independent_policy_accuracy, dispersed_label_attained hd k hk]
    exact h


structure TaskPolicy (d : Nat) (A : Type*) where
  query : Nat → Answers d A → Fin d × A
  predict : Answers d A → Fin d → A → A

def TaskPolicy.asMechanism [AddCommGroup A] (p : TaskPolicy d A) (relabel : A ≃ A) (x : A) :
    Policy d A :=
  ⟨fun k r => (p.query k r).1, fun r i => relabel.symm (p.predict r i x) - x⟩

def taskAccuracy [AddCommGroup A] [Fintype A] [DecidableEq A]
    (arm : Arm) (w : Nat) {n : Nat} {Seed : Type*} [Fintype Seed]
    (relabel : A ≃ A) (make : Transcript n d A → Seed → TaskPolicy d A) (k : Nat) : ℝ :=
  mean (Fin n → Start d) (fun s => mean (Library d A) (fun θ =>
    mean (Fin n → Library d A) (fun masks => mean Seed (fun seed =>
      mean (Fin d × A) (fun test =>
        let p := make (transcript arm w θ s masks) seed
        let labels := run (fun t r => (p.query t r).1) θ k
        bit (taskAnswer relabel θ test.1 test.2 = p.predict labels test.1 test.2))))))

theorem taskAccuracy_relabeling [AddCommGroup A] [Fintype A] [DecidableEq A]
    (arm : Arm) (w : Nat) {n : Nat} {Seed : Type*} [Fintype Seed]
    (relabel : A ≃ A) (make : Transcript n d A → Seed → TaskPolicy d A) (k : Nat) :
    taskAccuracy arm w relabel make k = mean A (fun x =>
      learnerAccuracy arm w (fun t seed => (make t seed).asMechanism relabel x) k) := by
  unfold taskAccuracy learnerAccuracy
  rw [mean_comm (α := A) (β := Fin n → Start d)]
  apply mean_congr
  intro s
  rw [mean_comm (α := A) (β := Library d A)]
  apply mean_congr
  intro θ
  rw [mean_comm (α := A) (β := Fin n → Library d A)]
  apply mean_congr
  intro masks
  rw [mean_comm (α := A) (β := Seed)]
  apply mean_congr
  intro seed
  let p := make (transcript arm w θ s masks) seed
  let answer (i : Fin d) (x : A) :=
    bit (taskAnswer relabel θ i x = p.predict (run (fun t r => (p.query t r).1) θ k) i x)
  change mean (Fin d × A) (fun test => answer test.1 test.2) = _
  rw [mean_prod answer, mean_comm (α := A) (β := Fin d)]
  apply mean_congr
  intro i
  apply mean_congr
  intro x
  dsimp only [TaskPolicy.asMechanism]
  exact bit_congr (task_correct_iff _ _ _ _ _)

theorem delayed_objective_upper [AddCommGroup A] [Fintype A] [DecidableEq A]
    (hd : 0 < d) (w : Nat) {n : Nat} {Seed : Type*} [Fintype Seed] [Nonempty Seed]
    (relabel : A ≃ A) (make : Transcript n d A → Seed → TaskPolicy d A) (k : Nat) :
    taskAccuracy .dispersed w relabel make k ≤ curve d k (chance A) := by
  rw [taskAccuracy_relabeling, ← mean_const A (curve d k (chance A))]
  exact mean_mono fun x => dispersed_adaptive_upper hd w
    (fun t seed => (make t seed).asMechanism relabel x) k

def Policy.asTask [AddCommGroup A] (p : Policy d A) (relabel : A ≃ A) : TaskPolicy d A :=
  ⟨fun t r => (p.ask t r, 0), fun r i x => relabel (x + p.predict r i)⟩

theorem delayed_objective_preserves_accuracy [AddCommGroup A] [Fintype A] [DecidableEq A]
    (arm : Arm) (w : Nat) {n : Nat} {Seed : Type*} [Fintype Seed]
    (relabel : A ≃ A) (make : Transcript n d A → Seed → Policy d A) (k : Nat) :
    taskAccuracy arm w relabel (fun t seed => (make t seed).asTask relabel) k =
      learnerAccuracy arm w make k := by
  rw [taskAccuracy_relabeling]
  have he (x : A) (t : Transcript n d A) (seed : Seed) :
      ((make t seed).asTask relabel).asMechanism relabel x = make t seed := by
    cases make t seed
    simp [Policy.asTask, TaskPolicy.asMechanism, add_sub_cancel_left]
  simp_rw [he, mean_const]

theorem information_equivalent_latent_label_separation
    (q d w : Nat) (hq : 2 ≤ q) (hd : 0 < d) (hw : 2 ≤ w)
    (a : ℝ) (ha : a < 1) (hchance : 1 / (q : ℝ) < a) :
    letI : NeZero q := ⟨by omega⟩
    
    (∀ θ x : Library d (ZMod q),
      (document .local w θ x).Perm (document .dispersed w θ x) ∧
      decodeLibrary (document .local w θ x) = θ ∧
      decodeLibrary (document .dispersed w θ x) = θ) ∧
    (∃ n, ∀ m ≥ n,
      a ≤ learnerAccuracy .local w (n := m) (localPolicy (A := ZMod q) hd w) 0) ∧
    (∀ n k, k ≤ d →
      ((∃ make : Transcript n d (ZMod q) → Unit → Policy d (ZMod q),
        a ≤ learnerAccuracy .dispersed w make k) ↔ labelThreshold d (1 / (q : ℝ)) a ≤ k)) := by
  letI : NeZero q := ⟨by omega⟩
  have hc : chance (ZMod q) = 1 / (q : ℝ) := by simp [chance, ZMod.card]
  refine ⟨fun θ x => ⟨local_disperse_perm w θ x, full_document_recovers_library .local w θ x,
    full_document_recovers_library .dispersed w θ x⟩, local_finite_exposure hd w hw a ha, ?_⟩
  intro n k hk
  rw [← hc]
  exact dispersed_label_threshold hd ((hc ▸ hchance).trans ha) w n k hk a

end
end RSE.Latent
