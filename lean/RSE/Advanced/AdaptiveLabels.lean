import RSE.Advanced.Posterior
import Mathlib.Data.Fintype.Powerset
import Mathlib.Data.Fintype.Card

open scoped BigOperators

namespace RSE.Advanced

open Latent

noncomputable section

def complete (S : Finset (Fin d)) (base free : Library d A) : Library d A :=
  fun i => if i ∈ S then base i else free i

def acquired (S : Finset (Fin d)) (r : Answers d A) : Finset (Fin d) :=
  S ∪ (r.map Prod.fst).toFinset

theorem mem_acquired (S : Finset (Fin d)) (r : Answers d A) (i : Fin d) :
    i ∈ acquired S r ↔ i ∈ S ∨ seen r i := by simp [acquired, seen]

theorem adaptive_query_posterior (S : Finset (Fin d))
    (ask : Nat → Answers d A → Fin d) (k : Nat) (θ φ : Library d A)
    (h : Compatible (acquired S (run ask θ k)) θ φ) :
    run ask θ k = run ask φ k :=
  run_congr _ _ _ _ fun i hi => h i ((mem_acquired _ _ _).mpr (Or.inr hi))

theorem complete_changeAt [AddGroup A] (S : Finset (Fin d)) (base free : Library d A)
    (i : Fin d) (a : A) (hi : i ∉ S) :
    complete S base (changeAt i a free) = changeAt i a (complete S base free) := by
  funext j
  by_cases h : j = i
  · subst j
    simp [complete, changeAt_apply, hi]
  · simp [complete, changeAt_apply, h]

def coveredWeight (w : Fin d → ℝ) (S : Finset (Fin d)) : ℝ := ∑ i ∈ S, w i

theorem coveredWeight_mono (w : Fin d → ℝ) (hw : ∀ i, 0 ≤ w i)
    {S T : Finset (Fin d)} (h : S ⊆ T) : coveredWeight w S ≤ coveredWeight w T :=
  Finset.sum_le_sum_of_subset_of_nonneg h (fun i _ _ => hw i)

def choices (S : Finset (Fin d)) (k : Nat) :=
  {T : Finset (Fin d) // Disjoint S T ∧ T.card ≤ k}

instance (S : Finset (Fin d)) (k : Nat) : Nonempty (choices S k) :=
  ⟨⟨∅, by simp⟩⟩

noncomputable instance (S : Finset (Fin d)) (k : Nat) : Fintype (choices S k) := by
  classical
  unfold choices
  infer_instance

def topSet (w : Fin d → ℝ) (S : Finset (Fin d)) (k : Nat) : choices S k :=
  best (fun t => coveredWeight w t.val)

def topKWeight (w : Fin d → ℝ) (S : Finset (Fin d)) (k : Nat) : ℝ :=
  coveredWeight w (topSet w S k).val

def weightedOpt (c : ℝ) (w : Fin d → ℝ) (S : Finset (Fin d)) (k : Nat) : ℝ :=
  c + (1-c) * (coveredWeight w S + topKWeight w S k)

def weightedAccuracy [Fintype A] [DecidableEq A] (S : Finset (Fin d)) (base : Library d A)
    (w : Fin d → ℝ) (p : Policy d A) (k : Nat) : ℝ :=
  mean (Library d A) fun free =>
    let θ := complete S base free
    ∑ i, w i * bit (θ i = p.predict (run p.ask θ k) i)

theorem acquired_gain_le (S : Finset (Fin d)) (w : Fin d → ℝ)
    (r : Answers d A) (k : Nat) (hr : r.length ≤ k) :
    coveredWeight w (acquired S r) ≤ coveredWeight w S + topKWeight w S k := by
  classical
  let T := (r.map Prod.fst).toFinset \ S
  have hT : Disjoint S T := Finset.disjoint_left.mpr fun i hi hT => (Finset.mem_sdiff.mp hT).2 hi
  have hc : T.card ≤ k :=
    (Finset.card_le_card Finset.sdiff_subset).trans ((List.toFinset_card_le _).trans
      (by simpa using hr))
  have he : acquired S r = S ∪ T := by
    ext i
    simp [T, acquired]
  rw [he, coveredWeight, Finset.sum_union hT]
  exact add_le_add_left (best_ge (fun t : choices S k => coveredWeight w t.val) ⟨T,hT,hc⟩) _

theorem unqueried_complete [AddCommGroup A] [Fintype A] [DecidableEq A]
    (S : Finset (Fin d)) (base : Library d A) (p : Policy d A) (k : Nat) (i : Fin d) :
    mean (Library d A) (fun free =>
      let θ := complete S base free
      let r := run p.ask θ k
      if i ∈ acquired S r then 0 else bit (θ i = p.predict r i)) =
    mean (Library d A) (fun free =>
      if i ∈ acquired S (run p.ask (complete S base free) k) then 0 else chance A) := by
  by_cases hi : i ∈ S
  · have he (free : Library d A) : i ∈ acquired S (run p.ask (complete S base free) k) :=
      (mem_acquired _ _ _).mpr (Or.inl hi)
    simp [he]
  · let f : Library d A → ℝ := fun free =>
      let θ := complete S base free
      let r := run p.ask θ k
      if i ∈ acquired S r then 0 else bit (θ i = p.predict r i)
    change mean (Library d A) f = _
    calc
      _ = mean A (fun a => mean (Library d A) (fun free => f (changeAt i a free))) := by
        simp_rw [fun a => mean_equiv (changeAt i a) f]
        exact (mean_const _ _).symm
      _ = mean (Library d A) (fun free => mean A (fun a => f (changeAt i a free))) := mean_comm _
      _ = _ := by
        apply mean_congr
        intro free
        let θ := complete S base free
        have he (a : A) := complete_changeAt S base free i a hi
        by_cases hs : seen (run p.ask θ k) i
        · have hh (a : A) : i ∈ acquired S (run p.ask (complete S base (changeAt i a free)) k) := by
            rw [he a, mem_acquired]
            exact Or.inr ((seen_changeAt p.ask θ i a k).mpr hs)
          have hh' : i ∈ acquired S (run p.ask (complete S base free) k) :=
            (mem_acquired _ _ _).mpr (Or.inr hs)
          simp [f, hh, hh', mean_const]
        · have hh' : i ∉ acquired S (run p.ask (complete S base free) k) := by
            rw [mem_acquired]; exact not_or_intro hi hs
          have hg (a : A) : f (changeAt i a free) = bit (θ i + a = p.predict (run p.ask θ k) i) := by
            dsimp only [f]
            rw [he a, run_changeAt p.ask θ i a k hs, if_neg hh', changeAt_apply]
            rw [if_pos rfl]
          rw [funext hg, if_neg hh']
          exact (mean_equiv (Equiv.addLeft (θ i))
            (fun a => bit (a = p.predict (run p.ask θ k) i))).trans (probability_eq_single _)

theorem weighted_accuracy_decomposition [AddCommGroup A] [Fintype A] [DecidableEq A]
    (S : Finset (Fin d)) (base : Library d A) (w : Fin d → ℝ) (p : Policy d A) (k : Nat) :
    weightedAccuracy S base w p k =
      mean (Library d A) (fun free =>
        let θ := complete S base free
        let r := run p.ask θ k
        ∑ i, w i * if i ∈ acquired S r then bit (θ i = p.predict r i) else chance A) := by
  unfold weightedAccuracy
  dsimp only []
  rw [mean_sum, mean_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [mean_const_mul, mean_const_mul]
  congr 1
  let f := fun free : Library d A =>
    let θ := complete S base free
    if i ∈ acquired S (run p.ask θ k) then bit (θ i = p.predict (run p.ask θ k) i) else 0
  let g := fun free : Library d A =>
    let θ := complete S base free
    if i ∈ acquired S (run p.ask θ k) then 0 else bit (θ i = p.predict (run p.ask θ k) i)
  let h := fun free : Library d A =>
    if i ∈ acquired S (run p.ask (complete S base free) k) then 0 else chance A
  calc
    _ = mean (Library d A) (fun x => f x + g x) := by
      apply mean_congr
      intro x
      dsimp only [f,g]
      split <;> simp_all
    _ = mean (Library d A) f + mean (Library d A) h := by
      rw [mean_add, show mean (Library d A) g = mean (Library d A) h from
        unqueried_complete S base p k i]
    _ = _ := by
      rw [← mean_add]
      apply mean_congr
      intro x
      dsimp only [f,h]
      split <;> simp_all

theorem weighted_partition (w : Fin d → ℝ) (ht : ∑ i, w i = 1)
    (S : Finset (Fin d)) (c : ℝ) :
    (∑ i, w i * if i ∈ S then 1 else c) = c + (1-c) * coveredWeight w S := by
  classical
  have he (i : Fin d) : w i * (if i ∈ S then 1 else c) =
      w i * c + (1-c) * (if i ∈ S then w i else 0) := by
    by_cases h : i ∈ S
    · simp only [h, if_true]; ring
    · simp only [h, if_false]; ring
  simp_rw [he]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ht, one_mul]
  congr 1
  rw [← Finset.sum_filter]
  have he' : Finset.univ.filter (fun i => i ∈ S) = S := by ext i; simp
  rw [he']
  rfl

theorem weighted_upper [AddCommGroup A] [Fintype A] [DecidableEq A]
    (S : Finset (Fin d)) (base : Library d A) (w : Fin d → ℝ)
    (hn : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (p : Policy d A) (k : Nat) :
    weightedAccuracy S base w p k ≤ weightedOpt (chance A) w S k := by
  rw [weighted_accuracy_decomposition, ← mean_const (Library d A) (weightedOpt _ w S k)]
  apply mean_mono
  intro free
  calc
    _ ≤ ∑ i, w i * (if i ∈ acquired S (run p.ask (complete S base free) k) then 1 else chance A) := by
      apply Finset.sum_le_sum
      intro i _
      apply mul_le_mul_of_nonneg_left _ (hn i)
      split <;> simp_all [bit_le_one]
    _ ≤ _ := by
      rw [weighted_partition w ht, weightedOpt]
      gcongr
      · have hc : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos (α := A)
        exact sub_nonneg.mpr ((div_le_one (card_pos_real A)).mpr hc)
      · exact acquired_gain_le S w _ k (run_length _ _ _).le

def queryPlan [Zero A] (fallback : Fin d) (S : Finset (Fin d)) (base : Library d A)
    (ls : List (Fin d)) : Policy d A :=
  ⟨fun k _ => (ls[k]?).getD fallback, fun r i => if i ∈ S then base i else remember i r⟩

theorem plan_lists_all [Zero A] (fallback : Fin d) (S : Finset (Fin d)) (base θ : Library d A)
    (ls : List (Fin d)) (k : Nat) :
    ∀ t < k, ∀ i, ls[t]? = some i → seen (run (queryPlan fallback S base ls).ask θ k) i := by
  induction k with
  | zero => intro t ht; omega
  | succ k ih =>
    intro t ht i hi
    rw [seen_succ]
    by_cases h : t < k
    · exact Or.inr (ih t h i hi)
    · have he : t = k := by omega
      subst t
      left
      simp [queryPlan, hi]

theorem weighted_queryPlan_attains [AddCommGroup A] [Fintype A] [DecidableEq A]
    (fallback : Fin d) (S : Finset (Fin d)) (base : Library d A) (w : Fin d → ℝ)
    (hn : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : Nat) :
    weightedAccuracy S base w (queryPlan fallback S base (topSet w S k).val.toList) k =
      weightedOpt (chance A) w S k := by
  classical
  let T := (topSet w S k).val
  let p := queryPlan fallback S base T.toList
  refine le_antisymm (weighted_upper S base w hn ht p k) ?_
  rw [weighted_accuracy_decomposition, ← mean_const (Library d A) (weightedOpt _ w S k)]
  apply mean_mono
  intro free
  let θ := complete S base free
  let r := run p.ask θ k
  have hsub : S ∪ T ⊆ acquired S r := by
    intro i hi
    rw [Finset.mem_union] at hi
    rw [mem_acquired]
    rcases hi with hs | ht'
    · exact Or.inl hs
    · apply Or.inr
      obtain ⟨t, hget⟩ := List.getElem?_of_mem (Finset.mem_toList.mpr ht')
      have hlt := (List.getElem?_eq_some_iff.mp hget).choose
      exact plan_lists_all fallback S base θ T.toList k t
        (hlt.trans_le (by simpa using (topSet w S k).property.2)) i hget
  have correct (i : Fin d) (hi : i ∈ acquired S r) : p.predict r i = θ i := by
    have h := (mem_acquired _ _ _).mp hi
    by_cases hs : i ∈ S
    · simp [p, queryPlan, θ, complete, hs]
    · have hr := remember_correct p.ask θ k i (h.resolve_left hs)
      simpa [p, queryPlan, hs] using hr
  have hc : 0 ≤ 1 - chance A := by
    have h : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos (α := A)
    exact sub_nonneg.mpr ((div_le_one (card_pos_real A)).mpr h)
  have hs : coveredWeight w (S ∪ T) = coveredWeight w S + topKWeight w S k :=
    Finset.sum_union (topSet w S k).property.1
  change weightedOpt (chance A) w S k ≤
    ∑ i, w i * (if i ∈ acquired S r then bit (θ i = p.predict r i) else chance A)
  have he (i : Fin d) :
      (if i ∈ acquired S r then bit (θ i = p.predict r i) else chance A) =
        if i ∈ acquired S r then 1 else chance A := by
    by_cases hi : i ∈ acquired S r <;> simp [hi, bit, correct]
  simp_rw [he]
  rw [weighted_partition w ht, weightedOpt, ← hs]
  exact add_le_add_left (mul_le_mul_of_nonneg_left (coveredWeight_mono w hn hsub) hc) _

theorem weighted_attained [AddCommGroup A] [Fintype A] [DecidableEq A]
    (fallback : Fin d) (S : Finset (Fin d)) (base : Library d A) (w : Fin d → ℝ)
    (hn : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : Nat) :
    ∃ p : Policy d A, weightedAccuracy S base w p k = weightedOpt (chance A) w S k := by
  exact ⟨_, weighted_queryPlan_attains fallback S base w hn ht k⟩

theorem weighted_topk_optimal [AddCommGroup A] [Fintype A] [DecidableEq A]
    (fallback : Fin d) (S : Finset (Fin d)) (base : Library d A) (w : Fin d → ℝ)
    (hn : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : Nat) :
    (∀ p : Policy d A, weightedAccuracy S base w p k ≤ weightedOpt (chance A) w S k) ∧
    (∃ p : Policy d A, weightedAccuracy S base w p k = weightedOpt (chance A) w S k) :=
  ⟨fun p => weighted_upper S base w hn ht p k, weighted_attained fallback S base w hn ht k⟩

theorem topK_monotone (w : Fin d → ℝ) (S : Finset (Fin d)) :
    Monotone (topKWeight w S) := by
  intro k l hk
  let t := topSet w S k
  exact best_ge (fun t : choices S l => coveredWeight w t.val)
    ⟨t.val,t.property.1,t.property.2.trans hk⟩

theorem topK_uniform_card (d : Nat) (S : Finset (Fin d)) (k : Nat) :
    topKWeight (fun _ : Fin d => 1 / (d : ℝ)) S k =
      (min k (d-S.card) : ℕ) / (d : ℝ) := by
  classical
  let w : Fin d → ℝ := fun _ => 1 / (d : ℝ)
  let t := topSet w S k
  have hc : (Sᶜ).card = d-S.card := by rw [Finset.card_compl, Fintype.card_fin]
  have hsub : t.val ⊆ Sᶜ := fun i hi =>
    Finset.mem_compl.mpr (fun hs => (Finset.disjoint_left.mp t.property.1) hs hi)
  have ht : t.val.card ≤ min k (d-S.card) :=
    le_min t.property.2 ((Finset.card_le_card hsub).trans_eq hc)
  obtain ⟨U,hU,hu⟩ := Finset.exists_subset_card_eq (s := Sᶜ)
    (show min k (d-S.card) ≤ (Sᶜ).card by rw [hc]; exact min_le_right _ _)
  have hdis : Disjoint S U :=
    Finset.disjoint_left.mpr fun i hi hui => (Finset.mem_compl.mp (hU hui)) hi
  have hopt := best_ge (fun t : choices S k => coveredWeight w t.val)
    ⟨U,hdis,hu.trans_le (min_le_left _ _)⟩
  have hweight (T : Finset (Fin d)) : coveredWeight w T = (T.card : ℝ) / d := by
    simp [coveredWeight,w,div_eq_mul_inv]
  change coveredWeight w t.val = _
  rw [hweight]
  apply le_antisymm (div_le_div_of_nonneg_right (Nat.cast_le.mpr ht) (Nat.cast_nonneg _))
  change coveredWeight w U ≤ coveredWeight w t.val at hopt
  rw [hweight, hweight, hu] at hopt
  exact hopt

theorem uniform_positive_part_formula (d : Nat) (hd : 0 < d) (c : ℝ)
    (S : Finset (Fin d)) (k : Nat) :
    weightedOpt c (fun _ : Fin d => 1 / (d : ℝ)) S k =
      1 - (1-c) * (↑(d-S.card-k) : ℝ) / d := by
  have hd' : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  have h : S.card + min k (d-S.card) + (d-S.card-k) = d := by
    have hs : S.card ≤ d := by simpa using (Finset.card_le_univ S)
    by_cases hk : k ≤ d-S.card
    · rw [min_eq_left hk]; omega
    · rw [min_eq_right (le_of_not_ge hk)]; omega
  have hr : (S.card : ℝ) + (min k (d-S.card) : ℕ) + (↑(d-S.card-k) : ℝ) = d := by
    exact_mod_cast h
  rw [weightedOpt, topK_uniform_card d S k]
  have hw : coveredWeight (fun _ : Fin d => 1 / (d : ℝ)) S = (S.card : ℝ)/d := by
    simp [coveredWeight, div_eq_mul_inv]
  rw [hw]
  field_simp
  push_cast at hr
  linear_combination (1-c) * hr

theorem label_marginal_diminishing_returns (w : Fin d → ℝ) (S : Finset (Fin d)) (k : Nat) :
    topKWeight w S (k+2) + topKWeight w S k ≤ 2 * topKWeight w S (k+1) := by
  classical
  let A := topSet w S k
  let B := topSet w S (k+2)
  by_cases hb : B.val.card ≤ k+1
  · have hB := best_ge (fun t : choices S (k+1) => coveredWeight w t.val)
      ⟨B.val,B.property.1,hb⟩
    have hA := topK_monotone w S (show k ≤ k+1 by omega)
    change topKWeight w S (k+2) ≤ topKWeight w S (k+1) at hB
    linarith
  · have hnot : ¬ B.val ⊆ A.val := by
      intro hs
      have h := (Finset.card_le_card hs).trans A.property.2
      omega
    obtain ⟨i, hi, hia⟩ := Finset.not_subset.mp hnot
    have hdi : i ∉ S := fun hs => (Finset.disjoint_left.mp B.property.1) hs hi
    have hdA : Disjoint S (insert i A.val) := Finset.disjoint_left.mpr (by
      intro x hx hn
      rcases Finset.mem_insert.mp hn with rfl | hm
      · exact hdi hx
      · exact (Finset.disjoint_left.mp A.property.1) hx hm)
    have hdB : Disjoint S (B.val.erase i) :=
      Disjoint.mono_right (Finset.erase_subset _ _) B.property.1
    have ha' : (insert i A.val).card ≤ k+1 := by
      rw [Finset.card_insert_of_not_mem hia]
      exact Nat.succ_le_succ A.property.2
    have hb' : (B.val.erase i).card ≤ k+1 := by
      rw [Finset.card_erase_of_mem hi]
      have := B.property.2
      omega
    have hA := best_ge (fun t : choices S (k+1) => coveredWeight w t.val)
      ⟨insert i A.val,hdA,ha'⟩
    have hB := best_ge (fun t : choices S (k+1) => coveredWeight w t.val)
      ⟨B.val.erase i,hdB,hb'⟩
    change coveredWeight w (insert i A.val) ≤ topKWeight w S (k+1) at hA
    change coveredWeight w (B.val.erase i) ≤ topKWeight w S (k+1) at hB
    have heA : coveredWeight w (insert i A.val) = w i + topKWeight w S k :=
      Finset.sum_insert hia
    have heB : coveredWeight w (B.val.erase i) + w i = topKWeight w S (k+2) :=
      Finset.sum_erase_add _ _ hi
    rw [heA] at hA
    linarith

theorem expected_label_accuracy_exact [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype T]
    (priorT : Law T) (S : T → Finset (Fin d)) (base : T → Library d A)
    (fallback : Fin d) (w : Fin d → ℝ) (hn : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : Nat) :
    let optimum := expect priorT (fun t => weightedOpt (chance A) w (S t) k)
    (∀ policy : T → Policy d A,
      expect priorT (fun t => weightedAccuracy (S t) (base t) w (policy t) k) ≤ optimum) ∧
    ∃ policy : T → Policy d A,
      expect priorT (fun t => weightedAccuracy (S t) (base t) w (policy t) k) = optimum := by
  refine ⟨fun policy => expect_mono _ (fun t => weighted_upper _ _ w hn ht (policy t) k), ?_⟩
  choose p hp using fun t => weighted_attained fallback (S t) (base t) w hn ht k
  exact ⟨p, congrArg (expect priorT) (funext hp)⟩

end
end RSE.Advanced
