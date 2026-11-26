import RSE.Advanced.DecisionProblem
import RSE.CausalComposition

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

-- Parents are indexed by Fin i. Equal earlier values on those parents
-- force the high-level update to agree at i.
theorem dag_local_commutation_implies_global (α : Nat → L → H)
    (low : Nat → L) (high : Nat → H)
    (equation : (i : Nat) → (Fin i → H) → H)
    (intervene : Nat → Option H)
    (highStep : ∀ i, high i = (intervene i).getD (equation i (fun j => high j.val)))
    (lowStep : ∀ i, α i (low i) =
      (intervene i).getD (equation i (fun j => α j.val (low j.val)))) :
    ∀ i, α i (low i) = high i := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    rw [highStep i, lowStep i]
    congr 2
    funext j
    exact ih j.val j.isLt

theorem sequential_intervention_closure (α : L → H) (lo : I → L → L) (hi : I → H → H)
    (reachable : L → Prop)
    (closed : ∀ i l, reachable l → reachable (lo i l))
    (compatible : ∀ i l, reachable l → α (lo i l) = hi i (α l))
    (schedule : List I) (initial : L) (h : reachable initial) :
    reachable (schedule.foldl (fun l i => lo i l) initial) ∧
      α (schedule.foldl (fun l i => lo i l) initial) =
        schedule.foldl (fun h i => hi i h) (α initial) := by
  induction schedule generalizing initial with
  | nil => exact ⟨h,rfl⟩
  | cons i tail ih =>
    simpa only [List.foldl_cons, compatible i initial h] using ih (lo i initial) (closed i initial h)

def FirstError (bad : Ω → Fin n → Prop) (ω : Ω) (i : Fin n) : Prop :=
  bad ω i ∧ ∀ j : Fin n, j < i → ¬ bad ω j

theorem first_error_exists (bad : Ω → Fin n → Prop) (ω : Ω) :
    (∃ i, bad ω i) ↔ ∃ i, FirstError bad ω i := by
  classical
  constructor
  · intro h
    let s := Finset.univ.filter (fun i => bad ω i)
    have hs : s.Nonempty := by
      obtain ⟨i,hi⟩ := h
      exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _,hi⟩⟩
    let i := s.min' hs
    refine ⟨i,(Finset.mem_filter.mp (Finset.min'_mem s hs)).2, ?_⟩
    intro j hj hbad
    exact (not_le_of_gt hj) (Finset.min'_le s j (Finset.mem_filter.mpr ⟨Finset.mem_univ _,hbad⟩))
  · rintro ⟨i,hi,_⟩
    exact ⟨i,hi⟩

def eventWeight [Fintype Ω] (p : Law Ω) (e : Ω → Prop) : ℝ :=
  Information.mass p e

theorem coupled_local_error_global_bound [Fintype Ω] (p : Law Ω)
    (bad : Ω → Fin n → Prop) (ε : Fin n → ℝ)
    (hlocal : ∀ i, eventWeight p (fun ω => FirstError bad ω i) ≤ ε i) :
    eventWeight p (fun ω => ∃ i, bad ω i) ≤ ∑ i, ε i := by
  classical
  have hb (ω : Ω) : @bit (∃ i, bad ω i) (Classical.propDecidable _) ≤ ∑ i, bit (FirstError bad ω i) := by
    by_cases he : ∃ i, bad ω i
    · obtain ⟨i,hi⟩ := (first_error_exists bad ω).mp he
      have hleft : @bit (∃ i, bad ω i) (Classical.propDecidable _) = 1 := if_pos he
      have hright : bit (FirstError bad ω i) = 1 := if_pos hi
      refine (hleft.trans hright.symm).le.trans ?_
      exact Finset.single_le_sum (fun j _ => bit_nonneg (FirstError bad ω j)) (Finset.mem_univ i)
    · rw [show @bit (∃ i, bad ω i) (Classical.propDecidable _) = 0 from if_neg he]
      exact Finset.sum_nonneg fun i _ => bit_nonneg _
  have he (e : Ω → Prop) : eventWeight p e = expect p (fun ω => bit (e ω)) := by
    unfold eventWeight Information.mass expect
    exact Finset.sum_congr rfl fun ω _ => by by_cases h : e ω <;> simp [bit,h]
  calc
    _ ≤ expect p (fun ω => ∑ i, bit (FirstError bad ω i)) := by rw [he]; exact expect_mono _ hb
    _ = ∑ i, eventWeight p (fun ω => FirstError bad ω i) := by
      simp only [he, expect, Finset.mul_sum]
      exact Finset.sum_comm
    _ ≤ _ := Finset.sum_le_sum fun i _ => hlocal i

theorem single_site_not_multi_site_counterexample :
    (∀ a, RSE.Causal.lowJoint a false = false) ∧
    (∀ b, RSE.Causal.lowJoint false b = false) ∧ RSE.Causal.lowJoint true true ≠ false :=
  RSE.Causal.single_site_agreement_joint_failure

end
end RSE.Advanced
