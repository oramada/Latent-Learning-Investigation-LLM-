import RSE.Predictive.AutoregressiveAccess
import RSE.Predictive.PredictiveTransfer
import RSE.Predictive.Accessibility
import Mathlib.Data.ZMod.Basic

namespace RSE.Predictive

open Information Advanced

noncomputable section

def candidateGraph : List (Fin 4 × Fin 4) := [(0,1),(0,2)]

def firstSlots : Fin 4 → Nat := Fin.val

def secondSlots : Fin 4 → Nat := fun i => (Equiv.swap (1 : Fin 4) 2 i).val

def candidateHit (layout : Fin 4 → Nat) (which : Bool) : ℚ :=
  let b := layout (if which then 1 else 2)
  spanHit 4 2 (min (layout 0) b) (max (layout 0) b)

theorem candidate_graph_reversal :
    candidateHit firstSlots true = 1/3 ∧ candidateHit secondSlots true = 0 ∧
    candidateHit firstSlots false = 0 ∧ candidateHit secondSlots false = 1/3  := by
  norm_num [candidateHit,firstSlots,secondSlots,spanHit,windowWidth,startLo,startHi,
    Equiv.swap_apply_def,show (0 : Fin 4) ≠ 2 by decide]
  
/-- Both worlds present the same candidate graph. Only the true share pair
changes, reversing the exact winner under a two-slot window. -/
theorem topology_only_predictor_not_universal (rule : List (Fin 4 × Fin 4) → Bool) :
    ∃ world, if rule candidateGraph then
      candidateHit firstSlots world < candidateHit secondSlots world
    else candidateHit secondSlots world < candidateHit firstSlots world := by
  rcases candidate_graph_reversal with ⟨a,b,c,d⟩
  cases h : rule candidateGraph
  · exact ⟨true,by simp [a,b]⟩
  · exact ⟨false,by simp [c,d]⟩

theorem linear_visibility_not_saturated_ranking :
    let w : Fin 2 → ℝ := fun _ => 1/2
    let p : Fin 2 → ℝ := ![1,0]
    let q : Fin 2 → ℝ := ![9/20,9/20]
    saturatedScore q w 1 < saturatedScore p w 1 ∧
      saturatedScore p w 2 < saturatedScore q w 2 := by
  norm_num [saturatedScore,Fin.sum_univ_two]

private def parity (x : Fin 2 → ZMod 2) : ZMod 2 := ∑ i, x i

theorem xor_information_synergy :
    let law := Information.uniform (Fin 2 → ZMod 2)
    conditionalMI law parity (fun x => retainedMasks ({0} : Finset (Fin 2)) x) (fun _ => ()) = 0 ∧
    conditionalMI law parity (fun x => retainedMasks ({1} : Finset (Fin 2)) x) (fun _ => ()) = 0 ∧
    conditionalMI law parity id (fun _ => ()) = Real.log 2 := by
  classical
  dsimp only
  have he (S : Finset (Fin 2)) (hS : S ≠ Finset.univ) :
      conditionalEntropy (Information.uniform (Fin 2 → ZMod 2)) parity
        (fun x => ((),retainedMasks S x)) = Real.log 2 := by
    have he' := sum_masks_conditional_entropy (A := ZMod 2) S
    rw [if_neg hS,ZMod.card] at he'
    have ht := conditional_entropy_context_equiv (Information.uniform (Fin 2 → ZMod 2))
      parity (fun x => ((),retainedMasks S x)) (retainedMasks S) (fun _ _ => by simp)
    exact ht.trans he'
  have h0 : conditionalEntropy (Information.uniform (Fin 2 → ZMod 2)) parity (fun _ => ()) =
      Real.log 2 := by
    have h := sum_masks_conditional_entropy (A := ZMod 2) (r := 2) ∅
    rw [if_neg (by decide),ZMod.card] at h
    have ht := conditional_entropy_context_equiv (Information.uniform (Fin 2 → ZMod 2)) parity
      (fun _ => ()) (retainedMasks (∅ : Finset (Fin 2))) (fun _ _ => by
        constructor
        · intro _
          funext j
          simp [retainedMasks]
        · intro _
          rfl)
    exact ht.trans h
  have hf : conditionalEntropy (Information.uniform (Fin 2 → ZMod 2)) parity
      (fun x => ((),x)) = 0 :=
    conditionalEntropy_determined _ _ _ (fun _ _ h => congrArg parity (congrArg Prod.snd h))
  simp [conditionalMI,h0,hf,he _ (by decide : ({0} : Finset (Fin 2)) ≠ Finset.univ),
    he _ (by decide : ({1} : Finset (Fin 2)) ≠ Finset.univ)]

end
end RSE.Predictive
