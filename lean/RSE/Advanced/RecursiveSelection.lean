import RSE.Advanced.TraversalBridge
import RSE.Advanced.TraversalObservations

namespace RSE.Advanced

theorem root_only_acceptance (x y : Nat → String) (d : Nat) :
    (select (forestBank x y) ((List.range d).map rootId) 1 (14*d)).accepted = rootVisits x d := by
  unfold select
  rw [root_queue x d]
  have hh := drain_all (forestBank x y) 1 {remaining := 14*d} (rootVisits x d)
    (by simpa [visited,rootVisits,rootVisit] using (List.nodup_append.mp (all_forest_ids_nodup d)).1)
    (by rw [roots_cost_sum]; change 7*d ≤ 14*d; omega)
    (by intro a ha; obtain ⟨i,_,rfl⟩ := List.mem_map.mp ha; exact root_lookup x y i)
    (by intro a ha; obtain ⟨i,_,rfl⟩ := List.mem_map.mp ha; rfl)
  exact hh.1

-- Both selectors use the same cap. Root-only access is exactly depth one
-- on this bank, and an unrestricted lookup can duplicate the second pass.
theorem recursive_vs_local_retrieval_coverage_gap (x y : Nat → String) (d : Nat) (i : Fin d) :
    childId i.val ∈ visited (select (forestBank x y) ((List.range d).map rootId) 2 (14*d)) ∧
    childId i.val ∉ visited (select (forestBank x y) ((List.range d).map rootId) 1 (14*d)) := by
  constructor
  · unfold visited
    rw [reference_selector_accepts_entire_pair_forest x y d _ le_rfl]
    exact List.mem_map.mpr ⟨childVisit y i.val,
      List.mem_append_right _ (List.mem_map.mpr ⟨i.val,List.mem_range.mpr i.isLt,rfl⟩),rfl⟩
  · unfold visited
    rw [root_only_acceptance]
    simp only [rootVisits, List.map_map, Function.comp_def, rootVisit]
    intro h
    obtain ⟨j,_,hj⟩ := List.mem_map.mp h
    have he := forestId_injective hj
    change 2*j = 2*i.val+1 at he
    omega

theorem global_retrieval_counterexample (x y : Nat → String) (d : Nat) :
    ((List.range d).map rootId ++ (List.range d).map childId) =
      visited (select (forestBank x y) ((List.range d).map rootId) 2 (14*d)) := by
  unfold visited
  rw [reference_selector_accepts_entire_pair_forest x y d _ le_rfl]
  simp [rootVisits,childVisits,rootVisit,childVisit,List.map_map,Function.comp_def]

noncomputable section
open Latent

def directTokens (x y : Nat → String) (d : Nat) : List Token :=
  serialize .level (select (forestBank x y) ((List.range d).map rootId) 1 (14*d)).accepted ++ [.eos]

theorem direct_has_no_child_content (x y z : Nat → String) (d : Nat) :
    directTokens x y d = directTokens x z d := by
  simp only [directTokens, root_only_acceptance]

theorem recursive_selection_latent_transfer_gap [AddCommGroup A] [Fintype A] [DecidableEq A]
    (encode : A → String) (injective : Function.Injective encode) (x : Nat → String) (i : Fin d) :
    (∀ predict : List Token → A, probability (Library d A)
      (fun θ => θ i = predict (directTokens x (printValues encode θ) d)) = chance A) ∧
    ∃ predict : List Token → A, probability (Library d A)
      (fun θ => θ i = predict (referenceTokens .level x (printValues encode θ) d)) = 1 := by
  classical
  constructor
  · intro predict
    have h := probability_of_translation (fun (θ : Library d A) => θ i)
      (fun a => changeAt i a)
      (fun a θ => by simp [changeAt_apply])
      (predict (directTokens x (fun _ => "") d))
    refine (mean_congr ?_).trans h
    intro θ
    simp only
    apply bit_congr
    rw [direct_has_no_child_content x (printValues encode θ) (fun _ => "") d]
  · let decode (t : List Token) : A :=
      if h : ∃ a, t[recordPos .level i true]? = some (.word (encode a)) then Classical.choose h else 0
    refine ⟨decode, ?_⟩
    have hc (θ : Library d A) : θ i = decode (referenceTokens .level x (printValues encode θ) d) := by
      let t := referenceTokens .level x (printValues encode θ) d
      have he : t[recordPos .level i true]? = some (.word (encode (θ i))) := by
        have h := reference_value_at .level x (printValues encode θ) i true
        simpa [t,Layout.order,printValues,i.isLt] using h
      have hh : ∃ a, t[recordPos .level i true]? = some (.word (encode a)) := ⟨θ i,he⟩
      have hchoose := Classical.choose_spec hh
      change θ i = decode t
      unfold decode
      rw [dif_pos hh]
      exact injective (Token.word.inj (Option.some.inj (he.symm.trans hchoose)))
    unfold probability
    calc
      _ = mean (Library d A) (fun _ => 1) := mean_congr fun θ => if_pos (hc θ)
      _ = _ := mean_const _ _

end
end RSE.Advanced
