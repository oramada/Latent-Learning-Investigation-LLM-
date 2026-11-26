import RSE.Advanced.TraversalBridge
import RSE.Advanced.WindowGeometry
import RSE.Advanced.GraphQueryOptimality
import RSE.Advanced.ResourceLimits
import RSE.Advanced.LinearTransfer
import Mathlib.Algebra.Field.ZMod

namespace RSE.Advanced

-- These reductions exercise the executable selector and sort used by the
-- proofs. The mathematical results do not use these examples.
def exampleMasks : Nat → String := fun _ => "X"
def exampleOutputs : Nat → String := fun _ => "Y"

private def check (name : String) (passed : Bool) : IO Unit :=
  if passed then IO.println ("PASS " ++ name) else throw (IO.userError ("FAIL " ++ name))

#eval check "reference_tree_order" (decide (
    let s := select (forestBank exampleMasks exampleOutputs) [rootId 0,rootId 1] 2 28
    (traversal .tree s.accepted).map (·.candidate.id) = [rootId 0,childId 0,rootId 1,childId 1]))

#eval check "reference_level_order" (decide (
    let s := select (forestBank exampleMasks exampleOutputs) [rootId 0,rootId 1] 2 28
    (traversal .level s.accepted).map (·.candidate.id) = [rootId 0,rootId 1,childId 0,childId 1]))

#eval check "reference_tree_value" (decide ((referenceTokens .tree exampleMasks exampleOutputs 2)[10]? = some (.word "Y")))
#eval check "reference_level_value" (decide ((referenceTokens .level exampleMasks exampleOutputs 2)[17]? = some (.word "Y")))
#eval check "reference_token_length" (decide ((referenceTokens .tree exampleMasks exampleOutputs 2).length = 29))

example : hitProbability 29 14 3 10 = (4/16 : ℝ) := by
  rw [uniform_hit_probability]
  norm_num [startLo,startHi]

example : hitProbability 29 14 3 17 = 0 := by
  exact span_exceeds_window_zero 29 14 3 17 (by decide)

example : revealed (fun (_ : Fin 2) (_ : Fin 1) => (true,false)) = ∅ := by decide
example : revealed (fun (_ : Fin 1) (_ : Fin 1) => (true,true)) = Finset.univ := by decide

example :
    weightedOpt (1/2) (fun _ : Fin 2 => 1/2) ∅ 1 = (3/4 : ℝ) := by
  have h := uniform_positive_part_formula 2 (by decide) (1/2) ∅ 1
  norm_num at h ⊢
  exact h

local instance : Fact (Nat.Prime 2) := ⟨by decide⟩

example : knownFunctionals (F := ZMod 2) (E := ZMod 2) (V := ZMod 2)
    (LinearMap.id : ZMod 2 →ₗ[ZMod 2] ZMod 2) = ⊤ := by
  rw [knownFunctionals, LinearMap.ker_id, Submodule.dualAnnihilator_bot]

example : knownFunctionals (F := ZMod 2) (E := ZMod 2) (V := ZMod 2)
    (0 : ZMod 2 →ₗ[ZMod 2] ZMod 2) = ⊥ := by
  rw [knownFunctionals, LinearMap.ker_zero, Submodule.dualAnnihilator_top]

example : (graphComponents (fun (_ : Fin 1) => (Finset.univ : Finset (Fin 2)))).r 0 1 :=
  Relation.EqvGen.rel _ _ ⟨0,Finset.mem_univ _,Finset.mem_univ _⟩

end RSE.Advanced
