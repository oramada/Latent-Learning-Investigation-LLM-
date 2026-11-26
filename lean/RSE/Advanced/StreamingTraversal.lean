import RSE.Advanced.ResourceLimits
import RSE.Advanced.TraversalObservations

namespace RSE.Advanced

noncomputable section

def scanTokens (step : Nat → M → Token → M) : Nat → M → List Token → M
  | _, m, [] => m
  | i, m, t :: ts => scanTokens step (i+1) (step i m t) ts

theorem scanTokens_append (step : Nat → M → Token → M) (i : Nat) (m : M)
    (l r : List Token) :
    scanTokens step i m (l++r) =
      scanTokens step (i+l.length) (scanTokens step i m l) r := by
  induction l generalizing i m with
  | nil => simp [scanTokens]
  | cons t l ih =>
    simp only [List.cons_append,scanTokens,List.length_cons]
    rw [ih]
    simp only [Nat.add_right_comm i 1 l.length, Nat.add_assoc]

def leftTokenBlock (x : Nat → String) (d : Nat) : List Token :=
  (rootVisits x d).flatMap (·.record.encode)

def rightTokenBlock (y : Nat → String) (d : Nat) : List Token :=
  (childVisits y d).flatMap (·.record.encode) ++ [.eos]

theorem reference_level_blocks (x y : Nat → String) (d : Nat) :
    referenceTokens .level x y d = leftTokenBlock x d ++ rightTokenBlock y d := by
  unfold referenceTokens serialize
  rw [reference_level_pair_order x y d _ le_rfl]
  simp [leftTokenBlock,rightTokenBlock,List.flatMap_append,List.append_assoc]

theorem left_blocks_length (x : Nat → String) (d : Nat) :
    (leftTokenBlock x d).length = 7*d := by
  rw [leftTokenBlock,List.length_flatMap,roots_cost_sum]

-- Every finite-state machine on the actual level token stream induces
-- a one-way protocol. The receiver is even allowed to inspect all of Y.
theorem rse_full_stream_memory_lower_bound [Fintype M] (d S : Nat)
    (hs : Fintype.card M ≤ 2^S) (encode : ZMod 2 → String)
    (step : Nat → M → Token → M) (initial : M) (answer : M → ZMod 2) (a : ℝ)
    (ha : 1/2 < a)
    (h : a ≤ mean (Bits d) (fun x => mean (Bits d) (fun y =>
      bit (inner x y = answer (scanTokens step 0 initial
        (referenceTokens .level (printValues encode x) (printValues encode y) d)))))) :
    (2*a-1)^2 * (2:ℝ)^d ≤ (2:ℝ)^S := by
  let send (x : Bits d) := scanTokens step 0 initial (leftTokenBlock (printValues encode x) d)
  let receive (m : M) (y : Bits d) :=
    answer (scanTokens step (7*d) m (rightTokenBlock (printValues encode y) d))
  apply dispersed_stream_memory_lower_bound send receive S hs a ha
  simpa only [oneWayAccuracy,send,receive,reference_level_blocks,scanTokens_append,left_blocks_length,
    Nat.zero_add] using h

end
end RSE.Advanced
