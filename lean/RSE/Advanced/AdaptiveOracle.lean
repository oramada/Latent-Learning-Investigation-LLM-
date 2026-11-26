import RSE.Advanced.DecisionProblem

namespace RSE.Advanced

def exactTrace (ask : Nat → List (O × A) → O) (answer : O → A) :
    Nat → List (O × A)
  | 0 => []
  | k+1 =>
    let r := exactTrace ask answer k
    let o := ask k r
    (o,answer o) :: r

theorem exact_trace_sound (ask : Nat → List (O × A) → O) (answer : O → A) (k : Nat) :
    ∀ pair ∈ exactTrace ask answer k, answer pair.1 = pair.2 := by
  induction k with
  | zero => simp [exactTrace]
  | succ k ih =>
    intro p hp
    change p ∈ (_,_) :: exactTrace ask answer k at hp
    rcases List.mem_cons.mp hp with rfl | hp
    · rfl
    · exact ih _ hp

theorem adaptive_trace_fiber (ask : Nat → List (O × A) → O) (answer other : O → A)
    (k : Nat) :
    exactTrace ask answer k = exactTrace ask other k ↔
      ∀ pair ∈ exactTrace ask answer k, other pair.1 = pair.2 := by
  induction k with
  | zero => simp [exactTrace]
  | succ k ih =>
    constructor
    · intro h pair hp
      rw [h] at hp
      exact exact_trace_sound ask other _ pair hp
    · intro h
      have he := ih.mpr (fun pair hp => h pair (List.mem_cons_of_mem _ hp))
      have hhead := h _ (List.mem_cons_self)
      simp only [exactTrace]
      rw [← he]
      exact congrArg (fun a => (ask k (exactTrace ask answer k),a) :: exactTrace ask answer k) hhead.symm

end RSE.Advanced
