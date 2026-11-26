import RSE.Selection

namespace RSE

theorem select_terminates (bank) (fuel) (depth) (s) (queue) :
    layers bank (fuel + 1) depth s queue =
      layers bank fuel (depth + 1) (drain bank depth s queue).1
        (drain bank depth s queue).2 := rfl

theorem layers_depth_prefix (bank) (fuel) (depth) (s) (queue) :
    ∃ extra, (layers bank (fuel + 1) depth s queue).accepted =
      (layers bank fuel depth s queue).accepted ++ extra := by
  induction fuel generalizing depth s queue with
  | zero =>
    obtain ⟨added, h, _⟩ := drain_append bank depth s queue
    exact ⟨added, h⟩
  | succ n ih =>
    exact ih (depth + 1) (drain bank depth s queue).1 (drain bank depth s queue).2

theorem select_depth_prefix (bank) (ids) (depth budget) :
    ∃ extra, (select bank ids (depth + 1) budget).accepted =
      (select bank ids depth budget).accepted ++ extra :=
  layers_depth_prefix bank depth 1 _ _

theorem select_depth_subset (bank) (ids) (depth budget) :
    ∀ a ∈ (select bank ids depth budget).accepted,
      a ∈ (select bank ids (depth + 1) budget).accepted := by
  obtain ⟨extra, h⟩ := select_depth_prefix bank ids depth budget
  intro a ha
  rw [h]
  exact List.mem_append_left _ ha

def budgetExample : Bank
  | "long" => some ⟨"long", ["one", "two", "three"], []⟩
  | "short" => some ⟨"short", [], []⟩
  | _ => none

theorem budget_not_monotone :
    visited (select budgetExample ["long", "short"] 1 5) = ["short"] ∧
      visited (select budgetExample ["long", "short"] 1 8) = ["long"] := by decide

end RSE
