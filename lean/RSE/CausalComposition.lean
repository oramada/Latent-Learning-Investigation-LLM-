import RSE.CausalWorld

namespace RSE.Causal

-- A state holds already evaluated nodes. Each step can read any earlier
-- node and can apply the surgical assignment for its own node.
theorem causal_composition (α : L → H) (lo : I → L → L) (hi : I → H → H)
    (compatible : ∀ i l, α (lo i l) = hi i (α l))
    (schedule : List I) (initial : L) :
    α (schedule.foldl (fun l i => lo i l) initial) =
      schedule.foldl (fun h i => hi i h) (α initial) := by
  induction schedule generalizing initial with
  | nil => rfl
  | cons i tail ih => simp only [List.foldl_cons, ih, compatible]

def lowJoint (a b : Bool) : Bool := a && b

theorem single_site_agreement_joint_failure :
    (∀ a, lowJoint a false = false) ∧ (∀ b, lowJoint false b = false) ∧
      lowJoint true true ≠ false := by decide

end RSE.Causal
