import Mathlib.Logic.Equiv.Basic

namespace RSE.Causal

structure Gate (A : Type*) where
  eval : A → A → A
  varyLeft : ∀ sibling, Function.Bijective (fun value => eval value sibling)
  varyRight : ∀ sibling, Function.Bijective (fun value => eval sibling value)

inductive Tree (A : Type*) where
  | input (value : A)
  | node (gate : Gate A) (left right : Tree A)

def Tree.eval : Tree A → A
  | .input value => value
  | .node gate l r => gate.eval l.eval r.eval

-- A path is well typed only when it reaches a site below the queried
-- subtree. Its other branch is evaluated with the factual mechanisms.
inductive Site : Tree A → Type _
  | here (tree : Tree A) : Site tree
  | left {l r : Tree A} (g : Gate A) : Site l → Site (.node g l r)
  | right {l r : Tree A} (g : Gate A) : Site r → Site (.node g l r)

def intervene {tree : Tree A} (site : Site tree) (value : A) : A :=
  match site with
  | .here _ => value
  | @Site.left _ _ r g path => g.eval (intervene path value) r.eval
  | @Site.right _ l _ g path => g.eval l.eval (intervene path value)

theorem intervention_response_bijective {tree : Tree A} (site : Site tree) :
    Function.Bijective (intervene site) := by
  induction site with
  | here _ => exact Function.bijective_id
  | @left l r g path ih => exact (g.varyLeft r.eval).comp ih
  | @right l r g path ih => exact (g.varyRight l.eval).comp ih

noncomputable def response {tree : Tree A} (site : Site tree) : A ≃ A :=
  Equiv.ofBijective _ (intervention_response_bijective site)

end RSE.Causal
