import RSE.Predictive.ExactOracle
import RSE.Predictive.FiniteLabelSearch
import RSE.Advanced.TraversalBridge

open scoped BigOperators

set_option maxRecDepth 10000

namespace RSE.Predictive

open Advanced

private def selectedFour : Blocks :=
  (select (forestBank (fun _ => "X") (fun _ => "Y")) [rootId 0,rootId 1] 2 28).accepted

def fixtureTree : Blocks := traversal .tree selectedFour
def fixtureLevel : Blocks := traversal .level selectedFour

private def a0 := rootVisit (fun _ => "X") 0
private def b0 := childVisit (fun _ => "Y") 0
private def a1 := rootVisit (fun _ => "X") 1
private def b1 := childVisit (fun _ => "Y") 1

private theorem tree_eq : fixtureTree = [a0,b0,a1,b1] := by
  exact reference_subtree_pair_order (fun _ => "X") (fun _ => "Y") 2 28 (by decide)

private theorem level_eq : fixtureLevel = [a0,a1,b0,b1] := by
  exact reference_level_pair_order (fun _ => "X") (fun _ => "Y") 2 28 (by decide)

theorem fixture_actual_orders :
    layoutKey fixtureTree = [rootId 0,childId 0,rootId 1,childId 1] ∧
    layoutKey fixtureLevel = [rootId 0,rootId 1,childId 0,childId 1] := by rw [tree_eq,level_eq]; exact ⟨rfl,rfl⟩

private def prefixTokens : List Token := [.word "source"]
private def treeMechanism : List Sense := [rootId 0,childId 0]
private def levelMechanism : List Sense := [rootId 0,rootId 1]
private def tokenWindow : List (Nat × ℚ) := [(14,1)]

/-- Whole seven-token records carry the shares. The source token and EOS add
two public positions to the four-record document. -/
theorem fixture_token_windows_tree_level_tie :
    wholeBlockScore prefixTokens fixtureTree tokenWindow [(treeMechanism,1)] = 1/17 ∧
    wholeBlockScore prefixTokens fixtureLevel tokenWindow [(treeMechanism,1)] = 0 ∧
    wholeBlockScore prefixTokens fixtureTree tokenWindow [(levelMechanism,1)] = 0 ∧
    wholeBlockScore prefixTokens fixtureLevel tokenWindow [(levelMechanism,1)] = 1/17 ∧
    wholeBlockScore prefixTokens fixtureTree tokenWindow [(treeMechanism,1/2),(levelMechanism,1/2)] = 1/34 ∧
    wholeBlockScore prefixTokens fixtureLevel tokenWindow [(treeMechanism,1/2),(levelMechanism,1/2)] = 1/34 := by
  rw [tree_eq,level_eq]
  apply of_decide_eq_true
  with_unfolding_all rfl

theorem fixture_aligned_window_hits :
    spanHit 4 2 0 1 = 1/3 ∧ spanHit 4 2 0 2 = 0 := by apply of_decide_eq_true; with_unfolding_all rfl

theorem fixture_full_window_and_empty :
    (document prefixTokens fixtureTree).length = 30 ∧
    wholeBlockScore prefixTokens fixtureTree [(32,1)] [(treeMechanism,1)] = 1 ∧
    wholeBlockScore prefixTokens fixtureLevel [(32,1)] [(levelMechanism,1)] = 1 ∧
    lexicalScore [.word "source"] [] = 0 ∧
    hyperedgeHit 1 100 {0} = 1 := by
  rw [tree_eq,level_eq]
  apply of_decide_eq_true
  with_unfolding_all rfl

private def longPairScore (l : Blocks) : ℚ :=
  wholeBlockScore prefixTokens l tokenWindow [([rootId 0,childId 1],1)]

private def rearranged : Blocks :=
  fixtureTree.take 1 ++ (fixtureTree.drop 1).reverse

theorem fixture_adjacent_local_not_global :
    (∀ l ∈ adjacentSwaps fixtureTree, longPairScore l ≤ longPairScore fixtureTree) ∧
    rearranged.Perm fixtureTree ∧ longPairScore fixtureTree < longPairScore rearranged := by
  refine ⟨?_,?_,?_⟩
  · have he : (adjacentSwaps fixtureTree).all
        (fun l => decide (longPairScore l ≤ longPairScore fixtureTree)) = true := by
      rw [tree_eq]
      apply of_decide_eq_true
      with_unfolding_all rfl
    exact fun l hl => of_decide_eq_true (List.all_eq_true.mp he l hl)
  · unfold rearranged
    exact ((List.reverse_perm _).append_left _).trans
      (List.Perm.of_eq (List.take_append_drop _ _))
  · rw [rearranged,tree_eq]
    apply of_decide_eq_true
    with_unfolding_all rfl

private def block (id : Sense) (index : Nat) (words : List String) : Acceptance :=
  ⟨⟨id, none, [index]⟩, ⟨id, words, []⟩, 0⟩

private def shortA := block "a" 0 []
private def longB := block "b" 1 ["first", "second"]
private def shortC := block "c" 2 []

theorem fixture_unequal_blocks :
    shortA.record.encode.length = 5 ∧ longB.record.encode.length = 7 ∧
    (document prefixTokens [shortA,longB,shortC]).length = 19 ∧
    wholeBlockScore prefixTokens [shortA,longB,shortC] [(10,1)] [(["a","c"],1)] = 0 ∧
    wholeBlockScore prefixTokens [shortA,shortC,longB] [(10,1)] [(["a","c"],1)] = 1/10 := by
  apply of_decide_eq_true
  with_unfolding_all rfl

private def budgetConfig (limit : Nat) : Config where
  bank := fun id => if id = "a" then some shortA.record else none
  resolve := fun _ => ["a"]
  tokenize := fun _ => prefixTokens
  contextLimit := limit

theorem fixture_selector_budget_edge :
    referenceOrganizer (budgetConfig 7) "source" 1 100 0 [] = some (document prefixTokens [shortA]) ∧
    referenceOrganizer (budgetConfig 6) "source" 1 100 0 [] = some (document prefixTokens []) ∧
    referenceOrganizer (budgetConfig 1) "source" 1 100 0 [] = none := by
  have rootsA : roots ["a"] = [shortA.candidate] := rfl
  let acceptedA : Acceptance := ⟨shortA.candidate, shortA.record, 1⟩
  have hit : (select (budgetConfig 7).bank ["a"] 1 5).accepted = [acceptedA] := by
    simp [select,rootsA,layers,drain,step,visited,budgetConfig,shortA,block,acceptedA,Record.encode,emitEvent]
  have miss : (select (budgetConfig 6).bank ["a"] 1 4).accepted = [] := by
    simp [select,rootsA,layers,drain,step,visited,budgetConfig,shortA,block,Record.encode,emitEvent]
  have single : optimize (lexicalScore prefixTokens) 0 [acceptedA] [] = [acceptedA] :=
    List.perm_singleton.mp (optimizer_legal _ _ _ _)
  have nil : optimize (lexicalScore prefixTokens) 0 [] [] = [] :=
    List.perm_nil.mp (optimizer_legal _ _ _ _)
  constructor
  · change (if 2 ≤ 7 then some (document prefixTokens (optimize (lexicalScore prefixTokens) 0
        (select (budgetConfig 7).bank ["a"] 1 5).accepted [])) else none) = _
    rw [if_pos (by decide),hit,single]
    rfl
  · constructor
    · change (if 2 ≤ 6 then some (document prefixTokens (optimize (lexicalScore prefixTokens) 0
          (select (budgetConfig 6).bank ["a"] 1 4).accepted [])) else none) = _
      rw [if_pos (by decide),miss,nil]
    · rfl

private def binaryCurve (labels : Nat) : ℚ :=
  exactCurveQ (fun _ : Unit => (∅ : Finset (Fin 1))) (1/2) (fun _ => 1) 0 labels

theorem fixture_binary_zero_labels_and_unreachable :
    binaryCurve 0 = 1/2 ∧ binaryCurve 1 = 1 ∧
    finiteLabelRequirement binaryCurve 1 (3/4) = some 1 ∧
    finiteLabelRequirement binaryCurve 1 (5/4) = none := by
  apply of_decide_eq_true
  with_unfolding_all rfl

end RSE.Predictive
