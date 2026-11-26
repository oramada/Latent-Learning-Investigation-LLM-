import RSE.Advanced.StreamingTraversal
import Mathlib.Logic.Equiv.Fin.Basic

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

abbrev GroupBits (g d : Nat) := Fin g → Bits d

def flattenGroups (x : GroupBits g d) : Bits (g*d) :=
  fun i => x (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2

def groupedStream (order : Order) (encode : ZMod 2 → String) (x y : GroupBits g d) :
    List Token :=
  referenceTokens order (printValues encode (flattenGroups x))
    (printValues encode (flattenGroups y)) (g*d)

theorem grouped_physical_stream_content (encode : ZMod 2 → String) (x y : GroupBits g d) :
    (groupedStream .tree encode x y).Perm (groupedStream .level encode x y) :=
  reference_pair_stream_content_equivalence _ _ _

/-- Indexed payload positions in either traversal recover both grouped inputs. -/
theorem grouped_stream_injective (layout : Layout) (enc : ZMod 2 → String)
    (hinj : Function.Injective enc) :
    Function.Injective (fun p : GroupBits g d × GroupBits g d =>
      groupedStream layout.order enc p.1 p.2) := by
  intro p q h
  have payload (i : Fin (g*d)) (side : Bool) :
      (if side then flattenGroups p.2 i else flattenGroups p.1 i) =
        (if side then flattenGroups q.2 i else flattenGroups q.1 i) := by
    have he := congrArg (fun l : List Token => l[recordPos layout i side]?) h
    simp only [groupedStream,reference_value_at,printValues,i.isLt,dif_pos] at he
    apply hinj
    cases side <;> simpa using he
  apply Prod.ext
  · funext j i
    have he := payload (finProdFinEquiv (j,i)) false
    simpa only [Bool.false_eq_true,if_false,flattenGroups,Equiv.symm_apply_apply] using he
  · funext j i
    have he := payload (finProdFinEquiv (j,i)) true
    simpa only [if_true,flattenGroups,Equiv.symm_apply_apply] using he

def groupedTokenStep {g : Nat} (hg : 0 < g) (d : Nat) (encode : ZMod 2 → String)
    (pos : Nat) (state : (Fin g → ZMod 2) × ZMod 2) (token : Token) :
    (Fin g → ZMod 2) × ZMod 2 :=
  let b : ZMod 2 := if token = .word (encode 1) then 1 else 0
  if pos % 14 = 3 then groupStep state ⟨0,hg⟩ (.left b)
  else if pos % 14 = 10 then
    groupStep state ⟨(pos/14/d)%g, Nat.mod_lt _ hg⟩ (.right b)
  else state

private theorem grouped_decode (enc : ZMod 2 → String) (hinj : Function.Injective enc)
    (x : ZMod 2) : (if Token.word (enc x) = .word (enc 1) then (1 : ZMod 2) else 0) = x := by
  by_cases h : x = 0
  · subst x
    have he : enc 0 ≠ enc 1 := fun h => zero_ne_one (hinj h)
    simp [he]
  · rw [zmod2_eq_one_of_ne_zero x h]
    simp

private def pairBlock (x y : Nat → String) (i : Nat) : List Token :=
  (rootRecord x i).encode ++ (childRecord y i).encode

private theorem grouped_scan_block (hg : 0 < g) (enc : ZMod 2 → String)
    (hinj : Function.Injective enc) (x y : Bits (g*d)) (i : Fin (g*d))
    (s : (Fin g → ZMod 2) × ZMod 2) (j : Fin g) :
    (scanTokens (groupedTokenStep hg d enc) (14*i.val) s
      (pairBlock (printValues enc x) (printValues enc y) i.val)).1 j =
      s.1 j + if j = (finProdFinEquiv.symm i).1 then x i * y i else 0 := by
  have hm (r : Nat) (hr : r < 14) : (14*i.val+r)%14 = r := by omega
  have hv : (14*i.val+10)/14 = i.val := by omega
  have hi : ((finProdFinEquiv.symm i).1 : Fin g).val = i.val/d := rfl
  have he : (⟨(i.val/d)%g,Nat.mod_lt _ hg⟩ : Fin g) = (finProdFinEquiv.symm i).1 := by
    apply Fin.ext
    rw [hi]
    exact Nat.mod_eq_of_lt (hi ▸ (finProdFinEquiv.symm i).1.isLt)
  change (scanTokens (groupedTokenStep hg d enc) (14*i.val) s
    [.startRecord, .word (rootId i.val), .definition, .word (printValues enc x i.val),
     .links, .word (childId i.val), .endRecord, .startRecord, .word (childId i.val),
     .definition, .word (printValues enc y i.val), .word "pad", .links, .endRecord]).1 j = _
  repeat rw [scanTokens]
  simp only [Nat.add_assoc,Nat.reduceAdd]
  simp [groupedTokenStep, hm 1 (by decide), hm 2 (by decide), hm 3 (by decide),
    hm 4 (by decide), hm 5 (by decide), hm 6 (by decide), hm 7 (by decide),
    hm 8 (by decide), hm 9 (by decide), hm 10 (by decide), hm 11 (by decide),
    hm 12 (by decide), hm 13 (by decide),
    Nat.mul_mod_right, hv, he]
  have hx := grouped_decode enc hinj (x i)
  have hy := grouped_decode enc hinj (y i)
  simp only [Token.word.injEq] at hx hy
  simp [printValues, i.isLt, hx, hy, groupStep, Function.update_apply]
  by_cases h : j = i.divNat <;> simp [h]

private theorem pair_blocks_length (x y : Nat → String) (r n : Nat) :
    ((List.range' r n).flatMap (pairBlock x y)).length = 14*n := by
  induction n generalizing r with
  | zero => simp
  | succ n ih =>
    rw [List.range'_succ,List.flatMap_cons,List.length_append,ih]
    change 14 + 14*n = 14*(n+1)
    omega

private theorem range_sum_as_fin (f : Nat → ZMod 2) (n : Nat) :
    ((List.range n).map f).sum = ∑ i : Fin n, f i.val := by
  rw [← List.map_coe_finRange, List.map_map]
  induction n generalizing f with
  | zero => simp
  | succ n ih =>
    rw [List.finRange_succ, Fin.sum_univ_succ]
    simp only [List.map_cons, List.map_map, List.sum_cons]
    exact congrArg (f 0 + ·) (ih (fun k => f (k+1)))

private theorem grouped_scan_range (hg : 0 < g) (enc : ZMod 2 → String)
    (hinj : Function.Injective enc) (x y : Bits (g*d)) (j : Fin g) (r n : Nat)
    (hr : r+n ≤ g*d) (s : (Fin g → ZMod 2) × ZMod 2) :
    (scanTokens (groupedTokenStep hg d enc) (14*r) s
      ((List.range' r n).flatMap (pairBlock (printValues enc x) (printValues enc y)))).1 j =
      s.1 j + ((List.range' r n).map (fun i =>
        if hi : i < g*d then
          if j = (finProdFinEquiv.symm ⟨i,hi⟩).1 then x ⟨i,hi⟩ * y ⟨i,hi⟩ else 0
        else 0)).sum := by
  induction n generalizing r s with
  | zero => simp [scanTokens]
  | succ n ih =>
    have hri : r < g*d := by omega
    rw [List.range'_succ,List.flatMap_cons,scanTokens_append]
    rw [show 14*r + (pairBlock (printValues enc x) (printValues enc y) r).length =
      14*(r+1) by change 14*r+14 = 14*(r+1); omega]
    rw [ih (r+1) (by omega)]
    rw [grouped_scan_block hg enc hinj x y ⟨r,hri⟩ s j]
    simp [hri,add_assoc]

private theorem tree_pair_blocks (x y : Nat → String) (n : Nat) :
    referenceTokens .tree x y n = (List.range n).flatMap (pairBlock x y) ++ [.eos] := by
  unfold referenceTokens serialize
  rw [reference_subtree_pair_order x y n _ le_rfl]
  simp [treeVisits,List.flatMap_assoc,pairBlock, rootVisit, childVisit]
  rfl

/-- All group answers are retained, so the query can be supplied after the last token. -/
theorem grouped_tree_scan_correct (hg : 0 < g) (enc : ZMod 2 → String)
    (hinj : Function.Injective enc) (x y : GroupBits g d) (j : Fin g) :
    (scanTokens (groupedTokenStep hg d enc) 0 (0,0) (groupedStream .tree enc x y)).1 j =
      inner (x j) (y j) := by
  unfold groupedStream
  rw [tree_pair_blocks,scanTokens_append]
  rw [show (List.range (g*d)).flatMap (pairBlock (printValues enc (flattenGroups x))
    (printValues enc (flattenGroups y))) = (List.range' 0 (g*d)).flatMap
      (pairBlock (printValues enc (flattenGroups x)) (printValues enc (flattenGroups y))) by
        rw [List.range_eq_range']]
  rw [pair_blocks_length]
  simp only [scanTokens,Nat.zero_add]
  have he : (14*(g*d))%14 = 0 := by omega
  rw [show ∀ s, groupedTokenStep hg d enc (14*(g*d)) s .eos = s from
    fun s => by simp [groupedTokenStep,he]]
  have hs := grouped_scan_range hg enc hinj (flattenGroups x) (flattenGroups y)
    j 0 (g*d) (by omega) (0,0)
  simp only [Nat.mul_zero, Prod.fst, Pi.zero_apply, zero_add] at hs
  rw [hs,← List.range_eq_range',range_sum_as_fin]
  simp only [Fin.isLt, dif_pos]
  rw [← Fintype.sum_equiv (finProdFinEquiv (m := g) (n := d))
    (fun p => if j = p.1 then x p.1 p.2 * y p.1 p.2 else 0) _ (by
      intro p
      change (if j = p.1 then x p.1 p.2 * y p.1 p.2 else 0) =
        if j = (finProdFinEquiv.symm (finProdFinEquiv p)).1 then _ else 0
      unfold flattenGroups
      rw [Equiv.symm_apply_apply])]
  rw [Fintype.sum_prod_type]
  unfold inner
  simp only [Finset.sum_ite_irrel]
  simp

theorem grouped_tree_physical_memory (hg : 0 < g) (enc : ZMod 2 → String)
    (hinj : Function.Injective enc) :
    ∃ step : Nat → ((Fin g → ZMod 2) × ZMod 2) → Token → ((Fin g → ZMod 2) × ZMod 2),
      Fintype.card ((Fin g → ZMod 2) × ZMod 2) = 2^(g+1) ∧
      ∀ (x y : GroupBits g d) (j : Fin g),
        (scanTokens step 0 (0,0) (groupedStream .tree enc x y)).1 j = inner (x j) (y j) :=
  ⟨groupedTokenStep hg d enc,group_state_count g,grouped_tree_scan_correct hg enc hinj⟩

private theorem grouped_one_way_bound [Fintype M] (send : GroupBits g d → M)
    (receive : M → GroupBits g d → Fin g → ZMod 2) (j : Fin g) :
    (mean (GroupBits g d) fun x => mean (GroupBits g d) fun y =>
      bit (inner (x j) (y j) = receive (send x) y j)) ≤
      (1 + Real.sqrt ((Fintype.card M : ℝ) / (Fintype.card (Bits d) : ℝ))) / 2 := by
  let Rest := {i : Fin g // i ≠ j} → Bits d
  let e : Rest × Bits d ≃ GroupBits g d :=
    (Equiv.prodComm Rest (Bits d)).trans (Equiv.funSplitAt j (Bits d)).symm
  have hj (r : Rest) (z : Bits d) : e (r,z) j = z := by
    change (Equiv.funSplitAt j (Bits d)).symm (z,r) j = z
    simp [Equiv.funSplitAt,Equiv.piSplitAt]
  have hsplit (f : GroupBits g d → ℝ) :
      mean (GroupBits g d) f = mean Rest (fun r => mean (Bits d) fun z => f (e (r,z))) :=
    (mean_equiv e f).symm.trans (mean_prod (fun r z => f (e (r,z))))
  rw [hsplit]
  conv_lhs =>
    enter [2, rx, 2, x]
    rw [hsplit]
  simp only [hj]
  let bound : ℝ := (1 + Real.sqrt ((Fintype.card M : ℝ) / (Fintype.card (Bits d) : ℝ))) / 2
  change _ ≤ bound
  rw [← mean_const Rest bound]
  apply mean_mono
  intro rx
  rw [mean_comm]
  rw [← mean_const Rest bound]
  apply mean_mono
  intro ry
  exact inner_product_accuracy_bound
    (fun x : Bits d => send (e (rx,x)))
    (fun (m : M) (y : Bits d) => receive m (e (ry,y)) j)

/-- The seed is drawn independently of both streams. The decoder receives the group
only after the scan, and may use the seed as well as the final streaming state. -/
theorem grouped_level_physical_memory [Fintype M] [Fintype Seed]
    (enc : ZMod 2 → String) (seed : Law Seed) (tasks : Law (Fin g))
    (step : Seed → Nat → M → Token → M) (initial : Seed → M)
    (answer : Seed → M → Fin g → ZMod 2) (S : Nat) (hs : Fintype.card M ≤ 2^S)
    (a : ℝ) (ha : 1/2 < a)
    (h : a ≤ expect seed (fun s => expect tasks (fun j =>
      mean (GroupBits g d) (fun x => mean (GroupBits g d) (fun y =>
        bit (inner (x j) (y j) = answer s
          (scanTokens (step s) 0 (initial s) (groupedStream .level enc x y)) j)))))) :
    (2*a-1)^2 * (2:ℝ)^d ≤ (2:ℝ)^S := by
  let B : ℝ := (1 + Real.sqrt ((Fintype.card M : ℝ) / (Fintype.card (Bits d) : ℝ))) / 2
  have hb : a ≤ B := by
    apply h.trans
    rw [← expect_const seed B]
    apply expect_mono
    intro s
    rw [← expect_const tasks B]
    apply expect_mono
    intro j
    let send (x : GroupBits g d) := scanTokens (step s) 0 (initial s)
      (leftTokenBlock (printValues enc (flattenGroups x)) (g*d))
    let receive (m : M) (y : GroupBits g d) (j : Fin g) := answer s
      (scanTokens (step s) (7*(g*d)) m
        (rightTokenBlock (printValues enc (flattenGroups y)) (g*d))) j
    simpa only [groupedStream,reference_level_blocks,scanTokens_append,left_blocks_length,
      Nat.zero_add,send,receive,B] using grouped_one_way_bound send receive j
  have hcards : (Fintype.card (Bits d) : ℝ) = (2:ℝ)^d := by
    simp [Bits,Fintype.card_fun,ZMod.card]
  have hc : (Fintype.card M : ℝ) ≤ (2:ℝ)^S := by exact_mod_cast hs
  have hpos : (0:ℝ) < 2^d := by positivity
  have hroot : 2*a-1 ≤ Real.sqrt ((Fintype.card M : ℝ) / (2:ℝ)^d) := by
    dsimp [B] at hb
    rw [hcards] at hb
    linarith
  refine ((le_div_iff₀ hpos).mp ?_).trans hc
  have hp := pow_le_pow_left₀ (by linarith : 0 ≤ 2*a-1) hroot 2
  rwa [Real.sq_sqrt (by positivity)] at hp

/-- The traversal changes retained state requirements for the same physical records
and the same independent delayed task. -/
theorem delayed_group_streaming_separation (hg : 2 ≤ g) (enc : ZMod 2 → String)
    (hinj : Function.Injective enc) :
    (∀ x y : GroupBits g d, (groupedStream .tree enc x y).Perm
      (groupedStream .level enc x y)) ∧
    (∃ step : Nat → ((Fin g → ZMod 2) × ZMod 2) → Token → ((Fin g → ZMod 2) × ZMod 2),
      Fintype.card ((Fin g → ZMod 2) × ZMod 2) = 2^(g+1) ∧
      ∀ (x y : GroupBits g d) (j : Fin g),
        (scanTokens step 0 (0,0) (groupedStream .tree enc x y)).1 j = inner (x j) (y j)) :=
  ⟨grouped_physical_stream_content enc,grouped_tree_physical_memory (by omega) enc hinj⟩

theorem rse_full_stream_memory_separation [Fintype M] [Fintype Seed] (hg : 2 ≤ g)
    (enc : ZMod 2 → String) (hinj : Function.Injective enc) (seed : Law Seed)
    (step : Seed → Nat → M → Token → M) (initial : Seed → M)
    (answer : Seed → M → Fin g → ZMod 2) (S : Nat) (hs : Fintype.card M ≤ 2^S)
    (a : ℝ) (ha : 1/2 < a)
    (h : a ≤ expect seed (fun s => mean (Fin g) (fun j =>
      mean (GroupBits g d) (fun x => mean (GroupBits g d) (fun y =>
        bit (inner (x j) (y j) = answer s
          (scanTokens (step s) 0 (initial s) (groupedStream .level enc x y)) j)))))) :
    (∀ x y : GroupBits g d, (groupedStream .tree enc x y).Perm
      (groupedStream .level enc x y)) ∧
    (∃ localStep : Nat → ((Fin g → ZMod 2) × ZMod 2) → Token → ((Fin g → ZMod 2) × ZMod 2),
      Fintype.card ((Fin g → ZMod 2) × ZMod 2) = 2^(g+1) ∧
      ∀ (x y : GroupBits g d) (j : Fin g),
        (scanTokens localStep 0 (0,0) (groupedStream .tree enc x y)).1 j = inner (x j) (y j)) ∧
    (2*a-1)^2 * (2:ℝ)^d ≤ (2:ℝ)^S := by
  letI : Nonempty (Fin g) := ⟨⟨0,by omega⟩⟩
  obtain ⟨same,localUpper⟩ := delayed_group_streaming_separation (d := d) hg enc hinj
  refine ⟨same,localUpper,grouped_level_physical_memory enc seed (Information.uniform (Fin g))
    step initial answer S hs a ha ?_⟩
  have he (f : Fin g → ℝ) : expect (Information.uniform (Fin g)) f = mean (Fin g) f := by
    simp only [expect,Information.uniform,mean,← Finset.mul_sum]
    ring
  simpa only [he] using h

end
end RSE.Advanced
