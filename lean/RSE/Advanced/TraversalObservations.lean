import RSE.Advanced.TraversalTransfer
import RSE.Advanced.MaskedExperiment
import Mathlib.Tactic.IntervalCases

namespace RSE.Advanced

open Latent

def printValues [Zero A] (encode : A → String) (data : Library d A) : Nat → String :=
  fun i => if hi : i < d then encode (data ⟨i,hi⟩) else encode 0

def forestDocument [AddZeroClass A] (layout : Layout) (encode : A → String)
    (θ x : Library d A) : List Token :=
  referenceTokens layout.order (printValues encode x) (printValues encode (x+θ)) d

def forestWindow [AddZeroClass A] (layout : Layout) (encode : A → String) (W : Nat)
    (s : Starts (14*d+1) W) (θ x : Library d A) : List Token :=
  ((forestDocument layout encode θ x).drop s.val).take W

theorem reference_eos_at (layout : Layout) (x y : Nat → String) (d : Nat) :
    (referenceTokens layout.order x y d)[14*d]? = some .eos := by
  unfold referenceTokens
  have hlen : (serialize layout.order (select (forestBank x y) ((List.range d).map rootId)
      2 (14*d)).accepted).length = 14*d := by
    rw [serialize_length, cost, reference_selector_accepts_entire_pair_forest x y d (14*d) le_rfl]
    simp only [List.map_append,List.sum_append,roots_cost_sum,children_cost_sum]
    omega
  let b := serialize layout.order (select (forestBank x y) ((List.range d).map rootId) 2 (14*d)).accepted
  have hb : b.length = 14*d := hlen
  change (b ++ [.eos])[14*d]? = _
  calc
    _ = (b ++ [.eos])[b.length]? := congrArg (fun i => (b ++ [.eos])[i]?) hb.symm
    _ = _ := List.getElem?_concat_length

theorem reference_public_metadata (layout : Layout) (x y φ ψ : Nat → String)
    (i : Fin d) (side : Bool) (offset : Nat) (h : offset < 7) (hn : offset ≠ 3) :
    (referenceTokens layout.order x y d)[7*blockIndex layout i side+offset]? =
      (referenceTokens layout.order φ ψ d)[7*blockIndex layout i side+offset]? := by
  rw [reference_block_token _ _ _ _ _ _ h, reference_block_token _ _ _ _ _ _ h]
  cases side <;> interval_cases offset <;> (try contradiction) <;> rfl

theorem forest_block_value [AddZeroClass A] (layout : Layout) (encode : A → String)
    (θ x : Library d A) (i : Fin d) (side : Bool) :
    (forestDocument layout encode θ x)[recordPos layout i side]? =
      some (.word (encode (if side then x i + θ i else x i))) := by
  unfold forestDocument
  rw [reference_value_at]
  cases side <;> simp [printValues, i.isLt]

theorem block_index_surjective (layout : Layout) (p : Nat) (h : p < 2*d) :
    ∃ (i : Fin d) (side : Bool), blockIndex layout i side = p := by
  cases layout
  · have hi : p/2 < d := by omega
    by_cases he : p%2=0
    · exact ⟨⟨p/2,hi⟩,false,by simp [blockIndex]; omega⟩
    · exact ⟨⟨p/2,hi⟩,true,by simp [blockIndex]; omega⟩
  · by_cases hi : p < d
    · exact ⟨⟨p,hi⟩,false,rfl⟩
    · exact ⟨⟨p-d,by omega⟩,true,by simp [blockIndex]; omega⟩

theorem forest_window_value [AddZeroClass A] (layout : Layout) (encode : A → String)
    (W : Nat) (s : Starts (14*d+1) W) (θ x : Library d A) (i : Fin d) (side : Bool)
    (h : containsSpan W s.val (recordPos layout i side) (recordPos layout i side)) :
    (forestWindow layout encode W s θ x)[recordPos layout i side-s.val]? =
      some (.word (encode (if side then x i + θ i else x i))) := by
  have hh : recordPos layout i side - s.val < W := by have := h.1; have := h.2; omega
  have he : s.val + (recordPos layout i side - s.val) = recordPos layout i side := by
    have := h.1; omega
  simpa only [forestWindow,List.getElem?_take,if_pos hh,List.getElem?_drop,he] using
    forest_block_value layout encode θ x i side

-- Equality of actual token windows is exactly equality of the visible
-- masked values, once the public start is fixed. This includes EOS.
set_option maxHeartbeats 800000 in
theorem reference_window_equivalence [AddZeroClass A] (layout : Layout)
    (encode : A → String) (hinj : Function.Injective encode)
    (W : Nat) (hW : W ≤ 14*d+1) (s : Fin n → Starts (14*d+1) W)
    (θ φ : Library d A) (x y : Masks n d A) :
    (∀ j, forestWindow layout encode W (s j) θ (x j) =
      forestWindow layout encode W (s j) φ (y j)) ↔
    observed (forestExposure layout W s) θ x = observed (forestExposure layout W s) φ y := by
  constructor
  · intro h
    have same (j : Fin n) (i : Fin d) (side : Bool)
        (hv : containsSpan W (s j).val (recordPos layout i side) (recordPos layout i side)) :
        (if side then x j i + θ i else x j i) = (if side then y j i + φ i else y j i) := by
      have he := forest_window_value layout encode W (s j) θ (x j) i side hv
      rw [h j, forest_window_value layout encode W (s j) φ (y j) i side hv] at he
      exact hinj (Token.word.inj (Option.some.inj he).symm)
    funext j i
    apply Prod.ext
    · by_cases hh : containsSpan W (s j).val (recordPos layout i false) (recordPos layout i false)
      · simpa [observed, forestExposure, hh] using same j i false hh
      · simp [observed, forestExposure, hh]
    · by_cases hh : containsSpan W (s j).val (recordPos layout i true) (recordPos layout i true)
      · simpa [observed, forestExposure, hh] using same j i true hh
      · simp [observed, forestExposure, hh]
  · intro h j
    apply List.ext_getElem?
    intro t
    by_cases ht : t < W
    · simp only [forestWindow,List.getElem?_take,if_pos ht,List.getElem?_drop]
      let p := (s j).val+t
      have hs := (s j).isLt
      have hp : p ≤ 14*d := by
        unfold Starts at hs
        dsimp [p]
        omega
      change (forestDocument layout encode θ (x j))[p]? =
        (forestDocument layout encode φ (y j))[p]?
      by_cases heos : p = 14*d
      · rw [heos]
        simp [forestDocument, reference_eos_at]
      · obtain ⟨i,side,hi⟩ := block_index_surjective (d := d) layout (p/7) (by omega)
        have he : p = 7*blockIndex layout i side+p%7 := by omega
        by_cases hv : p%7=3
        · have he' : p = recordPos layout i side := by simp [recordPos]; omega
          rw [he', forest_block_value, forest_block_value]
          have hh : containsSpan W (s j).val (recordPos layout i side) (recordPos layout i side) := by
            rw [← he']; unfold containsSpan p; omega
          have e := congrFun (congrFun h j) i
          cases side
          · have hx : x j i = y j i := by simpa [observed, forestExposure, hh] using congrArg Prod.fst e
            simp [hx]
          · have hx : x j i + θ i = y j i + φ i := by
              simpa [observed, forestExposure, hh] using congrArg Prod.snd e
            simp [hx]
        · rw [he]
          exact reference_public_metadata _ _ _ _ _ i side (p%7) (by omega) hv
    · simp [forestWindow,List.getElem?_take,ht]

theorem finite_value_encoding [Fintype A] : ∃ code : A → String, Function.Injective code := by
  classical
  exact ⟨fun a => forestId ((Fintype.equivFin A a).val),
    fun _ _ h => (Fintype.equivFin A).injective (Fin.val_injective (forestId_injective h))⟩

noncomputable section

theorem factor_on_support {X U V R : Type*} [Nonempty R] (f : X → U) (g : X → V)
    (h : ∀ x y, g x = g y → f x = f y) (p : U → R) :
    ∃ q : V → R, ∀ x, q (g x) = p (f x) := by
  classical
  let q (v : V) := if hv : ∃ x, g x = v then p (f (Classical.choose hv))
    else Classical.choice ‹Nonempty R›
  refine ⟨q, fun x => ?_⟩
  have hx : ∃ y, g y = g x := ⟨x,rfl⟩
  unfold q
  rw [dif_pos hx, h (Classical.choose hx) x (Classical.choose_spec hx)]

def tokenAccuracy [AddCommGroup A] [Fintype A] [DecidableEq A]
    (layout : Layout) (encode : A → String) (W : Nat)
    (s : Fin n → Starts (14*d+1) W) (w : Fin d → ℝ) (k : Nat)
    (policy : (Fin n → List Token) → Policy d A) : ℝ := by
  classical
  exact mean (Library d A) (fun θ => mean (Masks n d A) (fun x =>
    let p := policy (fun j => forestWindow layout encode W (s j) θ (x j))
    ∑ i, w i * bit (θ i = p.predict (run p.ask θ k) i)))

theorem reference_token_optimal [AddCommGroup A] [Fintype A] [DecidableEq A]
    (layout : Layout) (encode : A → String) (hinj : Function.Injective encode)
    (W : Nat) (hW : W ≤ 14*d+1) (s : Fin n → Starts (14*d+1) W)
    (fallback : Fin d) (w : Fin d → ℝ) (hn : ∀ i, 0 ≤ w i) (ht : ∑ i, w i = 1) (k : Nat) :
    let optimum := weightedOpt (chance A) w (revealed (forestExposure layout W s)) k
    (∀ policy : (Fin n → List Token) → Policy d A, tokenAccuracy layout encode W s w k policy ≤ optimum) ∧
    ∃ policy : (Fin n → List Token) → Policy d A, tokenAccuracy layout encode W s w k policy = optimum := by
  let E := forestExposure layout W s
  let raw : Library d A × Masks n d A → (Fin n → List Token) := fun p j =>
    forestWindow layout encode W (s j) p.1 (p.2 j)
  let obs : Library d A × Masks n d A → MaskedValues n d A := fun p => observed E p.1 p.2
  have he (x y : Library d A × Masks n d A) : raw x = raw y ↔ obs x = obs y := by
    rw [funext_iff]
    exact reference_window_equivalence layout encode hinj W hW s x.1 y.1 x.2 y.2
  letI : Nonempty (Policy d A) := ⟨⟨fun _ _ => fallback, fun _ _ => 0⟩⟩
  have same (p : (Fin n → List Token) → Policy d A) (q : MaskedValues n d A → Policy d A)
      (h : ∀ x, p (raw x) = q (obs x)) :
      tokenAccuracy layout encode W s w k p = experimentAccuracy E w k q := by
    unfold tokenAccuracy experimentAccuracy
    apply mean_congr
    intro θ
    apply mean_congr
    intro x
    have hp := h (θ,x)
    change p (fun j => forestWindow layout encode W (s j) θ (x j)) =
      q (observed E θ x) at hp
    rw [hp]
  obtain ⟨hupper,⟨fixed,hfixed⟩⟩ := masked_experiment_optimal (A := A) E fallback w hn ht k
  constructor
  · intro p
    obtain ⟨q,hq⟩ := factor_on_support raw obs (fun x y => (he x y).mpr) p
    rw [same p q (fun x => (hq x).symm)]
    exact hupper q
  · obtain ⟨p,hp⟩ := factor_on_support obs raw (fun x y => (he x y).mp) fixed
    exact ⟨p,(same p fixed hp).trans hfixed⟩

theorem reference_traversal_protocol [AddCommGroup A] [Fintype A] [DecidableEq A]
    (layout : Layout) (encode : A → String) (hinj : Function.Injective encode)
    (d W n k : Nat) (hd : 0 < d) (hW : W ≤ 14*d+1) :
    let accuracy := fun policy : (Fin n → Starts (14*d+1) W) → (Fin n → List Token) → Policy d A =>
      mean (Fin n → Starts (14*d+1) W)
        (fun s => tokenAccuracy layout encode W s (uniformWeights d) k (policy s))
    (∀ policy, accuracy policy ≤ forestOpt (chance A) d W layout n k) ∧
    ∃ policy, accuracy policy = forestOpt (chance A) d W layout n k := by
  have h (s : Fin n → Starts (14*d+1) W) := reference_token_optimal layout encode hinj W hW s
    ⟨0,hd⟩ (uniformWeights d) (fun _ => by unfold uniformWeights; positivity) (uniformWeights_total d hd) k
  refine ⟨fun policy => mean_mono (fun s => (h s).1 (policy s)), ?_⟩
  choose policy hp using fun s => (h s).2
  exact ⟨policy,mean_congr hp⟩

abbrev ForestPolicy (n d W : Nat) (A : Type*) :=
  (Fin n → Starts (14*d+1) W) → (Fin n → List Token) → Policy d A

def forestProtocolAccuracy [AddCommGroup A] [Fintype A] [DecidableEq A]
    (layout : Layout) (encode : A → String) (W : Nat) {n k : Nat}
    (p : ForestPolicy n d W A) : ℝ :=
  mean (Fin n → Starts (14*d+1) W)
    (fun s => tokenAccuracy layout encode W s (uniformWeights d) k (p s))

theorem reference_token_label_gap (q d W : Nat) (hq : 2 ≤ q) (hd : 0 < d)
    (h₁ : 14 ≤ W) (h₂ : W ≤ 7*d) (a : ℝ) (hc : 1/(q:ℝ) < a) (ha : a < 1) :
    letI : NeZero q := ⟨by omega⟩
    ∃ encode : ZMod q → String, Function.Injective encode ∧
      (∃ (n : Nat) (policy : ForestPolicy n d W (ZMod q)),
        a ≤ forestProtocolAccuracy .tree encode W (k := 0) policy) ∧
      (∀ n k, k ≤ d →
        ((∃ policy : ForestPolicy n d W (ZMod q), a ≤ forestProtocolAccuracy .level encode W (k := k) policy) ↔
          labelThreshold d (1/(q:ℝ)) a ≤ k)) := by
  letI : NeZero q := ⟨by omega⟩
  obtain ⟨encode,hinj⟩ := finite_value_encoding (A := ZMod q)
  have hchance : chance (ZMod q) = 1/(q:ℝ) := by simp [chance,ZMod.card]
  obtain ⟨⟨n,hn⟩,hL,_⟩ := reference_traversal_linear_label_gap q d W hq hd h₁ h₂ a hc ha
  have hw : W ≤ 14*d+1 := by omega
  refine ⟨encode,hinj,?_,fun m k hk => ?_⟩
  · obtain ⟨p,hp⟩ := (reference_traversal_protocol .tree encode hinj d W n 0 hd hw).2
    refine ⟨n,p,?_⟩
    change forestProtocolAccuracy .tree encode W (k := 0) p = forestOpt (chance (ZMod q)) d W .tree n 0 at hp
    rw [hp,hchance]
    exact hn
  · have hopt := reference_traversal_protocol .level encode hinj d W m k hd hw
    have he := hL m k hk
    constructor
    · rintro ⟨p,hp⟩
      apply he.mp
      have hh := (hopt.1 p)
      rw [hchance] at hh
      exact hp.trans hh
    · intro ht
      obtain ⟨p,hp⟩ := hopt.2
      rw [hchance] at hp
      exact ⟨p,(he.mpr ht).trans_eq hp.symm⟩

end
end RSE.Advanced
