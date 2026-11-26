import RSE.Predictive.LayoutSpec
import RSE.Advanced.WindowGeometry
import RSE.Advanced.ObservationInformation
import RSE.Advanced.PlanOptimality
import Mathlib.Data.Rat.Cast.Order

open scoped BigOperators

namespace RSE.Predictive

open Advanced

def windowWidth (L W : Nat) : Nat := min L W

def spanHit (L W l r : Nat) : ℚ :=
  ((startHi l L (windowWidth L W) + 1 - startLo r (windowWidth L W) : Nat) : ℚ) /
    ((L-windowWidth L W+1 : Nat) : ℚ)

def hyperedgeHit (L W : Nat) (positions : Finset Nat) : ℚ :=
  if h : positions.Nonempty then spanHit L W (positions.min' h) (positions.max' h) else 0

theorem span_hit_real (L W l r : Nat) :
    (spanHit L W l r : ℝ) = hitProbability L (windowWidth L W) l r := by
  rw [uniform_hit_probability]
  simp [spanHit]

theorem hyperedge_hit_probability_exact (L W : Nat) (P : Finset Nat) (h : P.Nonempty) :
    (hyperedgeHit L W P : ℝ) =
      eventProbability (Starts L (windowWidth L W))
        (fun s => ∀ p ∈ P, s.val ≤ p ∧ p < s.val + windowWidth L W) := by
  rw [hyperedgeHit,dif_pos h,span_hit_real]
  unfold hitProbability
  rw [← event_probability_eq]
  exact event_probability_congr fun s => (window_contains_extrema P h _ _).symm

theorem span_hit_bounds (L W l r : Nat) : 0 ≤ spanHit L W l r ∧ spanHit L W l r ≤ 1 := by
  constructor
  · unfold spanHit; positivity
  · unfold spanHit
    apply (div_le_one (by positivity : (0:ℚ) < ((L-windowWidth L W+1 : Nat) : ℚ))).mpr
    exact_mod_cast (show startHi l L (windowWidth L W) + 1 - startLo r (windowWidth L W) ≤
      L-windowWidth L W+1 from by unfold startHi; omega)

theorem hyperedge_hit_bounds (L W : Nat) (P : Finset Nat) :
    0 ≤ hyperedgeHit L W P ∧ hyperedgeHit L W P ≤ 1 := by
  unfold hyperedgeHit
  split
  · exact span_hit_bounds _ _ _ _
  · norm_num

theorem hyperedge_hit_full (L W : Nat) (P : Finset Nat) (h : P.Nonempty)
    (fits : ∀ p ∈ P, p < L) (hW : L ≤ W) : hyperedgeHit L W P = 1 := by
  have hr := fits _ (Finset.max'_mem _ h)
  simp [hyperedgeHit,h,spanHit,windowWidth,min_eq_left hW,startLo,startHi,
    Nat.sub_eq_zero_of_le (show P.max' h + 1 ≤ L by omega)]

def positionsOf (spans : List BlockSpan) (ids : List Sense) : Finset Nat :=
  ((spans.filter (fun s => ids.contains s.id)).flatMap
    (fun s => (List.range s.size).map (s.start+·))).toFinset

def weightedSum {α : Type*} (weights : List (α × ℚ)) (f : α → ℚ) : ℚ :=
  (weights.map (fun p => p.2 * f p.1)).sum

def unitWeight {α : Type*} (weights : List (α × ℚ)) : Prop :=
  (∀ p ∈ weights, 0 ≤ p.2) ∧ weightedSum weights (fun _ => 1) = 1

theorem weighted_sum_bounds {α : Type*} (weights : List (α × ℚ)) (f : α → ℚ)
    (hw : ∀ p ∈ weights, 0 ≤ p.2) (hf : ∀ a, 0 ≤ f a ∧ f a ≤ 1) :
    0 ≤ weightedSum weights f ∧ weightedSum weights f ≤ weightedSum weights (fun _ => 1) := by
  induction weights with
  | nil => simp [weightedSum]
  | cons p rest ih =>
    obtain ⟨hn,hu⟩ := ih (fun x hx => hw x (List.mem_cons_of_mem _ hx))
    have hp := hw p (by simp)
    have ha := mul_nonneg hp (hf p.1).1
    have hb := mul_le_mul_of_nonneg_left (hf p.1).2 hp
    exact ⟨add_nonneg ha hn,add_le_add hb hu⟩

/-- A finite, exact rational surrogate. Empty dependency lists have value zero. -/
def visibilityScore (L : Nat) (windows : List (Nat × ℚ))
    (edges : List (Finset Nat × ℚ)) : ℚ :=
  weightedSum windows (fun W => weightedSum edges (hyperedgeHit L W))

theorem visibility_score_unit_interval (L : Nat) (windows : List (Nat × ℚ))
    (edges : List (Finset Nat × ℚ)) (hw : unitWeight windows)
    (he : edges = [] ∨ unitWeight edges) :
    0 ≤ visibilityScore L windows edges ∧ visibilityScore L windows edges ≤ 1 := by
  unfold visibilityScore
  have h (W : Nat) : 0 ≤ weightedSum edges (hyperedgeHit L W) ∧
      weightedSum edges (hyperedgeHit L W) ≤ 1 := by
    rcases he with rfl | he
    · norm_num [weightedSum]
    · obtain ⟨ha,hb⟩ := weighted_sum_bounds edges (hyperedgeHit L W) he.1 (hyperedge_hit_bounds L W)
      exact ⟨ha,hb.trans_eq he.2⟩
  obtain ⟨ha,hb⟩ := weighted_sum_bounds windows _ hw.1 h
  exact ⟨ha,hb.trans_eq hw.2⟩

theorem visibility_score_full_window_invariant (L W : Nat) (hW : L ≤ W)
    (edges : List (Finset Nat × ℚ)) (he : ∀ p ∈ edges, p.1.Nonempty ∧ ∀ i ∈ p.1, i < L) :
    visibilityScore L [(W,1)] edges = weightedSum edges (fun _ => 1) := by
  have hz : weightedSum edges (hyperedgeHit L W) = weightedSum edges (fun _ => 1) := by
    unfold weightedSum
    congr 1
    apply List.map_congr_left
    intro p hp
    rw [hyperedge_hit_full _ _ _ (he p hp).1 (he p hp).2 hW]
  simpa [visibilityScore, weightedSum] using hz

def corpusScore (docs : List ℚ) : ℚ := docs.sum / docs.length

theorem corpus_score_permutation_invariant_documents {a b : List ℚ} (h : a.Perm b) :
    corpusScore a = corpusScore b := by simp [corpusScore,h.sum_eq,h.length_eq]

def wholeBlockScore (source : List Token) (blocks : List Acceptance)
    (windows : List (Nat × ℚ)) (edges : List (List Sense × ℚ)) : ℚ :=
  let spans := blockSpans source.length blocks
  visibilityScore (document source blocks).length windows
    (edges.map fun p => (positionsOf spans p.1,p.2))

def lexicalLinks (blocks : List Acceptance) : List (List Sense × ℚ) :=
  let ids := blocks.map (·.candidate.id)
  let pairs := (blocks.flatMap (fun a =>
    (a.record.links.filter ids.contains).map (fun v => (a.candidate.id,v)))).eraseDups
  pairs.map (fun (u,v) => ([u,v],1 / (pairs.length : ℚ)))

theorem lexical_links_weights (blocks : List Acceptance) :
    lexicalLinks blocks = [] ∨ unitWeight (lexicalLinks blocks) := by
  unfold lexicalLinks
  let pairs := (blocks.flatMap (fun a =>
    (a.record.links.filter (blocks.map (·.candidate.id)).contains).map
      (fun v => (a.candidate.id,v)))).eraseDups
  change pairs.map _ = [] ∨ unitWeight (pairs.map _)
  by_cases empty : pairs = []
  · exact Or.inl (by simp [empty])
  · right
    constructor
    · intro x hx
      obtain ⟨⟨u,v⟩,_,rfl⟩ := List.mem_map.mp hx
      positivity
    · have total (xs : List (Sense × Sense)) (weight : ℚ) :
          weightedSum (xs.map (fun (u,v) => ([u,v],weight))) (fun _ => 1) =
            (xs.length : ℚ) * weight := by
        induction xs with
        | nil => simp [weightedSum]
        | cons x xs ih =>
          rcases x with ⟨u,v⟩
          change weight * 1 + weightedSum (xs.map (fun (u,v) => ([u,v],weight))) (fun _ => 1) =
            ((xs.length+1 : Nat) : ℚ) * weight
          rw [ih]
          push_cast
          ring
      rw [total]
      exact mul_one_div_cancel (by exact_mod_cast (List.length_pos_iff.mpr empty).ne')

def referenceWindows : List (Nat × ℚ) := [(32,1/4),(64,1/4),(128,1/4),(256,1/4)]

def lexicalScore (source : List Token) (blocks : List Acceptance) : ℚ :=
  wholeBlockScore source blocks referenceWindows (lexicalLinks blocks)

theorem lexical_score_unit_interval (source : List Token) (blocks : List Acceptance) :
    0 ≤ lexicalScore source blocks ∧ lexicalScore source blocks ≤ 1 := by
  unfold lexicalScore wholeBlockScore
  apply visibility_score_unit_interval
  · constructor
    · intro x hx
      simp [referenceWindows] at hx
      rcases hx with rfl | rfl | rfl | rfl <;> norm_num
    · norm_num [referenceWindows,weightedSum]
  · rcases lexical_links_weights blocks with h | h
    · left
      rw [h]
      rfl
    · right
      constructor
      · intro x hx
        obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hx
        exact h.1 a ha
      · simpa [weightedSum,List.map_map,Function.comp_def] using h.2

inductive Recommendation where
  | first | second | abstain
  deriving DecidableEq, Repr

def recommend (deadZone first second : ℚ) : Recommendation :=
  if deadZone < first-second then .first
  else if deadZone < second-first then .second else .abstain

theorem recommend_abstains_inside (η x y : ℚ) (h : |x-y| ≤ η) :
    recommend η x y = .abstain := by
  have ⟨hl,hu⟩ := abs_le.mp h
  unfold recommend
  rw [if_neg (not_lt.mpr hu),if_neg (by linarith : ¬ η < y-x)]

end RSE.Predictive
