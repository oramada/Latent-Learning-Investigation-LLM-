import RSE.Advanced.GraphQueryOptimality
import RSE.SampleComplexity
import RSE.Advanced.PlanOptimality

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

variable {C O Q A : Type*}

def mergedComponents (edge : O → C × C) (plan : Plan O k) : Setoid C :=
  ⟨Relation.EqvGen (fun u v => ∃ i, edge (plan i) = (u,v)),
    ⟨Relation.EqvGen.refl, Relation.EqvGen.symm _ _, Relation.EqvGen.trans _ _ _⟩⟩

def pairOracle [Sub A] (edge : O → C × C) (z : C → A) (o : O) : A :=
  difference z (edge o).1 (edge o).2

theorem graph_plan_fiber [AddCommGroup A] (edge : O → C × C) (p : Plan O k)
    (x y : C → A) :
    planAnswers (pairOracle edge) p y = planAnswers (pairOracle edge) p x ↔
      SameDifferences (mergedComponents edge p) y x := by
  constructor
  · intro h u v hc
    rw [diff_preserved_iff_shift]
    induction hc with
    | rel u v hev =>
      obtain ⟨i,hi⟩ := hev
      have he := congrFun h i
      change difference y (edge (p i)).1 (edge (p i)).2 =
        difference x (edge (p i)).1 (edge (p i)).2 at he
      rw [hi] at he
      exact (diff_preserved_iff_shift y x u v).mp he
    | refl => rfl
    | symm _ _ _ ih => exact ih.symm
    | trans _ _ _ _ _ ih₁ ih₂ => exact ih₁.trans ih₂
  · intro h
    funext i
    exact h _ _ (.rel _ _ ⟨i,Prod.eta _⟩)

theorem adaptive_graph_partition_fiber [AddCommGroup A] (edge : O → C × C)
    (ask : Nat → List (O × A) → O) (x y : C → A) (k : Nat) :
    exactTrace ask (pairOracle edge x) k = exactTrace ask (pairOracle edge y) k ↔
      SameDifferences (mergedComponents edge (tracePlan ask (pairOracle edge x) k)) y x := by
  rw [trace_plan_fiber (pairOracle edge), eq_comm, graph_plan_fiber]

def graphFiberEquiv [Fintype C] [Fintype A] [DecidableEq C] [AddCommGroup A]
    (edge : O → C × C) (p : Plan O k) (x : C → A) :
    {y // y ∈ fiber (planAnswers (pairOracle edge) p) (planAnswers (pairOracle edge) p x)} ≃
      (Quotient (mergedComponents edge p) → A) :=
  (Equiv.subtypeEquivRight (fun y => (fiber_mem _ _ _).trans (graph_plan_fiber edge p x y))).trans
    (difference_posterior_component_shifts _ x)

def graphPlanValue [Fintype Q]
    (A : Type*) [Fintype A] (edge : O → C × C) (query : Q → C × C) (law : Law Q)
    (p : Plan O k) : ℝ :=
  knownChanceValue law (fun q => (mergedComponents edge p).r (query q).1 (query q).2)
    (Latent.chance A)

def graphReward [AddCommGroup A] [DecidableEq A] [Fintype Q]
    (query : Q → C × C) (law : Law Q) (base : Q → A) (z : C → A) (guess : Q → A) : ℝ :=
  expect law fun q => bit (difference z (query q).1 (query q).2 + base q = guess q)

theorem graph_plan_risk [Fintype C] [DecidableEq C] [AddCommGroup A] [Fintype A]
    [DecidableEq A] [Fintype Q] (edge : O → C × C) (query : Q → C × C) (law : Law Q)
    (base : Q → A) (p : Plan O k) (x : C → A) (guess : Q → A) :
    let res := expect (fiberLaw (planAnswers (pairOracle edge) p) x)
      (fun z => graphReward query law base z guess)
    res ≤ graphPlanValue A edge query law p ∧
      (guess = (fun q => difference x (query q).1 (query q).2 + base q) →
        res = graphPlanValue A edge query law p) := by
  classical
  let P := mergedComponents edge p
  letI : Fintype (Quotient P) := Fintype.ofFinite _
  rw [fiberLaw_reindex _ _ (graphFiberEquiv edge p x)]
  unfold graphReward
  have hmean (g : (Quotient P → A) → ℝ) :
      expect (Information.uniform (Quotient P → A)) g = mean (Quotient P → A) g := by
    simp only [expect,Information.uniform,mean,← Finset.mul_sum]
    ring
  rw [← hmean, expect_comm]
  simp_rw [hmean]
  have hq (q : Q) :
      mean (Quotient P → A) (fun z =>
        bit (difference ((graphFiberEquiv edge p x).symm z).val (query q).1 (query q).2 + base q = guess q)) =
      @ite ℝ (P.r (query q).1 (query q).2) (Classical.propDecidable _)
        (bit (difference x (query q).1 (query q).2 + base q = guess q)) (Latent.chance A) := by
    calc
      _ = probability (Quotient P → A) (fun z =>
          difference (componentAssignment P x z) (query q).1 (query q).2 = guess q-base q) := by
        apply mean_congr
        intro z
        apply bit_congr
        change _ + base q = guess q ↔ _
        exact eq_sub_iff_add_eq.symm
      _ = _ := by
        rw [difference_query_bayes_accuracy]
        split
        · exact bit_congr eq_sub_iff_add_eq
        · rfl
  simp_rw [hq]
  rw [graphPlanValue, knownChanceValue_expect]
  constructor
  · apply expect_mono
    intro q
    split
    · simpa only [if_pos ‹_›] using bit_le_one (difference x (query q).1 (query q).2 + base q = guess q)
    · exact le_rfl
  · intro h
    subst guess
    simp [bit]

theorem adaptive_merge_optimality [Fintype C] [DecidableEq C] [Fintype O] [Nonempty O]
    [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype Q]
    (edge : O → C × C) (query : Q → C × C) (law : Law Q) (base : Q → A) (k : Nat) :
    let score := adaptiveScore (pairOracle (A := A) edge) (graphReward query law base) k
    let values := graphPlanValue A edge query law (k := k)
    (∀ policy, score policy ≤ values (best values)) ∧
      ∃ policy, score policy = values (best values) := by
  apply exact_oracle_plan_optimal
  · exact fun p x z => (graph_plan_risk edge query law base p x z).1
  · intro p x
    exact ⟨_, (graph_plan_risk edge query law base p x _).2 rfl⟩

theorem merged_components_snoc_le (edge : O → C × C) (plan : Plan O k) (o : O)
    {a b : C} (h : (mergedComponents edge plan).r a b) :
    (mergedComponents edge (Fin.snoc plan o)).r a b := by
  induction h with
  | rel u v he =>
    obtain ⟨i, hi⟩ := he
    exact .rel _ _ ⟨i.castSucc, by rwa [Fin.snoc_castSucc]⟩
  | refl => exact .refl _
  | symm _ _ _ ih => exact .symm _ _ ih
  | trans _ _ _ _ _ ih₁ ih₂ => exact .trans _ _ _ ih₁ ih₂

def adaptiveMergeCurve [Fintype O] [Nonempty O] [Fintype Q] (A : Type*) [Fintype A]
    (edge : O → C × C) (query : Q → C × C) (law : Law Q) (k : Nat) : ℝ :=
  let value := graphPlanValue A edge query law (k := k)
  value (best value)

theorem adaptive_merge_curve_mono [Fintype O] [Nonempty O] [Fintype Q]
    (A : Type*) [Fintype A] [Nonempty A] (edge : O → C × C)
    (query : Q → C × C) (law : Law Q) :
    Monotone (adaptiveMergeCurve A edge query law) := by
  apply monotone_nat_of_le_succ
  intro k
  let p := best (graphPlanValue A edge query law (k := k))
  let o : O := Classical.choice ‹Nonempty O›
  have h : graphPlanValue A edge query law p ≤ graphPlanValue A edge query law (Fin.snoc p o) :=
    knownChanceValue_mono law (Latent.chance_le_one A)
      (fun _ => merged_components_snoc_le edge p o)
  exact h.trans (best_ge (graphPlanValue A edge query law) _)

theorem adaptive_merge_label_threshold [Fintype C] [DecidableEq C] [Fintype O] [Nonempty O]
    [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype Q]
    (edge : O → C × C) (query : Q → C × C) (law : Law Q) (base : Q → A)
    (a : ℝ) (k : Nat) :
    reaches (labelComplexity (adaptiveMergeCurve A edge query law) a) k ↔
      ∃ policy, a ≤ adaptiveScore (pairOracle (A := A) edge) (graphReward query law base) k policy := by
  rw [label_complexity_threshold_iff _ (adaptive_merge_curve_mono A edge query law)]
  obtain ⟨upper,p,hp⟩ := adaptive_merge_optimality edge query law base k
  exact ⟨fun h => ⟨p,h.trans_eq hp.symm⟩,fun ⟨p,h⟩ => h.trans (upper p)⟩

theorem randomized_adaptive_merge_bound [Fintype C] [DecidableEq C] [Fintype O] [Nonempty O]
    [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype Q] [Fintype Seed]
    (edge : O → C × C) (query : Q → C × C) (law : Law Q) (base : Q → A) (k : Nat)
    (seed : Law Seed) (policy : Seed → AdaptiveReadout O A (Q → A)) :
    expect seed (fun s => adaptiveScore (pairOracle (A := A) edge)
      (graphReward query law base) k (policy s)) ≤ adaptiveMergeCurve A edge query law k :=
  independent_policy_mixture_bound seed _ _
    (fun s => (adaptive_merge_optimality edge query law base k).1 (policy s))

/-- A null action adds a loop, leaving the connected components unchanged. -/
def optionalPairEdge (origin : C) (edge : O → C × C) : Option O → C × C :=
  fun o => o.elim (origin,origin) edge

theorem adaptive_merge_at_most_optimal [Fintype C] [DecidableEq C] [Fintype O]
    [AddCommGroup A] [Fintype A] [DecidableEq A] [Fintype Q] (origin : C)
    (edge : O → C × C) (query : Q → C × C) (law : Law Q) (base : Q → A) (k : Nat) :
    let access := optionalPairEdge origin edge
    let score := adaptiveScore (pairOracle (A := A) access) (graphReward query law base) k
    let values := graphPlanValue A access query law (k := k)
    (∀ policy, score policy ≤ values (best values)) ∧
      ∃ policy, score policy = values (best values) :=
  adaptive_merge_optimality (optionalPairEdge origin edge) query law base k

end
end RSE.Advanced
