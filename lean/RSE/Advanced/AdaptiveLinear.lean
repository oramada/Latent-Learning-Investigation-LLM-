import RSE.Advanced.LinearTransfer
import RSE.Advanced.PlanOptimality

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

variable {F E V O Q : Type*} [Field F]
variable [AddCommGroup E] [Module F E] [AddCommGroup V] [Module F V]

abbrev AffineWorld (H : E →ₗ[F] V) (base : E) := {θ : E // H θ = H base}

def linearPlanMap (H : E →ₗ[F] V) (label : O → Module.Dual F E) (p : Plan O k) :
    E →ₗ[F] V × (Fin k → F) :=
  H.prod (LinearMap.pi fun i => label (p i))

def linearOracle (H : E →ₗ[F] V) (base : E) (label : O → Module.Dual F E)
    (x : AffineWorld H base) (o : O) : F := label o x.val

def linearPlanFiberEquiv [Fintype E] (H : E →ₗ[F] V) (base : E)
    [Fintype (AffineWorld H base)] (label : O → Module.Dual F E) (p : Plan O k)
    (x : AffineWorld H base) :
    {y // y ∈ fiber (planAnswers (linearOracle H base label) p)
      (planAnswers (linearOracle H base label) p x)} ≃ LinearMap.ker (linearPlanMap H label p) :=
  (show _ ≃ AffineWorld (linearPlanMap H label p) x.val from {
    toFun := fun y => ⟨y.val.val, by
      apply Prod.ext
      · exact y.val.property.trans x.property.symm
      · change planAnswers (linearOracle H base label) p y.val =
          planAnswers (linearOracle H base label) p x
        exact (fiber_mem _ _ _).mp y.property⟩
    invFun := fun y =>
      let z : AffineWorld H base := ⟨y.val, (congrArg Prod.fst y.property).trans x.property⟩
      ⟨z, (fiber_mem _ _ _).mpr (congrArg Prod.snd y.property)⟩
    left_inv := fun _ => rfl
    right_inv := fun _ => rfl }).trans (fiberTranslate _ _)

def linearPlanValue [Fintype F] [Fintype Q]
    (H : E →ₗ[F] V) (label : O → Module.Dual F E) (query : Q → Module.Dual F E)
    (law : Law Q) (p : Plan O k) : ℝ :=
  knownChanceValue law (fun q => query q ∈ knownFunctionals (linearPlanMap H label p))
    (1 / Fintype.card F)

def linearReward [DecidableEq F] [Fintype Q] (H : E →ₗ[F] V) (base : E)
    (query : Q → Module.Dual F E) (law : Law Q) (x : AffineWorld H base) (guess : Q → F) : ℝ :=
  expect law (fun q => bit (query q x.val = guess q))

theorem linear_plan_risk [Fintype E] [Fintype F] [DecidableEq F] [Fintype Q]
    (H : E →ₗ[F] V) (base : E) [Fintype (AffineWorld H base)]
    (label : O → Module.Dual F E) (query : Q → Module.Dual F E) (law : Law Q)
    (p : Plan O k) (x : AffineWorld H base) (guess : Q → F) :
    let res := expect (fiberLaw (planAnswers (linearOracle H base label) p) x)
      (fun z => linearReward H base query law z guess)
    res ≤ linearPlanValue H label query law p ∧
      (guess = (fun q => query q x.val) → res = linearPlanValue H label query law p) := by
  classical
  dsimp only
  let K := LinearMap.ker (linearPlanMap H label p)
  letI : Fintype (LinearMap.ker (linearPlanMap H label p)) := Fintype.ofFinite _
  rw [fiberLaw_reindex _ _ (linearPlanFiberEquiv H base label p x)]
  unfold linearReward linearPlanValue
  rw [← uniform_expect_mean, expect_comm]
  simp_rw [uniform_expect_mean]
  have hq (q : Q) :
      mean K (fun z => bit (query q (((linearPlanFiberEquiv H base label p x).symm z).val.val) = guess q)) =
        @ite ℝ (query q ∈ knownFunctionals (linearPlanMap H label p)) (Classical.propDecidable _)
          (bit (query q x.val = guess q)) (1 / Fintype.card F) := by
    calc
      _ = probability K (fun z => query q (x.val + z.val) = guess q) := by
        apply mean_congr
        intro z
        change bit (query q (z.val + x.val) = guess q) = _
        rw [add_comm z.val x.val]
      _ = _ := linear_query_bayes_accuracy _ _ _ _
  have he : (expect law (fun q => mean K (fun z =>
      bit (query q (((linearPlanFiberEquiv H base label p x).symm z).val.val) = guess q)))) =
      expect law (fun q => @ite ℝ (query q ∈ knownFunctionals (linearPlanMap H label p))
        (Classical.propDecidable _) (bit (query q x.val = guess q)) (1 / Fintype.card F)) :=
    congrArg (expect law) (funext hq)
  rw [he]
  rw [knownChanceValue_expect]
  constructor
  · apply expect_mono
    intro q
    split
    · simpa only [if_pos ‹_›] using bit_le_one (query q x.val = guess q)
    · exact le_rfl
  · intro h
    subst guess
    simp [bit]

/-- Maximizing the mass of the terminal row span solves the adaptive exact-label problem. -/
theorem adaptive_linear_oracle_optimal [Fintype E] [Fintype F] [DecidableEq F]
    [Fintype Q] [Fintype O] [Nonempty O] (H : E →ₗ[F] V) (base : E)
    [Fintype (AffineWorld H base)] (label : O → Module.Dual F E)
    (query : Q → Module.Dual F E) (law : Law Q) (k : Nat) :
    let score := adaptiveScore (linearOracle H base label) (linearReward H base query law) k
    let values := linearPlanValue H label query law (k := k)
    (∀ policy, score policy ≤ values (best values)) ∧
      ∃ policy, score policy = values (best values) := by
  letI : Nonempty (AffineWorld H base) := ⟨⟨base,rfl⟩⟩
  apply exact_oracle_plan_optimal
  · exact fun p x z => (linear_plan_risk H base label query law p x z).1
  · intro p x
    exact ⟨_, (linear_plan_risk H base label query law p x _).2 rfl⟩

/-- A null action is the zero measurement. It lets a policy leave budget unused
and also covers the case of an empty set of available measurements. -/
def optionalLinearLabel (label : O → Module.Dual F E) : Option O → Module.Dual F E :=
  fun o => o.elim 0 label

theorem adaptive_linear_at_most_optimal [Fintype E] [Fintype F] [DecidableEq F]
    [Fintype Q] [Fintype O] (H : E →ₗ[F] V) (base : E)
    [Fintype (AffineWorld H base)] (label : O → Module.Dual F E)
    (query : Q → Module.Dual F E) (law : Law Q) (k : Nat) :
    let access := optionalLinearLabel label
    let score := adaptiveScore (linearOracle H base access) (linearReward H base query law) k
    let values := linearPlanValue H access query law (k := k)
    (∀ policy, score policy ≤ values (best values)) ∧
      ∃ policy, score policy = values (best values) :=
  adaptive_linear_oracle_optimal H base (optionalLinearLabel label) query law k

end
end RSE.Advanced
