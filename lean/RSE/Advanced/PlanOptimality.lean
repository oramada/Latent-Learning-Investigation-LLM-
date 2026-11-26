import RSE.Advanced.AdaptiveOracle
import RSE.BoundedHistory

open scoped BigOperators

namespace RSE.Advanced

noncomputable section

variable {Ω O A D T Z : Type*}

abbrev Plan (O : Type*) (k : Nat) := Fin k → O

def planAnswers (eval : Ω → O → A) (p : Plan O k) (x : Ω) : Fin k → A :=
  fun i => eval x (p i)

def fiber [Fintype Ω] (f : Ω → T) (t : T) : Finset Ω := by
  classical
  exact Finset.univ.filter fun x => f x = t

@[simp] theorem fiber_mem [Fintype Ω] (f : Ω → T) (t : T) (x : Ω) :
    x ∈ fiber f t ↔ f x = t := by classical simp [fiber]

theorem sum_fiber_equiv [Fintype Ω] [Fintype Z] (f : Ω → T) (t : T)
    (e : {x // x ∈ fiber f t} ≃ Z) (pay : Ω → ℝ) :
    (∑ x ∈ fiber f t, pay x) = ∑ z : Z, pay (e.symm z).val := by
  classical
  rw [← Finset.sum_attach]
  exact Fintype.sum_equiv e _ _ (fun x => by simp)

def fiberLaw [Fintype Ω] (f : Ω → T) (x : Ω) : Law Ω := by
  classical
  let s := fiber f (f x)
  have hn : s.card ≠ 0 := (Finset.card_pos.mpr ⟨x,(fiber_mem f _ x).mpr rfl⟩).ne'
  refine ⟨fun y => if y ∈ s then 1/(s.card : ℝ) else 0, ?_, ?_⟩
  · intro y
    dsimp only []
    split <;> positivity
  · rw [← Finset.sum_filter]
    have he : Finset.univ.filter (fun y => y ∈ s) = s := by ext; simp
    rw [he]
    have hc : (s.card : ℝ) ≠ 0 := by exact_mod_cast hn
    simp [hc]

theorem fiberLaw_expect [Fintype Ω] (f : Ω → T) (x : Ω) (pay : Ω → ℝ) :
    expect (fiberLaw f x) pay =
      (∑ y ∈ fiber f (f x), pay y) / (fiber f (f x)).card := by
  classical
  unfold expect fiberLaw
  simp only [ite_mul, zero_mul, ← Finset.sum_filter, ← Finset.mul_sum]
  have he : Finset.univ.filter (fun y => y ∈ fiber f (f x)) = fiber f (f x) := by ext; simp
  rw [he]
  ring

theorem fiberLaw_reindex [Fintype Ω] [Fintype Z] (f : Ω → T) (x : Ω)
    (e : {y // y ∈ fiber f (f x)} ≃ Z) (pay : Ω → ℝ) :
    expect (fiberLaw f x) pay = mean Z (fun z => pay (e.symm z).val) := by
  rw [fiberLaw_expect, sum_fiber_equiv f _ e pay, mean]
  have h := Fintype.card_congr e
  rw [Fintype.card_coe] at h
  rw [h]

theorem exactTrace_length (ask : Nat → List (O × A) → O) (eval : O → A) (k : Nat) :
    (exactTrace ask eval k).length = k := by induction k <;> simp_all [exactTrace]

def tracePlan (ask : Nat → List (O × A) → O) (eval : O → A) (k : Nat) : Plan O k :=
  fun i => ((exactTrace ask eval k).get (Fin.cast (exactTrace_length ask eval k).symm i)).1

theorem trace_plan_fiber (eval : Ω → O → A) (ask : Nat → List (O × A) → O)
    (k : Nat) (x y : Ω) :
    exactTrace ask (eval x) k = exactTrace ask (eval y) k ↔
    planAnswers eval (tracePlan ask (eval x) k) x = planAnswers eval (tracePlan ask (eval x) k) y := by
  rw [adaptive_trace_fiber]
  constructor
  · intro h
    funext i
    let t := exactTrace ask (eval x) k
    let j := Fin.cast (exactTrace_length ask (eval x) k).symm i
    have hs := exact_trace_sound ask (eval x) k (t.get j) (List.get_mem _ _)
    exact hs.trans (h (t.get j) (List.get_mem _ _)).symm
  · intro h pair hp
    obtain ⟨j,he⟩ := List.get_of_mem hp
    let i := Fin.cast (exactTrace_length ask (eval x) k) j
    have hi := congrFun h i
    have hj : Fin.cast (exactTrace_length ask (eval x) k).symm i = j := by
      apply Fin.ext
      rfl
    change eval x (((exactTrace ask (eval x) k).get
      (Fin.cast (exactTrace_length ask (eval x) k).symm i))).1 =
      eval y (((exactTrace ask (eval x) k).get
      (Fin.cast (exactTrace_length ask (eval x) k).symm i))).1 at hi
    rw [hj, he] at hi
    exact hi.symm.trans (exact_trace_sound ask (eval x) k pair hp)

def followPlan (p : Plan O k) (fallback : O) (n : Nat) (_ : List (O × A)) : O :=
  if h : n < k then p ⟨n,h⟩ else fallback

theorem run_plan_mem (p : Plan O k) (fallback : O) (eval : O → A) (n : Nat)
    (hn : n ≤ k) (o : O) (a : A) :
    (o,a) ∈ exactTrace (followPlan p fallback) eval n ↔
      ∃ i : Fin k, i.val < n ∧ o = p i ∧ a = eval (p i) := by
  induction n with
  | zero => simp [exactTrace]
  | succ n ih =>
    have h := show n < k by omega
    rw [exactTrace, List.mem_cons, ih (by omega)]
    simp only [followPlan, dif_pos h, Prod.mk.injEq]
    constructor
    · rintro (⟨he, ha⟩ | ⟨i,hi,ho,ha⟩)
      · exact ⟨⟨n,h⟩,Nat.lt_succ_self n,he,ha⟩
      · exact ⟨i,by omega,ho,ha⟩
    · rintro ⟨i,hi,ho,ha⟩
      by_cases ht : i.val < n
      · exact Or.inr ⟨i,ht,ho,ha⟩
      · have he : i = ⟨n,h⟩ := Fin.ext (show i.val = n by omega)
        exact Or.inl ⟨ho.trans (congrArg p he), ha.trans (congrArg (eval ∘ p) he)⟩

theorem follow_plan_fiber (eval : Ω → O → A) (p : Plan O k) (fallback : O) (x y : Ω) :
    exactTrace (followPlan p fallback) (eval x) k = exactTrace (followPlan p fallback) (eval y) k
      ↔ planAnswers eval p x = planAnswers eval p y := by
  rw [adaptive_trace_fiber]
  constructor
  · intro h
    funext i
    have hm := (run_plan_mem p fallback (eval x) k le_rfl _ _).mpr ⟨i,i.isLt,rfl,rfl⟩
    exact (h (p i,eval x (p i)) hm).symm
  · intro h pair hp
    obtain ⟨o,a⟩ := pair
    obtain ⟨i,_,rfl,rfl⟩ := (run_plan_mem p fallback (eval x) k le_rfl _ _).mp hp
    exact (congrFun h i).symm

structure AdaptiveReadout (O A D : Type*) where
  ask : Nat → List (O × A) → O
  readout : List (O × A) → D

def adaptiveScore [Fintype Ω] (eval : Ω → O → A) (pay : Ω → D → ℝ)
    (k : Nat) (p : AdaptiveReadout O A D) : ℝ :=
  mean Ω fun x => pay x (p.readout (exactTrace p.ask (eval x) k))

-- Fixed-plan risk is evaluated inside each response fiber. This is the
-- only model-specific premise. The transcript refines the same fiber
-- even when its actions were selected adaptively.
theorem exact_oracle_plan_optimal [Fintype Ω] [Nonempty Ω] [Fintype O] [Nonempty O]
    (eval : Ω → O → A) (pay : Ω → D → ℝ) (k : Nat)
    (value : Plan O k → ℝ)
    (cellUpper : ∀ p x z, expect (fiberLaw (planAnswers eval p) x) (fun y => pay y z) ≤ value p)
    (cellAttain : ∀ p x, ∃ z, expect (fiberLaw (planAnswers eval p) x) (fun y => pay y z) = value p) :
    (∀ p, adaptiveScore eval pay k p ≤ value (best value)) ∧
    ∃ p, adaptiveScore eval pay k p = value (best value) := by
  classical
  let vmax := value (best value)
  have decompose (tr : Ω → List (O × A)) (f : List (O × A) → D) :
      mean Ω (fun y => pay y (f (tr y))) =
      (∑ t ∈ Finset.univ.image tr, ∑ y ∈ fiber tr t, pay y (f t)) / (Fintype.card Ω : ℝ) := by
    unfold mean
    congr 1
    rw [← Finset.sum_fiberwise_of_maps_to (s := Finset.univ) (t := Finset.univ.image tr)
      (g := tr) (fun y _ => Finset.mem_image.mpr ⟨y,Finset.mem_univ _,rfl⟩)]
    apply Finset.sum_congr rfl
    intro t _
    rw [show (Finset.univ.filter fun y => tr y = t) = fiber tr t by ext; simp]
    apply Finset.sum_congr rfl
    intro y hy
    exact congrArg (fun t => pay y (f t)) ((fiber_mem tr t y).mp hy)
  have counts (tr : Ω → List (O × A)) :
      (∑ t ∈ Finset.univ.image tr, ((fiber tr t).card : ℝ)) = Fintype.card Ω := by
    have h := (Finset.card_eq_sum_card_image (f := tr) (s := Finset.univ)).symm
    have he (t : List (O × A)) :
        (fiber tr t).card = (Finset.univ.filter fun y => tr y = t).card := by
      congr 1
      ext y
      simp
    simp_rw [he]
    rw [← Nat.cast_sum, h, Finset.card_univ]
  have cell (ask : Nat → List (O × A) → O) (x : Ω) :
      fiber (fun y => exactTrace ask (eval y) k) (exactTrace ask (eval x) k) =
        fiber (planAnswers eval (tracePlan ask (eval x) k)) (planAnswers eval (tracePlan ask (eval x) k) x) := by
    ext y
    simp only [fiber_mem]
    exact ⟨fun h => ((trace_plan_fiber eval ask k x y).mp h.symm).symm,
      fun h => ((trace_plan_fiber eval ask k x y).mpr h.symm).symm⟩
  constructor
  · intro p
    let tr := fun y => exactTrace p.ask (eval y) k
    rw [adaptiveScore, decompose tr]
    apply (div_le_iff₀ (card_pos_real Ω)).mpr
    calc
      _ ≤ ∑ t ∈ Finset.univ.image tr, ((fiber tr t).card : ℝ) * vmax := by
        apply Finset.sum_le_sum
        intro t ht
        obtain ⟨x,_,rfl⟩ := Finset.mem_image.mp ht
        rw [cell p.ask x]
        have h := cellUpper (tracePlan p.ask (eval x) k) x (p.readout (tr x))
        rw [fiberLaw_expect] at h
        have hc : 0 < ((fiber (planAnswers eval (tracePlan p.ask (eval x) k))
            (planAnswers eval (tracePlan p.ask (eval x) k) x)).card : ℝ) := by
          exact_mod_cast Finset.card_pos.mpr ⟨x,(fiber_mem _ _ _).mpr rfl⟩
        exact ((div_le_iff₀ hc).mp h).trans
          (by rw [mul_comm]; exact mul_le_mul_of_nonneg_left (best_ge value _) hc.le)
      _ = _ := by rw [← Finset.sum_mul, counts, mul_comm]
  · let p := best value
    let ask := followPlan (A := A) p (Classical.choice ‹Nonempty O›)
    let tr := fun y => exactTrace ask (eval y) k
    let representative (t : List (O × A)) := if h : ∃ x, tr x = t then
      Classical.choose h else Classical.choice ‹Nonempty Ω›
    let out (t : List (O × A)) := Classical.choose (cellAttain p (representative t))
    refine ⟨⟨ask,out⟩, ?_⟩
    rw [adaptiveScore, decompose tr]
    apply (div_eq_iff (card_pos_real Ω).ne').mpr
    calc
      _ = ∑ t ∈ Finset.univ.image tr, ((fiber tr t).card : ℝ) * vmax := by
        apply Finset.sum_congr rfl
        intro t ht
        obtain ⟨x,_,hx⟩ := Finset.mem_image.mp ht
        have hx' : tr (representative t) = t := by
          unfold representative
          have hex : ∃ x, tr x = t := ⟨x,hx⟩
          rw [dif_pos hex]
          exact Classical.choose_spec hex
        have hf : fiber tr t = fiber (planAnswers eval p) (planAnswers eval p (representative t)) := by
          ext y
          rw [fiber_mem, fiber_mem]
          calc
            tr y = t ↔ tr y = tr (representative t) := by simp only [hx']
            _ ↔ _ := follow_plan_fiber eval p _ _ _
        rw [hf]
        have he := Classical.choose_spec (cellAttain p (representative t))
        rw [fiberLaw_expect] at he
        have hn : ((fiber (planAnswers eval p) (planAnswers eval p (representative t))).card : ℝ) ≠ 0 := by
          exact_mod_cast (Finset.card_pos.mpr ⟨representative t,(fiber_mem _ _ _).mpr rfl⟩).ne'
        rw [mul_comm]
        exact (div_eq_iff hn).mp he
      _ = _ := by rw [← Finset.sum_mul, counts, mul_comm]

theorem uniform_expect_mean [Fintype Ω] [Nonempty Ω] (f : Ω → ℝ) :
    expect (Information.uniform Ω) f = mean Ω f := by
  simp only [expect, Information.uniform, mean, ← Finset.mul_sum]
  ring

/-- Weighted Bayes score when a public event specifies which targets are known. -/
def knownChanceValue [Fintype Q] (law : Law Q) (known : Q → Prop) (c : ℝ) : ℝ :=
  c + (1-c) * Information.mass law known

theorem knownChanceValue_expect [Fintype Q] (law : Law Q) (known : Q → Prop) (c : ℝ) :
    knownChanceValue law known c =
      expect law (fun q => @ite ℝ (known q) (Classical.propDecidable _) 1 c) := by
  classical
  unfold knownChanceValue Information.mass
  have hc : c = ∑ q, law.weight q * c := (expect_const law c).symm
  nth_rw 1 [hc]
  unfold expect
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro q _
  by_cases h : known q
  · simp [h]; ring
  · simp [h]

theorem independent_policy_mixture_bound [Fintype Seed] (seed : Law Seed) (run : Seed → ℝ)
    (bound : ℝ) (h : ∀ s, run s ≤ bound) : expect seed run ≤ bound :=
  (expect_mono seed h).trans_eq (expect_const seed bound)

theorem knownChanceValue_mono [Fintype Q] (law : Law Q) {p q : Q → Prop}
    {c : ℝ} (hc : c ≤ 1) (h : ∀ x, p x → q x) :
    knownChanceValue law p c ≤ knownChanceValue law q c := by
  classical
  simp only [knownChanceValue_expect]
  apply expect_mono
  intro x
  by_cases hp : p x
  · simp [hp,h x hp]
  · by_cases hq : q x <;> simp [hp,hq,hc]

end
end RSE.Advanced
