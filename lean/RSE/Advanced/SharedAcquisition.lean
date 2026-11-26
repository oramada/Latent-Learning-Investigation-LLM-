import RSE.Advanced.ObjectiveFamilies
import RSE.Advanced.PlanOptimality
import RSE.SampleComplexity
import Mathlib.Data.ZMod.Basic

namespace RSE.Advanced

noncomputable section

universe u

variable {Θ T U Q A O : Type u} {Act : U → Type u}

/-- A shared tree uses a common action type in its internal nodes. Its leaves
receive the task and the test query together, after acquisition has stopped. -/
def specializeShared (task : U) (legal : O → D) :
    {k : Nat} → Strategy (U × Q) A O k → Strategy Q A D k
  | 0, read => fun q => read (task,q)
  | _+1, Sum.inl read => Sum.inl (fun q => read (task,q))
  | _+1, Sum.inr (o,next) => Sum.inr (legal o,fun a => specializeShared task legal (next a))

theorem specialize_shared_predict (task : U) (legal : O → D)
    (common : O → A) (oracle : D → A) (agree : ∀ o, oracle (legal o) = common o)
    (s : Strategy (U × Q) A O k) (q : Q) :
    predict oracle (specializeShared task legal s) q = predict common s (task,q) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change ((U × Q → A) ⊕ (O × (A → Strategy (U × Q) A O k))) at s
    rcases s with read | ⟨o,next⟩
    · rfl
    · simp only [specializeShared,predict,agree]
      exact ih _

def sharedAcquisitionScore [Fintype Θ] [Fintype T] [Fintype U] [Fintype Q]
    (test : U → Law Q) (target : Θ → U → Q → A) (common : Θ → O → A)
    (prior : Law Θ) (pretrain : Θ → Law T) (tasks : Law U)
    (shared : T → Strategy (U × Q) A O k) : ℝ := by
  classical
  exact expect tasks fun u => expect prior fun θ => expect (pretrain θ) fun t =>
    expect (test u) fun q => bit (predict (common θ) (shared t) (u,q) = target θ u q)

/-- The common acquisition actions embed into each task's own legal actions.
The readout can use the task even when acquisition must precede it. -/
theorem shared_acquisition_label_advantage [Fintype Θ] [Fintype T] [Fintype U]
    [Fintype Q] [Fintype A] [Nonempty A] [∀ u, Fintype (Act u)]
    (problem : (u : U) → Problem Θ Unit Q A (Act u)) (common : Θ → O → A)
    (legal : ∀ u, O → Act u)
    (agree : ∀ u θ o, (problem u).oracle θ () (legal u o) = common θ o)
    (prior : Law Θ) (pretrain : Θ → Law T) (tasks : Law U)
    (shared : T → Strategy (U × Q) A O k) :
    sharedAcquisitionScore (fun u => (problem u).test ()) (fun θ u => (problem u).target θ ())
      common prior pretrain tasks shared ≤
        expect tasks (fun u => bayes (problem u) prior pretrain () k) := by
  classical
  unfold sharedAcquisitionScore
  apply expect_mono
  intro u
  have h := bayes_accuracy_finite (problem u) prior pretrain ()
    (fun t => specializeShared u (legal u) (shared t))
  simpa only [score,reward,specialize_shared_predict u (legal u) _ _ (agree u _)] using h

theorem shared_and_task_specific_optima [Fintype Θ] [Fintype T] [Fintype U]
    [Fintype Q] [Fintype A] [Nonempty A] [Fintype O] [∀ u, Fintype (Act u)]
    (problem : (u : U) → Problem Θ Unit Q A (Act u)) (common : Θ → O → A)
    (legal : ∀ u, O → Act u)
    (agree : ∀ u θ o, (problem u).oracle θ () (legal u o) = common θ o)
    (prior : Law Θ) (pretrain : Θ → Law T) (tasks : Law U) (k : Nat) :
    let shared := sharedAcquisitionScore (fun u => (problem u).test ())
      (fun θ u => (problem u).target θ ()) common prior pretrain tasks (k := k)
    ∃ (s : T → Strategy (U × Q) A O k) (p : ∀ u, T → Strategy Q A (Act u) k),
      (∀ r, shared r ≤ shared s) ∧
      (∀ r : ∀ u, T → Strategy Q A (Act u) k,
        expect tasks (fun u => score (problem u) prior pretrain () (r u)) ≤
          expect tasks (fun u => score (problem u) prior pretrain () (p u))) ∧
      shared s ≤ expect tasks (fun u => score (problem u) prior pretrain () (p u)) := by
  classical
  letI : Nonempty (T → Strategy (U × Q) A O k) := ⟨fun _ => stop _ _ k⟩
  let shared := sharedAcquisitionScore (fun u => (problem u).test ())
    (fun θ u => (problem u).target θ ()) common prior pretrain tasks (k := k)
  refine ⟨best shared,fun u => bestPolicy (problem u) prior pretrain () k,best_ge shared,?_,?_⟩
  · exact fun r => expect_mono tasks (fun u => bayes_accuracy_finite (problem u) prior pretrain () (r u))
  · exact shared_acquisition_label_advantage problem common legal agree prior pretrain tasks _

abbrev TwoBitWorld := Fin 2 → ZMod 2

abbrev TwoBitShared := Strategy (Fin 2 × Unit) (ZMod 2) (Fin 2) 1

def twoBitSharedScore (s : TwoBitShared) : ℝ :=
  sharedAcquisitionScore (fun _ : Fin 2 => point ()) (fun (θ : TwoBitWorld) u _ => θ u)
    (fun θ o => θ o) (Information.uniform TwoBitWorld) (fun _ => point ())
    (Information.uniform (Fin 2)) (fun _ => s)

private theorem two_bit_shared_mean (s : TwoBitShared) :
    twoBitSharedScore s = mean TwoBitWorld (fun θ => mean (Fin 2) (fun i =>
      bit (θ i = predict θ s (i,())))) := by
  classical
  unfold twoBitSharedScore sharedAcquisitionScore
  simp only [expect_point,uniform_expect_mean]
  rw [mean_comm]
  apply mean_congr
  intro θ
  apply mean_congr
  intro i
  unfold bit
  split_ifs <;> aesop

theorem two_bit_shared_upper (s : TwoBitShared) : twoBitSharedScore s ≤ 3/4 := by
  rw [two_bit_shared_mean]
  have hcurve : Latent.curve 2 1 (Latent.chance (ZMod 2)) = 3/4 := by
    norm_num [Latent.curve,Latent.chance,ZMod.card]
  rw [← hcurve]
  change ((Fin 2 × Unit → ZMod 2) ⊕ (Fin 2 × (ZMod 2 → Fin 2 × Unit → ZMod 2))) at s
  rcases s with read | ⟨j,next⟩
  · let p : Latent.Policy 2 (ZMod 2) := ⟨fun _ _ => 0,fun _ i => read (i,())⟩
    exact Latent.dispersed_label_upper (by decide) p 1
  · let p : Latent.Policy 2 (ZMod 2) :=
      ⟨fun _ _ => j,fun r i => next ((r.head?.map Prod.snd).getD 0) (i,())⟩
    exact Latent.dispersed_label_upper (by decide) p 1

theorem two_bit_shared_attainment : ∃ s : TwoBitShared, twoBitSharedScore s = 3/4 := by
  let s : TwoBitShared := Sum.inr ((0 : Fin 2),fun b q => if (0 : Fin 2) = q.1 then b else 0)
  refine ⟨s,?_⟩
  rw [two_bit_shared_mean]
  have he := Latent.dispersed_label_attained (A := ZMod 2) (d := 2) (by decide) 1 (by decide)
  have hcurve : Latent.curve 2 1 (Latent.chance (ZMod 2)) = 3/4 := by
    norm_num [Latent.curve,Latent.chance,ZMod.card]
  rw [hcurve] at he
  exact he

def twoBitTask (u : Fin 2) : Problem TwoBitWorld Unit Unit (ZMod 2) (Fin 2) where
  test _ := point ()
  target θ _ _ := θ u
  oracle θ _ i := θ i

theorem two_bit_specific_perfect (u : Fin 2) :
    ∃ s : Unit → Strategy Unit (ZMod 2) (Fin 2) 1,
      score (twoBitTask u) (Information.uniform TwoBitWorld) (fun _ => point ()) () s = 1 := by
  let s : Unit → Strategy Unit (ZMod 2) (Fin 2) 1 := fun _ => Sum.inr (u,fun b _ => b)
  refine ⟨s,?_⟩
  unfold score reward
  simp only [expect_point,twoBitTask,s,predict,bit,if_pos rfl,if_true,expect_const]

theorem shared_acquisition_strict_example :
    (∀ s : TwoBitShared, twoBitSharedScore s ≤ 3/4) ∧
    (∃ s : TwoBitShared, twoBitSharedScore s = 3/4) ∧
    (∃ policy : Fin 2 → Unit → Strategy Unit (ZMod 2) (Fin 2) 1,
      expect (Information.uniform (Fin 2)) (fun u =>
        score (twoBitTask u) (Information.uniform TwoBitWorld) (fun _ => point ()) () (policy u)) = 1) ∧
    (3/4 : ℝ) < 1 := by
  choose p hp using two_bit_specific_perfect
  exact ⟨two_bit_shared_upper,two_bit_shared_attainment,⟨p,by simp only [hp,expect_const]⟩,
    by norm_num⟩

end
end RSE.Advanced
