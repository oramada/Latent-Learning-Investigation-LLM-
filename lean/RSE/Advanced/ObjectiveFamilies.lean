import RSE.Advanced.ChannelOrder
import RSE.Advanced.AdaptiveLabels

namespace RSE.Advanced

noncomputable section

theorem task_specific_label_advantage [Fintype Θ] [Fintype T] [Fintype U]
    [Fintype Q] [Fintype A] [Fintype O] [Nonempty A]
    (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T) (tasks : Law U)
    (k : Nat) (shared : T → Strategy Q A O k) :
    expect tasks (fun u => score p prior C u shared) ≤
      expect tasks (fun u => bayes p prior C u k) :=
  expect_mono _ fun u => bayes_accuracy_finite p prior C u shared

theorem multiobjective_transfer_law [Fintype Θ] [Fintype T] [Fintype U]
    [Fintype Q] [Fintype A] [Fintype O] [Nonempty A]
    (p : Problem Θ U Q A O) (prior : Law Θ) (C : Θ → Law T) (tasks : Law U)
    (k : Nat) :
    (∀ policy : U → T → Strategy Q A O k,
      expect tasks (fun u => score p prior C u (policy u)) ≤
        expect tasks (fun u => bayes p prior C u k)) ∧
    ∃ policy : U → T → Strategy Q A O k,
      expect tasks (fun u => score p prior C u (policy u)) =
        expect tasks (fun u => bayes p prior C u k) :=
  ⟨fun p' => expect_mono _ (fun u => bayes_accuracy_finite p prior C u (p' u)),
    ⟨fun u => bestPolicy p prior C u k, rfl⟩⟩

-- With one shared label and two uniformly weighted binary coordinates, the
-- optimum is 3/4. Revealing which coordinate matters permits one targeted
-- label and hence accuracy 1.
theorem delayed_objective_strict_example :
    weightedOpt (1/2) (fun _ : Fin 2 => 1/2) ∅ 1 = 3/4 ∧
      (3/4 : ℝ) < 1 := by
  constructor
  · convert uniform_positive_part_formula 2 (by decide) (1/2) ∅ 1 using 1; all_goals norm_num
  · norm_num

end
end RSE.Advanced
