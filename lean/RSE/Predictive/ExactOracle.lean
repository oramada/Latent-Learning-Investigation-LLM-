import RSE.Predictive.LocalOptimizer

namespace RSE.Predictive

def enumerationOracle (score : Blocks → ℚ) (blocks : Blocks) : Blocks :=
  bestLayout score blocks blocks.permutations

theorem enumeration_oracle_global_optimum (score : Blocks → ℚ) (blocks l : Blocks)
    (h : l.Perm blocks) :
    (enumerationOracle score blocks).Perm blocks ∧
    score l ≤ score (enumerationOracle score blocks) ∧
    (score l = score (enumerationOracle score blocks) →
      ¬keyLess l (enumerationOracle score blocks)) := by
  constructor
  · rcases List.mem_cons.mp (best_layout_member score blocks blocks.permutations) with he | he
    · rw [enumerationOracle,he]
    · exact List.mem_permutations.mp he
  · exact best_layout_beats score blocks _ l (List.mem_cons_of_mem _ (List.mem_permutations.mpr h))

def surrogateGap (score : Blocks → ℚ) (blocks l : Blocks) : ℚ :=
  score (enumerationOracle score blocks) - score l

theorem optimizer_certified_surrogate_gap (score : Blocks → ℚ) (blocks : Blocks)
    (fuel : Nat) (seeds : List UInt64) :
    0 ≤ surrogateGap score blocks (optimize score fuel blocks seeds) ∧
      ∀ l, l.Perm blocks →
        score l - score (optimize score fuel blocks seeds) ≤
          surrogateGap score blocks (optimize score fuel blocks seeds) := by
  constructor
  · exact sub_nonneg.mpr ((enumeration_oracle_global_optimum score blocks _
      (optimizer_legal score fuel blocks seeds)).2.1)
  · exact fun l h => sub_le_sub_right (enumeration_oracle_global_optimum score blocks l h).2.1 _

end RSE.Predictive
