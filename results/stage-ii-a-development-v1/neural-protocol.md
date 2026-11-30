# Stage II-A neural calibration

The Transformer receives a public window-start token followed by tagged displayed shares. A fixed terminal token supplies features to a categorical head for every coordinate. Three training treatments share that head and supervision to the exact transcript posterior on training worlds. The treatments use Brier training alone, Brier plus causal next-token prediction, and Brier plus next-token prediction plus a JEPA-style latent loss. This design tests the incremental objectives with the supervised head present in every arm. Checkpoint scores are simplex-valued at inference.

The hybrid student predicts a detached EMA embedding of the last public window from its causal prefix, which ends before that window. The EMA branch reads only that window and its delimiters. Its output stays out of the categorical decoder. CPU conformance checks confirmed that changing all withheld tokens leaves prefix hidden states invariant and that the full-pass prefix equals a separate prefix forward pass. The released resource records include the extra EMA forward tokens. The latent residual is an objective diagnostic. The certificate consumes categorical squared posterior error or decoded-summary mismatch.

The first development schedule used 400 steps per run on three small targets. The second uses 3,200 steps on the local and mixed-arity targets. Both use the same architecture and 64 independently sampled training worlds per step. Each run evaluates a fixed last checkpoint on two separately seeded 1,024-library development samples, one for error budgets and the other for paired behavior.

On the 400-step schedule, the local arm's weighted posterior excess was about 0.189 across objectives, near the excess of returning the uniform posterior for every input. The exact zero-label layout advantage for that task was 18.79 points, while the three neural paired estimates were within 2.54 points of zero. The highest-information arms in the other small tasks showed similar sensitivity limits. [400-step reports](neural-400-step.json)

After 3,200 updates, the favorable local arm still had weighted excess of 0.1883–0.1884. In the mixed-arity stress case, the favorable arm had excess of 0.3300–0.3306. Across the six paired development comparisons, the observed zero-label differences were within 1.76 points of zero. The locked run uses this longer schedule and retains all arms even when a predictor fails to learn the available shares. These single-block results are development diagnostics. [3,200-step reports](neural-3200-step.json)

```sh
python -m research.stage_ii_a_neural configs/stage-ii-a-development-v1.json \
  artifacts/stage-ii-a-neural-development-v1 --target local-four-draws \
  --target competing-10 --target three-share-stress --steps 400 --batch 64 --count 1024

python -m research.stage_ii_a_neural configs/stage-ii-a-development-v1.json \
  artifacts/stage-ii-a-neural-development-v2 --target local-four-draws \
  --target three-share-stress --steps 3200 --batch 64 --count 1024
```
