# Reproduce the results

Run commands from the repository root or the root of the extracted handoff ZIP.

```bash
python3 -m research.frozen_twin_verify
uv run --no-project --python 3.12 --with pyarrow==19.0.1 python -m research.frozen_prior_report
uv run --no-project --python 3.12 --with pyarrow==19.0.1 --with scipy python -m research.frozen_twin_report
```

The independent simulator checks every generated panel and its renderer families. The historical replay reads the pinned crossed results and the original and corrected remap predictions. The confirmation replay rehashes checkpoint receipts and per-item predictions, recomputes score correctness, and generates seed-level and paired-case tables. It also checks that every ambiguous twin has the same frozen-state hash and that all shared queries have matching commitments. Output manifests record exact files. Use the archived Parquet for the reference predictions; their serialization need not be byte-identical on a different hardware or library environment.

For forward rescoring, the 12 frozen confirmation weights are in `reproduction/checkpoints/`. Use Python 3.12, PyTorch 2.11.0 with CUDA 13.0, scikit-learn 1.6.1, and PyArrow 19.0.1. The deployed image and each source digest are in the code and assay lock.

```bash
python -m research.frozen_twin_replay device-24697 test /tmp/device-replay.parquet
python -m research.frozen_twin_replay maze-24697 repair-test /tmp/maze-replay.parquet
```

The Modal worker `research.frozen_twin_assay_modal` uses H100 80GB, float32 evaluation, and the originally sealed code. The training receipts and deployment sources identify optimizer settings and the full training configuration. The supplemental same-format maze audit is replayable against the sealed original experiment on Modal using `modal run -m research.frozen_twin_maze_audit`. The archive already includes its per-case JSON and summary.

| Artifact | Location inside this result directory |
| --- | --- |
| Exact user order, original design, confirmation lock | `COMPUTE-ORDER.md`, `protocol.md`, `confirmation_protocol.md` |
| Data, split hashes and witnesses | `panels/`, `simulator_verification.json` |
| Original and corrected controls | `stage-0/` |
| Pilot versions, failures, and development-only repair choice | `pilot/`, `pilot-structured/`, `pilot-assay/` |
| Training jobs, torch checkpoints, actual budgets | `confirmation/`, `reproduction/checkpoints/` |
| Final, repair, and supplemental predictions | `confirmation-assay/predictions/`, `supplemental-maze-replay/` |
| Main table, diagnostics, case and seed uncertainty | `metrics/` |
| Citation and artifact inventory | `prior_work.md`, `manifest.json` |

In the upstream repository the immutable source release is `c33791edd712442ffdc603619ee63f91b29da85a`, and its ZIP is `artifacts/latent-learning-program-v1/latent-learning-program-results-final.zip`. The original crossed panel is pinned at `4c96e62acaba8a099c7b551cc42e7f5b3ee7f095`. The original trained backbones remain in Modal with their original receipts. The new ZIP includes the archived historical inputs needed to recalculate the tables; full old backbone weights and the complete previous ZIP remain in their original locations.

Regenerate the paper figure with `uv run --no-project --python 3.12 --with matplotlib python -m research.frozen_twin_figure`. The repair summary uses the two new families as fixed renderings. The main effect tables and figure are the source for manuscript numbers.
