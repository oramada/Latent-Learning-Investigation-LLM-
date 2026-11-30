# Reproduction and release

Use the code commit in the handoff manifest. Every Modal study has its lock and call ledger. Saved train and inference outputs are hashed. Stage 1 cites the independently pinned first crossed-study code commit. Large backbone weights remain in the identified Modal volume. The manifests list byte hashes and the checkpoint receipt location.

From the repository root, replay the released tables with these commands. Scoring the inference jobs again requires the registered checkpoint volumes and Python versions recorded by the worker definitions.

```bash
uv run --no-project --python 3.12 --with pyarrow==19.0.1 --with scipy --with matplotlib python -m research.latent_diagnosis_report results/latent-learning-program-v1/stage-2-final
uv run --no-project --python 3.12 --with pyarrow==19.0.1 --with scipy python -m research.latent_exposure_report readout-confirmation
uv run --no-project --python 3.12 --with matplotlib python -m research.latent_exposure_figures
uv run --no-project --python 3.12 --with pyarrow==19.0.1 --with scipy python -m research.latent_storage_report
uv run --no-project --python 3.12 --with scipy python -m research.latent_followup_report activation
uv run --no-project --python 3.12 --with scipy python -m research.latent_followup_report shortcut
uv run --no-project --python 3.12 --with scipy python -m research.latent_followup_report budget
uv run --no-project --python 3.12 --with pyarrow==19.0.1 --with scipy python -m research.latent_exposure_motifs
uv run --no-project --python 3.12 --with pyarrow==19.0.1 python -m research.latent_maze_sensitivity
uv run --no-project --python 3.12 --with numpy --with matplotlib python -m research.latent_docket_report
```

The rulemaking release links to source records by docket, document, claim, provision, and response IDs. The public corpus revision and individual partition hashes are in the data inventory. We release menus and outcomes with provenance IDs. The original public comment text stays in the referenced corpus and the local scoped input.

[Verbatim order](../design/COMPUTE-ORDER.md) · [Design protocol](../design/protocol.md) · [Literature map](../design/literature_map.md)

## Cross-scale and published-response follow-up

The 100M worker uses the prior training body with a registered scale and scale-specific warmups. The historic 25M Modal deployment remains pinned to its original code. Use the historical commit for byte-exact recreation of its earlier worker. The new scale-specific run uses the files and hashes in its training and readout locks.

```bash
uv run --no-project --python 3.12 --with pyarrow==19.0.1 --with scipy --with matplotlib python -m research.latent_exposure_scale_report
uv run --no-project --python 3.12 --with numpy --with matplotlib python -m research.latent_response_report
python3 -m research.latent_closure
```

The original response source and comment text can be retrieved from the URLs and hashes in the source manifest and witness index. The adjudication file retains the relevant final-rule paragraph numbers and a reason for each positive, negative, or unknown decision. The held-out calibration predictions are part of the release.

[Scale replication](../stage-3/replication-100m/run_summary.md) · [Published-response audit](../stage-6/response-audit-v1/run_summary.md)
