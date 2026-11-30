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

[Verbatim order](../COMPUTE-ORDER.md) · [Design protocol](../protocol.md) · [Literature map](../literature_map.md)
