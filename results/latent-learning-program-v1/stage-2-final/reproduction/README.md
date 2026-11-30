# Reproduce the scored diagnosis

Start at the rse-lean root with the archived research source. Keep the included scored panel files at the paths in the bundle. They contain the forward reference, exact graphs, and both prompts. SHA-256 identities are in the final lock and the split manifest.

```sh
uv run --no-project --python 3.12 --with pyarrow==19.0.1 --with scipy --with matplotlib python -m research.latent_diagnosis_report results/latent-learning-program-v1/stage-2-final
```

Raw Parquet rows contain stable case IDs, candidate scores, target and strict result, backbone arm and training seed in the consolidated file, nested fitting draw, fitting budget in groups and cases, and the wording and wiring conditions. For Stage 1, use the original repository clone with the pinned archive commit and run the command in the execution replay manifest.
