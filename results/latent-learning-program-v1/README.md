# Latent learning across language, agents, and rulemaking

See the [integrated results](run_summary.md), [claim table](stage-7/claim_table.md), and [release manifest](release_manifest.json).

## First delivery

The pinned execution replay matched the archived result and now includes all four template pairings by assigned cases, wiring, arm and seed. Modal confirmed the identities of all 18 saved synthetic 25M restatement, ordered-trace and faded-trace checkpoints.

The fresh diagnosis oracle solved every group. On 320 unfamiliar-wiring groups under unfamiliar wording, faded features scored **1.94%** and the development-selected full-input baseline scored **2.19%**. The primary estimate was **−0.24 percentage points** with a 95% paired training-seed interval of **−0.74 to +0.25**.

Familiar wording on the same groups gave **100%** for faded features, **76.98%** for restatement features, and **2.08%** for the selected input baseline. The faded zero-label probability rule also scored **100%**. This supports later use of the frozen model under familiar wording. The fitted readout and zero-label rule use an output probability for an observed value, so these results alone leave open which internal information the readout uses. The familiar difference had zero observed variation across these six seeds. The seed interval is conditional on the fixed cases and wording families.

The original two Stage 2 replication panels remain sealed. The matched-exposure study used independently generated confirmation and replication configurations.

[Verbatim order](COMPUTE-ORDER.md) · [Protocol](protocol.md) · [Artifact inventory](artifact_inventory.csv) · [Split manifest](split_manifest.json) · [Literature map](literature_map.md) · [Stage 1 replay](stage-1/execution_replay.json) · [Stage 2 report](stage-2-final/run_summary.md) · [Full primary and secondary contrasts](stage-2-final/diagnosis_contrasts.csv) · [Label budget curves](stage-2-final/diagnosis_label_budget_curve.pdf)
