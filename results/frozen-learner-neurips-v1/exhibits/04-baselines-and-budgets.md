# Exhibit 4 · Baselines, historical controls, and budgets

## Historical controls

The original crossed panel is pinned to `4c96e62acaba8a099c7b551cc42e7f5b3ee7f095`. The ordered-trace arm was rescored on the original prompts, using the checkpoint hashes from its training receipts. On 25M synthetic held-out wiring, ordered traces achieved 100.00% strict pairs on the familiar wording and 0.42% on unfamiliar wording. Faded traces reached 100.00% and 0.68%. At 100M, ordered traces achieved 100.00% and 1.93%, and faded traces reached 67.60% and 1.41%. The old wording collapse is present in either trace schedule.

The remapped control trained under (y_{mathrm{model}}=(y_{mathrm{native}}+1)mod 5). Using the intended model index changed the reported 25M synthetic diagnosis result from 28.20% to 100.00% in familiar wording and from 1.67% to 2.42% in unfamiliar wording. At 100M, the correction changed 19.56% to 100.00% and 2.73% to 2.63%, respectively. The original intervention and replication rows, all other cells, and checkpoint receipts are included.

## What each baseline receives

| Reader | Input or state |
| --- | --- |
| Empty history | Same architecture and public fields with constant masked observation records |
| Fixed classical readout | Raw logs and public device metadata, with the same explicit query fields and fit budget as the neural-feature readouts |
| Untrained features | Frozen random initialization, same raw stream, same pooling and readout fit |
| Structured logged replay | Original evidence only. Enumerates four device ports or uses observed undirected maze transitions and the shared admissible topology |
| Learned graph reader | The learned device forward probabilities over a fixed query bank, or the learned maze transition estimates, decoded into a graph and executed with shared deterministic code |
| Full-world oracle | Actual port or complete maze map |
| Canonical interface | Same frozen state with verified query slots; the underlying world still has to be inferred from that state |

The structured logged replay compares four admissible device ports against the eight exposure observations. The graph extraction from the device network evaluates 36 fixed legal input combinations. The neural maze transition reader evaluates 64 state-action hypotheses and uses the known grid geometry in graph reconstruction. Post-reveal maze execution uses the same 32-step feedback horizon for all planners. The original map planner is a reference. The neural maze effect is reported separately with learned transition inputs.

## Compute and failures

| Phase | Jobs | Measured seconds |
| --- | ---: | ---: |
| Initial neural pilots, training | 4 | 55.91 |
| Rule-informed device qualification, training | 2 | 26.29 |
| Pilot readout and route scoring | 4 | 6.96 |
| Confirmation training | 12 | 145.83 |
| Confirmation scoring, including repair | 12 | 171.32 |

Times are summed training CUDA-event durations or measured end-to-end scoring sections on H100 workers, as indicated in each receipt. They exclude startup, queue, transfer, historical GPU time and any uninstrumented work inside the worker. The historical jobs retain Modal call IDs. No separate GPU kernel time was archived for those jobs. The two unstructured device pilots averaged near five-way chance on informative forward prediction and remain in the ledger. A transport retry for one maze prediction file reused the successful scored output after a connection loss. There were no final case or seed exclusions.

The confirmatory device Transformer had 228,489 parameters. Each of six models trained for 2,200 updates at batch 72 over eight-record history examples. Its deterministic compatibility vector uses the public rules and observed records. The maze Transformer had 229,456 parameters and predicted goal-free state transitions using 48-record histories. Its initialization and architecture remain fixed within each paired evidence evaluation. The checkpoint metadata export records training examples, realized exposure, loss, forward accuracy and calibration. The 8- and 32-group probes share a fixed regularization setting and identical fitting observations. The two-wording repair compares equal slot-label budgets and leaves the world model frozen.

[Original and corrected tables](../stage-0/run_summary.md) · [Run accounting](../metrics/compute.csv) · [Exclusions, pilot failures and transport recovery](../metrics/exclusions_and_failures.csv)

The supplementary maze serialization and untrained-decoder comparison added six H100 calls and 2.46 seconds of measured scoring time. The main inference worker and learned checkpoints were reused.
