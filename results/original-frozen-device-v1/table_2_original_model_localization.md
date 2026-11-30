# Original-model localization

The primary hidden site is the residual after block index 4 at the end of the alpha connection clause. All rows below use the same development budget, 128 groups, 256 device labels, and three renderings per labeled device. The hidden, input-only and untrained probes use the same feature width and multinomial capacity. The table joins the original answer and wire prediction by exact graph ID and rendering.

| Wording and probe | Wire accuracy | Both wires correct | Wire correct / digit wrong | Wire wrong / digit correct |
| --- | ---: | ---: | ---: | ---: |
| Familiar, original-model hidden | 24.53% | 6.67% | 0 / 1,920 | 1,449 / 1,920 |
| New, original-model hidden | 26.56% | 2.08% | 3,245 / 15,360 | 2,305 / 15,360 |
| New, matched input-only | 61.45% | 41.72% | 7,471 / 15,360 | 1,173 / 15,360 |
| New, matched untrained features | 32.06% | 6.48% | 3,911 / 15,360 | 2,126 / 15,360 |
| New, frequency | 25.31% | 0.00% | 3,117 / 15,360 | 2,369 / 15,360 |
| New, audited graph parser | 100.00% | 100.00% | 12,220 / 15,360 | 0 / 15,360 |

The learned hidden probe underperformed both matched input-only and untrained controls. Its 26.56% accuracy and the 3,245 wire/digit disagreements do not establish reliable hidden-state recovery. The audited parser reflects the ordered connection stated in the input. The raw probe and forward logits expose per-family scores, the common pre-answer site, and the subset where both unpatched answers failed.

## Prespecified development positive control

| Cohort | Lead development site | Selective swap strict both-directions | Identity sham | Width-matched | Target wire after edit | Other-port predictions preserved | Foil strict before → after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 25M E | Block index 4, clause end | 0/128 | 0/128 | 0/128 | 27.34% | 100% | 100% → 100% |
| Original 100M C | Block index 12, clause end | 0/128 | 0/128 | 0/128 | 26.95% | 100% | 100% → 100% |

The denominators are 64 validation pairs × two development seeds per scale. The development effect versus sham was zero at every tested site. The development paired intervals over seed and pair are zero-width for the strict main effect because every compared pair scored zero in both conditions. This is a statement about the tested intervention, with no confirmatory held-out effect estimated. All candidate sites missed the minimum strict effect. The leads also missed the 65% target-wire gate. Both patch branches stopped before applying edits to the author panel. The development archive retains identity, irrelevant-site, same-source, width-matched, within-swap, same-site undo, and foil outputs and raw logits.

The study leaves the original hidden state's information content and causal role unresolved. The oracle's 100% execution after rendering in familiar wording demonstrates that the validated graph can drive the frozen model through its familiar input interface. It tests a different mechanism from a hidden-state edit.

[Per-site development checks](metrics/development_causal_controls.csv) · [Recovery and forward-correctness counts](metrics/heldout_port_recovery.csv) · [Gate selection](development/selection.json)

## Triggered graph-extraction check

With the wire probe below its controls, ten linear readers used the frozen original model's full-prefix state at the locked depth to reconstruct four leaf values, two rules and four ordered sources. Re-rendering the resulting graph yielded **1.78% strict execution and 0% exact graphs** over the eight author families. The oracle graph yielded **100%** on both measures. The fixed development split lacked a beta second-port label that occurs in every confirmation graph. Thus exact recovery by independent closed-class readers was impossible even with ideal features at that site. The zero exact score measures that extraction pipeline's support limit. It cannot establish absence of a graph representation. This separately labeled diagnostic used the original 128 fit pairs, no additional tuning, and the same familiar execution scorer. Some readers reached their fixed optimizer iteration cap.

[Frozen hidden graph diagnostic](metrics/original_hidden_graph_extraction.csv) · [Supplemental lock and receipts](confirmation/hidden-extraction-protocol.json)
