# Exhibit 1 · Twin validation and evidence ceilings

Each evaluation pair has two equally weighted worlds and a common late query. The primary question has one valid answer in each world, and the answers differ. The ambiguous twins have byte-identical exposure transcripts. The informative witnesses replace one record in place and identify the answer from the admitted observations. The replay checks the same public fields and start legality. Both twins and every evaluated physical world are disjoint from training, development, and readout fitting.

| Confirmation panel | World pairs | Early records per twin | Ambiguous accuracy ceiling | Informative ceiling |
| --- | ---: | ---: | ---: | ---: |
| Devices, familiar wiring motifs | 160 | 8 | 50% | 100% |
| Devices, held-out wiring motifs | 160 | 8 | 50% | 100% |
| Mazes, depth-first generator | 64 | 48 | 50% | 100% |
| Mazes, Kruskal generator | 64 | 48 | 50% | 100% |

For any fixed transcript and query, let the two correct labels be (y_0
e y_1). Under the common predictor distribution, the expected mean accuracy over the two worlds is ((p(y_0)+p(y_1))/2le 1/2). A logged-evidence oracle attains 1/2 in the ambiguous arm by using any consistent world. With the replacement it selects the unique consistent world and attains 1. The finite predictor used here is deterministic, so its strict success on both ambiguous twins is zero. The primary accuracy ceiling concerns observations and a common frozen prior, including any downstream labels shared across the twins.

The independent replay executes the original device graph for each of four possible ordered sources. It reconstructs undirected maze edges from legal action labels and checks the resulting goal and avoidance routes with an independent search. It also verifies witness hashes, the only changed record, exact outcomes and renderer audits. In the scored run the frozen-state hashes matched for every ambiguous twin and the query commitment matched across all four copies of each pair.

Device logs retained the same exact serialized byte length in every informative comparison. Maze logs used the same action histogram, 48 fixed-width integer records, and the same symbol vocabulary. Decimal JSON length varied by at most two bytes because state identifiers have one or two digits. In confirmation, 131 of 256 informative maze transcripts had the same exact JSON byte length as their ambiguous counterpart. Ambiguous twin bytes matched exactly throughout. Maze action identity and device ordered-source identity were balanced across primary strata. Derived device final values follow the primitive rule table and were not forced into an exactly uniform marginal.

The maze acquisition stream consists of reset one-step trials. The ambiguity leaves a single undirected edge unobserved. The maze goal and the device query are shared within the twin and revealed to the scoring path only after state commitment. The generator defines eligible queries from the simulator in advance. For maze goal edits, the edited reference changes for one or both twins. Device intervention values change the reference in both twins.

[Panel and source hashes](../panels/manifest.json) · [Independent verification receipt](../simulator_verification.json) · [Replay instructions](../reproduction/reproduction.md)
