# Public rulemaking data inventory

The downloadable DOCKETBench release at revision `96904485f20fd7a22b1c798448cdb449ce8a7db2` contains 558 benchmark dockets, 876 proposal-provision records, and 223,535 linked claim rows. Proposal records carry docket and Federal Register identifiers. Claim records have claim, cluster, and provision IDs and candidate linkage provenance. The release files surveyed here carry no per-claim receipt timestamp or observed agency-response or resolved final-provision label. Reproducible hashes and populated field counts are recorded in the [inventory](public_data_inventory.json). The public benchmark release and the larger paper corpus have different scopes. [DOCKETBench data](https://huggingface.co/datasets/docket-dataset-bench/docket-bench/tree/96904485f20fd7a22b1c798448cdb449ce8a7db2/benchmark) · [DOCKET paper](https://arxiv.org/abs/2611.17914)

For this program, the cutoff is the official end of the comment period for the proposed rule. Recover the applicable notice, extensions, document posting times, and official close from docket and Federal Register identifiers before selection. Freeze all available material and a timestamp log at that cutoff. Reserve later agency responses and final text for scoring, with unmatched links recorded as unknown. Claim-linked provision rows can help define candidate evidence. Final-change labels need dated final text and independent proposal-to-final alignment. A published claim classifier cannot substitute for a verified agency response label. [PolicyFeedbackBench methodology](https://github.com/alex2awesome/policy-feedback-bench/blob/main/README.md#axis-d--substantivity) · [Rulemaking corpus tooling](https://github.com/alex2awesome/public-comment-webpage)

Split whole dockets and keep related notices and duplicate campaigns together. Confirm field and endpoint coverage using source metadata before freezing selector evaluation. Litigation and social outcomes remain inventory endpoints until auditable linkages exist.

## Scoped evaluation release

The larger public [DOCKET release](https://huggingface.co/datasets/docket-dataset-bench/docket/tree/dc976435239df57b06b8e12553d771afda2d3078) provides raw comment and rule metadata, public comment dates, candidate links, and machine-aligned provision outcomes. We screened the Agricultural Marketing Service and Food Safety and Inspection Service. The complete cutoff-valid evaluation cohort came from AMS. The split and all selectors were locked before reviewing their scores.

| Field | Source and role |
| --- | --- |
| `docket_id`, `proposed_document_id` | Regulations.gov corpus identifiers for the entire docket and the single proposal. |
| `official_close`, `official_close_source` | Federal Register document and related-notice cutoff audit. Both the comment's receipt and posting dates must fall within the proposal window. |
| `document_id`, `claim_id`, `cluster_key` | Source comment, distilled claim, and campaign link from the pinned corpus. Export provenance identifiers and dates in menus. |
| `cluster_size` | Recomputed from observed eligible members only. Drop a cluster when any observed member has a missing, out-of-range or incompatible parent record. The screened year scope limits membership and external coverage. |
| `unit_id`, `final_unit_id`, `label` | Machine-extracted proposal and final units, with unambiguous pipeline alignment of survived or modified. The final document follows the authoritative cutoff. |
| `response_keys` | Pipeline positive links from a substantive final response to an in-scope claim and comment cluster. Unmatched claims have unknown disposition. |
| `fold` | Grouped, whole-docket outer folds. Same RIN, normalized proposal title, or identical long normalized campaign claims are kept together. |

Use the change label as a corpus proxy. The masked sample exposes segmentation discrepancies, copyedits, and a mismatched pair. Fourgram overlap is useful for tracing source extractions. It cannot validate whether a legal requirement changed or whether a response addressed a specific claim. More reliable estimands require independent labeling of the source sections. Stakeholder groups, litigation, and social outcomes do not have sufficiently verified labels in this cohort.

[Official cutoff audit](official_cutoff_audit.json) · [Data joins and exclusions](official_time_valid_joins.json) · [Docket splits](docket_splits.json) · [Selector lock](selector_protocol.json) · [Masked provision audit](provision_alignment_audit.csv) · [Federal Register API](https://www.federalregister.gov/developers/documentation/api/v1)
