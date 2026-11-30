# Held-out repair

The single learned repair predicts graph roles from the prompt, constructs the inferred graph, and rewrites it in the verified familiar bench format. The locked comparator aligns the prompt to its labeled development examples before rewriting it in the same format. Both methods received 128 fitting pairs and 256 labeled devices in three renderings, for 768 annotated prompts. Both use one original-model forward pass per item and no simulator calls during deployment. The oracle receives the verified graph.

| Rendering | Unmodified | Matched exemplar rewrite | Learned slot alignment | Verified graph oracle | Gain over matched rewrite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal-author mean | 1.68% | 38.24% | 42.51% | 100.00% | +4.27 pp |
| A1 | 1.51% | 1.51% | 41.56% | 100.00% | +40.05 pp |
| A2 | 1.04% | 50.63% | 52.81% | 100.00% | +2.19 pp |
| A3 | 2.76% | 50.36% | 23.75% | 100.00% | −26.61 pp |
| A4 | 1.41% | 50.47% | 51.93% | 100.00% | +1.46 pp |
| Familiar | 100.00% | 100.00% | 100.00% | 100.00% | 0.00 pp |

The 95% paired seed interval for the **+4.27 pp** gain is **[+3.97, +4.57] pp**. The separate whole-pair interval is **[+3.06, +5.51] pp**. The observed gain falls below the five-point threshold, and A3's loss exceeds the five-point regression tolerance. Familiar wording passed the regression check. The simple deterministic familiar-only rewriter matched the unmodified model on new wording because it recognized none of the new grammars.

Exact graph recovery was **39.10%** for the learned repair and **37.50%** for the matched rewriter, with both reaching 100% on familiar inputs. Parser CPU wall time averaged 1.98 seconds and 2.52 seconds, respectively, to prepare 2,880 prompts per checkpoint on the scoring workers. The separate measured workflow seconds include feature extraction, inference, and fitting. No late deployment labels were used.

[Full repair estimates, family scores and intervals](metrics/heldout_repair.csv) · [Locked decision](metrics/repair_decision.json)
