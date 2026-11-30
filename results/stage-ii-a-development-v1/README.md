# Stage II-A reference development

This development run checks the numerical masked-world reference and exercises the finite-class fit and audit. The design covers 11 paired targets and 47 target-budget comparisons. It includes both alphabets, dimensions 4, 8 and 16, a zero-weight coordinate in each of two tasks, a three-share stress case, and cases with no observations and full exposure. The two natural layout pairs come from independent seeded permutations. The finite class fits on 1,024 paired training libraries per target. The audit and behavioral evaluation each use their own 1,024 independent paired libraries per target.

The exact predictor incurred zero weighted posterior error and zero whole-summary error on this panel. With the development run's simultaneous confidence family of 226 claims, the audit certified direction for 5 of 47 exact-reference comparisons and 4 of 47 fitted finite-class comparisons. The other comparisons abstained at the chosen sample size and two-point practical-equivalence margin. The development sample size is a smoke-test setting. The exact curves and fitted results are in [reference-and-finite.json](reference-and-finite.json).

From the repository root, reproduce with:

```sh
python3 -m unittest discover -s tests -v
python3 -m research.stage_ii_a_data configs/stage-ii-a-development-v1.json
python3 -m research.stage_ii_a_audit configs/stage-ii-a-development-v1.json --count 1024
python3 -m research.stage_ii_a_diagnostics --traces /tmp/composition-traces.jsonl.gz
```

The conformance tests compare the window law with the numerical fixtures in `RSE/Predictive/Examples.lean`, recover the complete posterior by exhaustive enumeration for small binary and five-valued laws, and compare the joint positive-label curve with actual query executions over all public start sequences and libraries in a small law. The code uses the smallest alphabet value for argmax ties, the uniform code for nearest-code ties, and the smallest coordinate for query-weight ties. The next neural development and registered held-out runs use independently drawn libraries.

The exhaustive teacher fixtures measure simulator-to-teacher error separately from prediction error to the teacher's known codes. The composition fixtures record local errors on reference parents, prefix survival, external routing, the direct constant control, and recursive error bounds under single and joint interventions. Clamping the intermediate node removed the known downstream error in both alphabets. The teacher, operators, and direct control in these fixtures are fixed by design. The neural EMA embedding has no registered semantic-code interpretation, so these measurements do not estimate its teacher adequacy or its unaided composition. [Exact diagnostics](exact-diagnostics.json) · [Composition traces](composition-traces.jsonl.gz)
