# Author separation and semantic review

The user authorized AI authors for this study. A1 through A4 are four isolated final author invocations. D1 is a fifth isolated invocation used only for development. Each received the same graph roles, legal vocabulary, maximum length, and required answer cue. Each started without the parent conversation and was instructed to use only its brief. Authors received no original renderer text, scores, repair examples, or other submissions. The assignments use invocation IDs as author labels and do not estimate variation across human writers or model providers.

The research scorer audited graph roles independently of the language model's outputs. A1, A2, and A3 each revised one out-of-vocabulary literal before scoring. A1F2 used “as”, A2F2 used “each”, and A3F2 used “it”. Authors revised their own families. There were no tokenizer substitutions.

| Family | Semantic reading of the alpha and beta clauses | Leaf and operator review |
| --- | --- | --- |
| A1F1 | Each stage explicitly has a first and second input | Four named source values and one runs clause per gate |
| A1F2 | Each order is explicitly stated in reverse surface order | Four values and two operations listed at their named gates |
| A2F1 | Each gate's first and second input is named | Four values and an operation at each stage |
| A2F2 | Each gate's second and first input is named | Four explicit equations and a named operation at each gate |
| A3F1 | “Its” refers to the immediately preceding named stage in both clauses | Four named values and one operation per named stage |
| A3F2 | Beta is described before alpha. Each second and first input is explicit | Four values, followed by a named rule for each gate |
| A4F1 | At each named gate, “the second” shares the gate in the same clause | Four named values and a named operation at each stage |
| A4F2 | The two “its” clauses refer to their immediately preceding named stage | Four named values and separate named operation clauses |
| D1F1 | Each gate is named in both input assignments | Four source values and two runs clauses |
| D1F2 | “Ordered inputs” followed by “then” specifies port order | Four equations and one named operation per gate |

The executable per-family parser decodes the ten annotated fields from rendered bytes, checks exact graph round trips and simulator output, and verifies the semantic sites. Placeholder annotations are metadata and are removed from every model input. The same test pair appears under all eight final families. D1 never appears on the final panel.
