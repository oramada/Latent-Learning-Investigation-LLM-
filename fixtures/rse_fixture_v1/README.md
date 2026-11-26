# RSE reference fixture v1

Run `python3 reference.py` in this directory. No dependencies beyond Python 3.9+.

`config.json` freezes the miniature bank, exact case-sensitive surface-form resolver, whitespace tokenizer, explicit ID vocabulary, default depth and budgets. `fixtures.json` stores expected tokens, token IDs, acceptance events, and all three traversal orders. `reference.py` checks them and verifies equal token multisets across orders. The fixture is deliberately closed-vocabulary; unknown input tokens error, unresolved known spans are skipped, and reserved source tokens are rejected. It is a deterministic unit test, not a production sense resolver, subword tokenizer, corpus, or model training run. For a production run, freeze those components independently.

The cart diagnosis in the manuscript is an illustrative physics problem, not part of the training fixture; its numerical outcomes assume constant opposing force, negligible rotational inertia, and a horizontal surface. Its labels must remain out of pretraining in a real study.

Configuration SHA-256: `1f1578fe47d24aedaf7879bc344d869745cb7f6cb161d0e1506b4267ca0cb22d`
