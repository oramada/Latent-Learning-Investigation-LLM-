# Fixture verification

## Frozen reference fixture

The supplied [fixture ZIP](../../fixtures/rse_fixture_v1.zip) and its [extracted files](../../fixtures/rse_fixture_v1/README.md) contain the frozen configuration, expected outputs, and standalone Python reference. From the repository root, run the following command.

```sh
python3 fixtures/rse_fixture_v1/reference.py
```

The reference passes all four supplied cases: `dog`, `skip_then_fit`, `cart`, and `depth_zero`. It compares exact fixture outputs and token IDs in tree, level, and canonical order, and checks that the token multiset agrees across orders. The configuration SHA-256 is `1f1578fe47d24aedaf7879bc344d869745cb7f6cb161d0e1506b4267ca0cb22d`.

## Lean fixture checks

The Lean adapter was constructed from the manuscript examples before the frozen fixture archive was available. It uses a small bank for those cases, a synthetic ramp block with the published cost, and the two printed cart blocks. The Lean checks and the supplied Python reference tests are separate verification artifacts. An equivalence proof between the implementations remains open.

| Case | Expected and actual |
| --- | --- |
| Dog, tree | `6 25 58 1 51 2 24 11 3 5 1 25 2 31 61 35 3 31 4 35 5 1 31 2 59 15 56 3 5 1 35 2 52 28 27 3 27 5 1 57 2 34 54 35 3 34 4 35 5 0` |
| Dog, level | 50 tokens, with blocks for `the dog walk mammal muscle`. Exact IDs are checked in `dog_level_ids`. |
| Dog, canonical | 50 tokens, with blocks for `dog mammal muscle the walk`. Exact IDs are checked in `dog_canonical_ids`. |
| Dog, breadth-first selection | IDs `the dog walk mammal muscle`, cost 46, remaining budget 0, five accepts followed by budget rejection and duplicate rejection. |
| Ramp skip, tree | `6 43 14 1 51 2 24 11 3 5 1 13 2 60 48 3 5 0`. |
| Cart excerpt | The published wheel block has the intrinsic link `contact`. The published contact block has the intrinsic link `force`. Both complete textual blocks were checked. |
| Depth zero | `6 25 58 0`. |
| Context cap | At 11 tokens, the dog source emits just the article block and EOS. At three tokens it is rejected. |
| Unknown vocabulary | The adapter rejects an unknown source token. |
| Cycle, duplicate, missing entry | The checked synthetic case accepts `a b` with events `accepted missing accepted duplicate duplicate`. |

From `lean/`, reproduce the executable checks with `lake env lean RSE/Fixtures.lean`. The cycle assertion uses kernel `decide`. The other checks compare executable values using `#eval`. The checksums below identify the archived inputs at the [pinned proof snapshot](https://github.com/oramada/rse-lean/tree/7b453888484b6e0803fcdcf253055a472b3daadf). The paths are relative to that snapshot's `lean/` directory.

```text
557c300d81a1a7748fdae289a77a8b77485ede71b332e65c5f23a636c91a5970  ../main.tex
698654ce9a3a82033dc11dbd32cf98f26a8ede5272f0feeb4ce8c612b1db8109  RSE/Fixtures.lean
```
