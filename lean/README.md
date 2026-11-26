# Recursive Semantic Expansion in Lean

[Manuscript](../main.tex) · [Order I](../RSE_Lean_Proof_Order.md) · [Order II](../RSE_Lean_Proof_Order_II_General_Theory.md) · [Order III](../RSE_Lean_Proof_Order_III_Predictive_Organization.md)

The main result is [`RSE.Latent.information_equivalent_latent_label_separation`](RSE/SampleComplexity.lean). For a library of `d` independent uniform mechanisms over `ZMod q`, both full documents expose the same records and determine the library. With one independently sampled window per fresh document, the local presentation needs zero labels to attain any fixed accuracy below one after sufficiently many observations. The dispersed presentation needs exactly
`ceil(d * (a - 1/q) / (1 - 1/q))` labels for target accuracy `a` between chance and one, regardless of the number of pretraining observations.

The lower bound conditions on the pretraining transcript and the learner's independent seed. The learner can compute arbitrary functions of its observations and choose downstream queries adaptively. The test index and input are fresh. `posteriorCompletions` gives one library completion per assignment to the unqueried coordinates, including when queries repeat. A relabeling revealed after pretraining preserves the accuracy result. A separate public schedule covers every local pair in `d` observations and yields exact recovery for that schedule.

## Build

Lean 4.19.0 and mathlib commit `c44e0c8ee63ca166450922a373c7409c5d26b00b` are pinned in the project files. From the repository root, enter `lean/` first. The commands below use Elan on `PATH`.

```sh
cd lean
lake build
lake env lean RSE/Results.lean
lake env lean RSE/Fixtures.lean
```

A first build can obtain precompiled dependencies. If the native mathlib cache executable fails with a macOS `__DATA_CONST` loader error, use its interpreted entry point after the Lake manifest and packages have been materialized.

```sh
lake build mathlib/cache
lake env lean --run .lake/packages/mathlib/Cache/Main.lean get
lake build
```

[Theorem index](docs/THEOREMS.md) maps the manuscript propositions to their Lean statements. [Fixture report](docs/FIXTURES.md) identifies the published cases and their verification boundary. [Results](RSE/Results.lean) prints the axiom audit during the build. The mathematical proofs use the Lean kernel and standard `propext`, `Quot.sound`, and, where printed, `Classical.choice`. The executable fixture checks run during Lean elaboration and supply no hypotheses to the proofs.

The local and dispersed documents use abstract tagged symbols and a public sampling law. The selector separately implements Algorithm 1 with reserved token constructors and checked record decoding. The proposed Transformer experiments and conformance against the original frozen Python fixture archive remain outside the verified results.

## Proof Order II

`import RSE` includes Order II. [Order II theorem ledger](docs/ORDER_II_RESULTS.md) records the checked claims, their resource assumptions, and the remaining targets. [Order II audit](RSE/Advanced/MainResults.lean) prints theorem dependencies during the build. [Order II examples](RSE/Advanced/Examples.lean) exercise the existing selector and both traversals.

```sh
lake build
lake env lean RSE/Advanced/MainResults.lean
lake env lean RSE/Advanced/Examples.lean
```

## Proof Order III

`import RSE` includes the predictive organization results and executable reference organizer. The [Order III proof ledger](docs/ORDER_III_RESULTS.md) describes the assumptions, fixtures and experimental scope. The [Order III audit](RSE/Predictive/MainResults.lean) runs as part of `lake build`.
