# Stage II-B upstream reference

The reproducibility reference uses the official BabyLM 2026 Strict cleaning, 16,384-token BPE, GPT-2 initialization, and training script. The actual configuration has 12 layers, 12 heads, width 768, and 1,024 learned position embeddings. The training examples have length 512. The reference uses all six English Strict sources, seed 42, batch size 16, and the upstream ten-epoch schedule. Telemetry is disabled. The runtime keeps the local CUDA-enabled PyTorch 2.11 build and overlays the upstream versions of its Python data and model dependencies. [Training script](https://github.com/babylm-org/babylm-baselines/tree/127d0a55def41e878afcfbd7dd85eb6732c2abdf/strict-gpt2) · [Strict data snapshot](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/tree/9e57baaaa91ac3c638746be14d1d5fa6c789f4cf) · [Evaluation stack](https://github.com/babylm-org/babylm-eval/tree/6f825c291e2c4c78ad33b1935fd64d45f52642dc)

The launch manifest records the revision, all six raw and cleaned source hashes, tokenizer and model config hashes, and the exact parameters. It establishes input identity for the upstream reference. This launch precedes any Stage II-B intervention or held-out evaluation. [Launch manifest](reference-launch.json)

The runtime ledger records the host architecture, Python and CUDA versions, upstream requirement-file checksums, and the effective Python distributions and installed metadata hashes. The evaluation code uses the same runtime overlay as the training reference. [Runtime environment](runtime-environment.json)

The local tokenizer produced 143,895,892 source tokens per official reference epoch. Boundary tokens raise emitted exposure to 144,460,192 tokens over 17,635 optimizer updates. The upstream checkpoint names use nominal words, while the RSE pilot budgets use emitted tokens. [Reference exposure counts](reference-exposure.json)

The rebuilt tokenizer and exported model configuration are byte-for-byte identical to the published 2M-word and final checkpoint assets. Local and published weights have different hashes, as expected for separately initialized training runs. The model has 98,425,344 parameters. The published weights are used for development evaluation and reproduction comparisons. Every intervention run starts from fresh weights. [Checkpoint identities](checkpoint-identities.json) · [Published reference](https://huggingface.co/BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict)

On the same 11,601 source tokens from the development validation split, the local 2M-word checkpoint scored 6.8703 nats per token and the published 2M-word checkpoint scored 6.8623. The published final model scored 3.0161 on that sample. The official fast BLiMP evaluator reported 55.16% for the local 2M-word checkpoint and 53.17% for the published one. The paired export audit checked all 13,400 item IDs in 67 categories. It excluded three pairs with identical candidate strings, since the exported strings cannot distinguish their choice indices. These early checks leave the full-schedule reproduction open. [Plain-language checks](plain-language-development.json) · [Local fast BLiMP](local-2M-blimp-fast.txt) · [Published fast BLiMP](published-2M-blimp-fast.txt) · [Paired export audit](blimp-fast-2M-comparison.json)

The final-checkpoint reproduction gate requires an absolute difference no greater than 0.10 nats per source token on the same development excerpts and 3.0 percentage points on official fast BLiMP. Both tolerances were recorded after the 2M smoke check and before scoring the final local checkpoint. [Reference evaluation inputs and tolerance](../../configs/stage-ii-b-evaluation-inputs-v1.json)

At the nominal 20M-word milestone, the local and published checkpoints scored 4.6827 and 4.6692 nats per source token on those same excerpts, an absolute difference of 0.0135. The checkpoints share the exact model configuration. [20M source-loss comparison](plain-language-20M-development.json) · [Published 20M snapshot](https://huggingface.co/BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict/tree/bae386d1e0d2476b6cc1772f5853033bf38c4fbc)

The official fast BLiMP scores at 20M were 58.01% for the local model and 58.81% for the published model. The paired report covers all 13,400 items and records the early milestone separately from the full-schedule reproduction gate. [20M paired BLiMP audit](blimp-fast-20M-comparison.json)

At the nominal 30M-word milestone, those scores were 4.3784 and 4.3744 nats per source token, an absolute difference of 0.0040. [30M source-loss comparison](plain-language-30M-development.json) · [Published 30M snapshot](https://huggingface.co/BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict/tree/e5dadf5c16054226fc6593b92262efa9e7f85ab8)

On the official fast EWoK subset, the published final checkpoint scored 53.91% across 1,100 items in 11 domains. This is a public development measure of world knowledge. [Official evaluator report](published-final-ewok-fast.txt)

The final local checkpoint is queued for the same public EWoK evaluation after its ten-epoch checkpoint is verified. The paired verifier replays every official prediction against the pinned context alternatives and checks the reported aggregate. The reference reproduction gate uses source loss and fast BLiMP. [EWoK verifier](../../research/stage_ii_b_ewok_compare.py)

The published final checkpoint scored 75.04% on the official fast BLiMP aggregate. Its local full-schedule comparison remains underway. [Official fast BLiMP report](published-final-blimp-fast.txt)

A read-only check verified the scheduler steps at all 15 nominal milestones through 60M words and the later 70M, 80M and 90M checkpoints. The 90M checkpoint contained 15,872 completed updates. The final comparison will use the end-of-epoch checkpoint in `checkpoints/epoch_9` after the scheduler records 176,350 updates and all ten epoch metric files exist. [Milestones through 60M](reference-milestones-through-60M.json) · [70M to 90M](reference-milestones-70M-to-90M.json)

At the nominal 100M-word milestone, the local and published checkpoints scored 3.6608 and 3.6566 nats per token on the same 11,601 development tokens. Their official fast BLiMP scores were 68.26% and 68.95%, respectively. The paired export audit covers all 13,400 items across 67 categories. The full-schedule gate remains pending. [Paired comparison](blimp-fast-100M-comparison.json) · [Local BLiMP report](local-100M-blimp-fast.txt) · [Published BLiMP report](published-100M-blimp-fast.txt) · [Published snapshot](https://huggingface.co/BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict/tree/9638c7f9b85b3bc203832e3bf4eb38ff28b50b88)

The first reference epoch completed in 17,635 updates over 144,460,192 emitted tokens. The upstream training log recorded 4 hours, 2 minutes and 30 seconds and mean training loss of 3.8441 nats per scored token. The separately named nominal 100M-word checkpoint was saved one update into the second epoch, at update 17,636. [First epoch and 100M checkpoint audit](reference-first-epoch-completion.json) · [Local and published checkpoint identity](reference-100M-identity.json)

The epoch trace reconciles the progress log with the upstream metric and scheduler states. The first two epochs total 35,270 optimizer updates, 288,920,384 emitted tokens, and 30,451 seconds of logged wall time. Mean training loss was 3.8441 nats in epoch one and 3.1330 nats in epoch two. The device was shared during part of the run. The trace extends after each durable checkpoint. [Verified epoch trace](reference-epoch-trace.json) · [Trace verifier](../../research/stage_ii_b_reference_trace.py)

From a CUDA-enabled Python environment with the upstream Python dependencies, the reference can be reproduced with:

```sh
python -m research.stage_ii_b_reference prepare configs/stage-ii-b-upstream-v1.json artifacts/stage-ii-b-reference-replay
python -m research.stage_ii_b_reference train configs/stage-ii-b-upstream-v1.json artifacts/stage-ii-b-reference-replay
```

Princeton WordNet 3.1 is the input for the intervention bank. The database archive used here has SHA-256 `3f7d8be8ef6ecc7167d39b10d66954ec734280b5bdcd57f7d9eafe429d11c22a`. It is independent of the upstream reference corpus. [Princeton WordNet](https://wordnet.princeton.edu/) · [Database archive](https://wordnetcode.princeton.edu/wn3.1.dict.tar.gz)
