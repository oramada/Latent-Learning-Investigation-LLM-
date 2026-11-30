# Stage II-B development checks

The WordNet adapter built 117,791 records from the pinned Princeton 3.1 dictionary. The same 16,384-token BabyLM BPE encodes the source and bank. Five additional schema IDs are reserved across all intervention arms. The resolver uses local gloss overlap and abstains when a polysemous span has no unique supported sense. Direct retrieval uses source-only BM25 and searches its ranked shortlist for an exact fit to the recursive arm's emitted auxiliary length. The restatement control uses only complete verbatim sentences from the same source excerpt, with neutral record and link IDs. A missing length match is recorded as an ineligible pair. [Bank manifest](../stage-ii-b-upstream-v1/manifest.json) · [WordNet license](../stage-ii-b-upstream-v1/WORDNET-LICENSE.txt)

| Depth | Root cap | Auxiliary cap | Excerpts | Tree and level differ | Direct matched | Restatement matched |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6 | 128 | 419 | 5 | 418 | 299 |
| 3 | 3 | 128 | 419 | 8 | 418 | 306 |
| 3 | 3 | 256 | 500 | 409 | 500 | 293 |
| 4 | 2 | 256 | 500 | 369 | 500 | 301 |

The wider auxiliary budgets use a 254-token source cap. The depth-three setting at that cap changed tree versus level order in 409 of 500 excerpts. Its organizer improved the declared lexical visibility score over tree order for 196 excerpts. All checked tree, level, canonical-recursive, and organizer policies retained the same token multiset. These are development sensitivity measures. Corpus selection and the matched compute horizons for the confirmatory study still need to be registered. [Corpus audit](corpus-audit.json)

The larger development release has 33,531 training excerpts and 1,480 plain-language validation excerpts. The exact block, example-ID, and excerpt-hash overlap counts are all zero. The builder reserves entire 512-line source blocks for validation and filters exact duplicates and close trigram fingerprints before adding RSE content. The training split has 4.57 million ordinary emitted tokens and 12.30 million subtree emitted tokens per pass. The four-cell engineering pilot caps exposure at 10 million tokens per run by using the longest whole-example prefix within that limit. The limited unique source exposure and repeated passes must be accounted for when interpreting the pilot. [Verified release manifest](corpus-release-manifest.json)

The first engineering arm, ordinary text with NTP, completed 4,587 updates and 9,999,836 emitted tokens. Its checkpoint hash and sample stream match the pilot plan. The subtree stream reaches the same token ceiling after 1,704 fixed-document updates, so the pilot does not hold optimizer update count constant across data policies. Regrouping the same whole examples under a 32,768 scored-token ceiling gives 304 ordinary-text updates and 307 subtree updates, with partial final updates. The engineering pilot retains its original update rule. [First completed training arm](engineering-pilot-first-arm.json) · [Emitted-token plan](pilot-token-plan.json) · [Scored-token update plan](optimizer-update-plan.json)

The ordinary-text hybrid arm finished on the identical 9,999,836 emitted tokens, source stream and backbone initialization. It processed a further 689,856 tokens through the EMA target encoder and used 1,298.72 training seconds on the shared device. The first subtree attempt failed at CUDA model transfer before any updates. The retry retains the same data, recipe and seed, and saves resumable state every 100 updates. [Verified ordinary-text pair and failed attempt](engineering-pilot-ordinary-pair.json)

The recovered subtree NTP arm finished all 1,704 planned updates and 9,999,603 emitted tokens. Its backbone initialization matches the ordinary arms, and its input stream, eligible view count and final checkpoint match the pilot manifests. During subtree hybrid startup, CUDA again failed before training updates. The pilot recovery worker preserves that arm's settings and checks available device memory before deferred retries. [Verified subtree NTP run](engineering-pilot-subtree-ntp.json)

The subtree hybrid arm completed the same 1,704 updates and 9,999,603 emitted tokens and processed 429,696 target-encoder tokens. The training ledger verifies all four checkpoints against the common initialization and the planned per-policy source stream and target counts. It records seven failed CUDA startup attempts across the subtree arms. The successful retries retained the original training settings. [Four-cell training ledger](engineering-pilot-training-ledger.json)

The operation replay matched each cell's recorded padding and target counts. In units of 10¹⁵ estimated operations, ordinary NTP and hybrid used 3.13 and 3.16, and subtree NTP and hybrid used 2.45 and 2.46. The pilot matched emitted exposure approximately. Its different padding and update schedules produced different compute estimates. [Four-cell operation replay](engineering-pilot-operation-replay.json)

On the same 11,601 ordinary development tokens, source loss was 5.1242 nats per token for ordinary NTP, 5.1248 for ordinary hybrid, and 5.6742 for subtree NTP. On the 36-item zero-shot routing composition check these arms answered 14, 15, and 17 items correctly, respectively. Each answered 36 of 108 crossed-wiring diagnoses correctly. All three came from one training seed at about 10M emitted tokens, and their source exposure and training costs differ. [Quick CPU diagnostics and raw predictions](pilot-quick-cpu/summary.json)

The complete numerical evaluation scored all four trained arms on 64 development groups per family. Composition accuracy ranged from 32.29% to 35.94%, and frozen 32-label diagnosis from 34.72% to 36.11%. Each arm's diagnosis accuracy fell below the strongest shortcut on the same groups. All four failed the numerical gate. The source-loss evaluation used 45,511 common ordinary tokens. [Numerical diagnostics, gate decisions, and raw scores](pilot-numeric/summary.json)

All four trained arms also failed the full routing gate. Composition ranged from 34.90% to 38.54%, and the frozen 32-label readout ranged from 32.64% to 33.33%. With three nested draws at 4, 8, 16, and 32 fitting labels, the ordinary NTP arm scored between 32.64% and 34.03%. Each family used 48 separate validation labels per draw. The verified untrained initialization and published final BabyLM reference were scored on the same routing split. The published model also failed the routing gate. [Full routing audit](pilot-routing/summary.json) · [Ordinary label curves](pilot-routing/O-ntp-label-curves-summary.json) · [Published reference gate](pilot-routing/published-final-gate.json)

A retrospective replay used a 60% development target to exercise the label-crossing analysis. All three pilot draws were right-censored at 32 fitting labels per family for both the full readout and the candidate-only control. At 100M, the same routing grid, draw seeds, validation split, and diagnostic target yielded full-readout accuracies of 32.64% to 34.03%. Candidate-only and wiring-ablated controls scored 33.33% at every grid point. All draws were right-censored. Each family used 48 validation labels. The capped difference was zero, and each analysis has one trained backbone and no between-run interval. [Pilot censoring replay](pilot-label-curve-crossing-replay.json) · [Verified 100M curves](scale-ordinary-100m-label-curves/summary.json) · [Crossing analysis](../../research/stage_ii_b_statistics.py)

The label-curve runner extracts frozen features directly from the backbone. The full-size 30M GPT-2 replay matched all 81 candidate feature vectors exactly, and reduced GPT-2, SmolLM2, and BERT tests checked the same conformance. The nine-case GPT-2 replay showed no runtime improvement. [Feature replay](readout-feature-replay-cpu.json)

On the official fast EWoK subset of 1,100 public items across 11 domains, the scores were 50.00% for ordinary NTP, 50.00% for ordinary hybrid, 51.09% for subtree NTP, and 50.36% for subtree hybrid. These public benchmark results characterize the same engineering seed. [Official fast EWoK reports](pilot-ewok-fast/summary.json)

The untrained GPT-2 backbone, recreated from seed 42 and verified against the four arms' common initialization hash, scored 39.58% with the same frozen 32-label readout and identical numerical splits. The archived paired differences cover all four trained arms. Their intervals resample audit groups and describe the fixed checkpoints from this training seed. [Untrained gate](pilot-numeric/untrained-gate.json) · [Paired differences](pilot-numeric/untrained-contrasts.json)

Across the 48 audit triplets per panel, every trained pilot readout scored zero complete triplets, and each full simulator readout scored 48. On the routing panel, the ordinary NTP readout changed its top candidate on one triplet and the other three trained readouts kept the same top candidate throughout. The triplet audit matches candidates by text and counts a correct answer only when it is the unique top choice. [Triplet audit](pilot-counterfactual-triplets.json)

The pilot corpus verifier checked all 33,531 training and 1,480 development excerpts. It matched serialized definition blocks to the pinned bank, checked shared prefixes, split boundaries, context caps, EOS placement, and traced the level and subtree layouts. It replayed 377 training excerpts and 384 development excerpts from the original source lines, with exact agreement in every checked prefix, layout and training sidecar. The pilot retained 21,854 exact restatement matches and 33,488 exact direct-length matches. [Whole-release verification](corpus-verified-replay.json)

The larger release is built and verified. It contains 251,026 training excerpts with 33,684,905 original source tokens. One pass emits 34,186,957 ordinary tokens or 91,967,581 subtree tokens. The verifier rebuilt 768 excerpts from the source lines, equally split between training and development. The 1,480-example development split has the identical checksum to the pilot release. [Larger release manifest](scale-corpus-release-manifest.json) · [Larger release verification](scale-corpus-verified-replay.json)

The development lexical screen compared both task panels with the released plain text, 117,791 bank definitions, and 300,669 restatement sentence occurrences. It found zero matches under its exact 12-word or approximate five-word overlap rules. The screen covers prompt fields with at least 12 words. Semantic paraphrase and held-out isolation still need separate verification. [Numerical screen](numeric-lexical-screen.json) · [Routing screen](routing-lexical-screen.json)

Repeating the same screen on the larger calibration release found zero matches on either panel across 251,026 source excerpts, 117,791 bank definitions and 2,255,585 restatement sentence occurrences. Both reports match the training release, bank, tokenizer and task panel hashes. [Larger numerical screen](scale-numeric-lexical-screen.json) · [Larger routing screen](scale-routing-lexical-screen.json)

The ranked exact-length direct matcher now uses suffix reachability to preserve the original choice of the earliest feasible records. On 2,000 generated shortlist and budget cases, it returned the same ranked indices as the original matcher in every case. The timing comparison covers just the matching routine. [Ranked matcher comparison](direct-matching-equivalence.json)

The optional scored-token accumulation trainer implements those planned groups. Causal and masked base losses use the scored token count across each group, and the unshuffled latent loss uses the eligible view count. The optimizer, scheduler, and target EMA advance once per group. The accumulated hybrid path requires zero variance weight because the variance penalty depends on the full batch. CPU restarts from update two reproduced all saved model, optimizer, scheduler, and random states and training counters for GPT-2 NTP, GPT-2 hybrid, and BERT hybrid. The numerical gradient check on three subtree examples matched all 35 trainable parameter tensors to the declared tolerance with dropout disabled. [CPU restart check](accumulation-resume-cpu.json) · [CPU gradient check](accumulation-gradient-cpu.json)

For scored-token accumulation, the learning-rate schedule uses completed emitted tokens and a 1% warmup. Resumable checkpoints include the initial state and the first optimizer boundary after each requested token milestone. A terminal checkpoint records the actual exposure when the whole-example boundary falls just short of its requested target. The CPU restart audit repeated for all three training paths, with exact agreement at both token milestones. [Token-schedule restart and checkpoint audit](token-schedule-resume-cpu.json)

The development runner verified two reduced CPU seed blocks with all four ordinary versus subtree and base versus hybrid arms. Within each seed the four backbones shared their initialization, and within each data policy the two objectives saw the same source sequence. These tests exercise the execution and audit path at small scale. [Paired development runner audit](paired-grid-smoke-cpu.json)

The pilot view replay found 43,116 source-span targets in ordinary text. The subtree schedule selected 7,307 source spans and 19,549 record spans, with 403 documents ineligible for either. A separate source-only replay selected 16,059 subtree source spans. On both ordinary pilot arms the replayed input stream and eligible target counts agree with training. New runs hash each view and record its region, and the CPU resume audit reproduced those view hashes. Zeroing both auxiliary weights reproduced the base updates, optimizer, and stochastic state exactly on reduced GPT-2 and BERT training. [Pilot target-view replay](pilot-view-manifest.json) · [View-aware restart](view-stream-resume-cpu.json) · [Zero-weight test](zero-auxiliary-equivalence-cpu.json)

In the last fifth of monitored training updates, the median aligned latent loss was 0.149 for ordinary text and 0.052 for subtree text. The corresponding medians on shuffled targets within those batches were 0.412 and 0.173. These diagnostics measure the training objective on its own representations and spans. Downstream competence is measured separately. [Latent diagnostics and log checksums](engineering-pilot-latent-diagnostics.json)

The whole-span shuffle assigns each eligible target to a different source document within the optimizer group. The token-permuted control preserves the group's token inventory and span lengths while breaking its original token sequence. Reduced GPT-2 and BERT runs matched source streams, eligible views, optimizer updates, target-encoder tokens and estimated compute across both controls and their unshuffled baseline. The teacher input hashes differed across the three objectives. The runs validate the controls and use zero variance weight for scored-token accumulation. [Matched latent controls](matched-latent-controls-cpu.json)

Four 12-step CPU checks used the same fresh initialization and source-example schedule for ordinary text and subtree expansion with either NTP alone or the EMA hybrid. Within each data policy, the baseline and hybrid saw identical emitted tokens and target-view eligibility. The hybrid's extra forward cost was logged independently. Unit tests reproduce the upstream NTP loss and gradients, verify prefix isolation by checking the gradient on withheld positions, and confirm the absence of gradients on the EMA target encoder. These checks used a reduced model. They establish the data and training paths for development. [Smoke runs](trainer-smoke.json)

## Independent development tasks

The development panel contains 1,440 questions in three new families. Each configuration has a primitive question, a composed-output question, and three counterfactual diagnoses with the same candidate changes. A separate calculator checked every label. The readiness check groups those three diagnoses together so that fitting, tuning, and scoring cannot share a configuration. [Task manifest](task-panel-manifest.json)

On the published final BabyLM reference, the zero-shot full-context scores across 64 groups per family were 0.0% on primitive questions, 51.0% on composition, and 33.3% on counterfactual transfer. The separate 12-group check found the same selected intervention across all three observations for 35 of 36 groups. With 32 fitting labels per family, the frozen readout averaged 38.9% with full context, 38.2% with wiring removed, and 33.3% with candidates alone. No audit group had all three predictions strictly correct. This development panel has yet to establish robust competence and sensitivity to the declared wiring. It has no confirmatory outcomes. [Zero-shot check](published-reference-zero-shot.json) · [Frozen readout and disjoint split IDs](published-reference-frozen-readout.json)

The same frozen-readout procedure reached 100% accuracy in all three families when it received exact simulator-derived candidate features. It also recovered all three counterfactuals in every audit group. A separate 36-item development check used ordinal rather than numerical answers to remove the opportunity to copy the input number. The published final model scored 3/9 on primitive items and 9/27 on composition, matching the candidate-only check. This supplies a positive scoring control and a second sensitivity result while the learned-model competence gate remains open. [Oracle control](oracle-control.json) · [Ordinal panel](ordinal-panel-manifest.json) · [Ordinal results](published-reference-ordinal.json)

The retrospective numerical-panel gate audit found 51.04% composition, with a paired group bootstrap interval of 42.71% to 59.38%. The full readout exceeded the stronger shortcut by 0.69 percentage points, with an interval of −2.78 to 4.17 points. All three learned-task requirements failed, and the oracle passed. The bootstrap samples combinations within the three fixed development families. Training-seed variation requires the paired development runs. [Gate specification](../../configs/stage-ii-b-development-gates-v1.json) · [Numerical gate audit](published-numeric-gate-audit.json)

The routing diagnostic asks about belt drives, optical fibers, and pneumatic circuits using explicit two-hop connections. Each counterfactual triplet fixes the observed activation, the wording of the question and the ordered candidates. Changing the second-hop connections changes the correct answer. The independent simulator verified all 960 items in the 64-group-per-family audit. With 32 fitting labels per family, its frozen readout solved every audit triplet. The wiring-ablated and candidate-only inputs are identical within each triplet and solved zero strict triplets. [Routing panel manifest](routing-panel-manifest.json) · [Routing simulator and readout audit](routing-oracle-control.json)

A text-only linear shortcut uses word overlap and proximity with the same fitting, validation, and audit splits as the model readout. It scored 37.5% on numerical diagnosis and 33.3% on routing. Adding it to the published numerical reference gate preserved the failure decision. [Numerical lexical control](numeric-lexical-shortcut.json) · [Routing lexical control](routing-lexical-shortcut.json) · [Expanded numerical gate audit](published-numeric-plus-lexical-gate.json)

On the first twelve routing groups of each family, the published final reference answered 11 of 36 primitive questions, 18 of 36 composition questions, and 36 of 108 crossed-wiring diagnoses correctly in the zero-shot condition. This check used no fitted readout. [Published routing zero-shot predictions](published-reference-routing-zero-shot.json)

An independent extractor asked four one-hop questions per composition case. The external router used those scores to choose among the original answer options. On 36 items, hard routing reproduced the pilot ordinary NTP run's 14 direct successes in aggregate and increased the published reference's result from 18 to 20. The router with ground-truth one-hop facts answered all 36 correctly. The routed method adds four queries per item. [Ordinary pilot extraction](pilot-quick-cpu/O-ntp-external-routing.json) · [Published-reference extraction](pilot-quick-cpu/published-final-external-routing.json)

The replay of the pilot ordinary NTP scores reproduced all archived decisions. On 36 cases, the first error occurred at hop one in 23 and at hop two in seven. Six cases completed both hops correctly. The learned second hop was correct on 14 cases when given the oracle relay, and on 14 when scored against the reference output for the model-selected relay. Eight cases reached the correct final output after a wrong first hop. The empirical reference-parent union bound on hard-executor error was 1.0 in every family. The unaided model and the score-mixture executor have separate outcomes. The same staged analysis is queued for the full-size milestones and the published final reference on the 192-item development panel. [Replayed pilot scores and path diagnostics](pilot-external-routing-reference-parent-replay.json)

For the 30M ordinary checkpoint, unaided routing was correct on 57 of 192 cases. Hard and score-mixture routing each recovered 56, and the exact simulator recovered all 192. The first step failed in 124 cases. In the remaining 68 cases, the second step failed 43 times. Given the oracle relay, the learned second hop answered 56 cases correctly. Scoring against the reference output for the model-selected relay gave 72 correct responses. The empirical reference-parent error bound was 1.0 in all three families. The staged evaluation scored 2,880 candidate sequences in 1,574 seconds of wall time on CPU. The archive verifier replayed all raw scores and checked the model and panel hashes. [Raw 30M routing scores](staged-routing/30000000.json) · [Verified family counts](staged-routing/summary.json)

At 10M, unaided, hard-router, and score-mixture accuracy were 60, 62, and 63 correct out of the same 192 cases, respectively. The first step failed 123 times, and 41 of the remaining 69 cases failed at the second step. Given the oracle relay, the learned second hop answered 63 correct. The reference-parent bound was 1.0 in every family. This CPU evaluation processed the same 2,880 candidate sequences in 1,183 seconds of wall time. [Raw 10M routing scores](staged-routing/10000000.json) · [Verified family counts](staged-routing/summary.json)

On the same 192 cases, published BabyLM answered 64 unaided and 69 with each external router. The first hop failed in 128 cases and the second hop failed in 44 cases after a correct first hop. The model completed both hops correctly on 20 cases. Its second hop was correct on 69 cases with the oracle relay and on 58 cases when scored against the reference output for the model-selected relay. All three empirical reference-parent bounds were 1.0. The archive replay checked the raw scores and weights and recorded 700 seconds of CPU wall time. [Published reference routing scores](staged-routing/published-final.json) · [Verified family counts](staged-routing/summary.json)

The 100M ordinary checkpoint answered 57 of the 192 cases correctly unaided, matching the 30M count. It corrected seven earlier errors and introduced seven new ones. Hard external routing also recovered 57 at 100M, with two corrections and two new errors relative to unaided prediction. Score-mixture routing recovered 56. The first hop failed in 117 cases, and the second hop failed in 50 cases after a correct first hop. The simulator recovered all 192 and the empirical reference-parent bound was 1.0 in every family. The CPU analysis scored 2,880 candidate sequences in 1,250 seconds of wall time. [Raw terminal routing scores](staged-routing/100000000.json) · [Paired terminal scores](staged-routing/terminal-paired-routing.json)

## Upstream LLM-JEPA demonstration

The pinned authors' trainer completed four updates each for its regular and JEPA LoRA paths using the same 32 GSM8K training items, seed, and OLMo checkpoint. This checks that both upstream training paths run on the local hardware. The example did not measure downstream accuracy. The Stage II-B BabyLM pilot uses its own EMA span objective and fresh model parameters. [Run ledger](upstream-jepa-demo.json) · [Upstream code](https://github.com/galilai-group/llm-jepa/tree/ea0017c654ad917066ff32afc88276bea8ca5f7e)

## Replication adapters

The first SmolLM2 and BERT development variants use their pinned backbone families and the shared BabyLM BPE and schema IDs. This controls the actual emitted source and record tokens across architecture profiles and changes the embedding size from each published configuration. Both reduced-shape runs completed three optimizer updates from fresh weights. SmolLM2 scored 3,418 causal targets and BERT scored 496 sampled MLM targets on the same 3,430 emitted tokens. BERT's latent branch used a separate prefix-only encoder pass, and the EMA target saw only its withheld span. The MLM mask and replacement decisions use original token identities so that moving a record does not change which of its tokens were masked. These runs validate the adapters. Full-size independent development results remain pending. [Replica smoke runs](replica-smoke.json)

The full-size ordinary-text SmolLM2 calibration launched after the GPT-2 calibration finished. The initial state and first update were verified against the pinned model, release, bank, and run budget. The schedule plans 3,038 updates and 99,999,966 emitted tokens. BERT is next in the device queue. Each architecture starts from a separate fresh seed on the same verified BabyLM release with a 100M emitted-token cap. SmolLM2 uses causal next-token prediction, and BERT uses 15% masked-language modeling under the grid's base-objective setting. [Architecture calibration plan](../../configs/stage-ii-b-development-replica-ordinary-v1.json) · [SmolLM2 launch audit](smollm2-ordinary-launch.json)

The SmolLM2 ordinary run reached its first milestone at 9,977,750 emitted tokens and 303 updates. The checkpoint and scheduler agree with the cap and the launch identity. It logged 2,576 seconds of training on the shared GPU. Source loss was 5.7300 nats per token on the same 11,601-token sample used for GPT-2. The checkpoint failed the routing development gate at 36.46% primitive recall, 29.69% composition, and 33.33% frozen diagnosis. Each shortcut control scored 33.33% diagnosis, and the simulator scored 100% in all three families. Both architecture calibrations use a single seed. [Verified SmolLM2 milestone](smollm2-ordinary-10m-checkpoint.json) · [Source-loss audit](smollm2-ordinary-10m-source-loss.json) · [Replayed routing gate](replica-ordinary-milestones/smollm2/10000000/gate.json)

The SmolLM2 restart snapshot at update 700 matched the logged 23,045,430 emitted tokens, scheduler position, and initialization identity. It contained the optimizer and CUDA random states. The live run continued while the snapshot was checked. [Restart snapshot audit](smollm2-ordinary-resume-audit.json)

At the 30M cap, SmolLM2 reached 29,991,768 emitted tokens and 911 optimizer updates. It logged 8,500 seconds of cumulative training on the shared device. Source loss on the fixed development sample was 4.9988 nats per token. It failed the routing gate at 31.25% primitive recall and 30.73% composition. Its frozen readout and all three shortcuts scored 33.33% on diagnosis, while the simulator scored 100% in every family. [30M checkpoint audit](smollm2-ordinary-30m-checkpoint.json) · [30M source-loss audit](smollm2-ordinary-30m-source-loss.json) · [30M routing gate](replica-ordinary-milestones/smollm2/30000000/gate.json)

The companion development cells complete an ordinary/subtree by base/hybrid block for each architecture at the same 100M cap. Each block reuses its verified ordinary calibration after checking that all release documents are eligible for both text policies. The other three cells start from fresh weights with the same seed. The grid checks the backbone initialization across the block and the document and latent-view streams between objectives within each policy. The hybrid uses a prediction weight of 0.1 and variance weight of zero for scored-token accumulation. Each architecture contributes one block to development sensitivity. Training variation and held-out effects require separate estimates. [Companion runner](../../research/stage_ii_b_companion_grid.py)

The BERT subtree hybrid cell completed 430 updates and 99,999,852 emitted tokens on one Modal H100 80 GB in 80.9 minutes of training. The cloud runner verified the frozen trainer, release, bank, and model configuration. Native CPU initialization differed across hosts, so the cloud runner loaded and verified the paired baseline's exact step-zero backbone weights. All three budget checkpoints and the terminal training log were downloaded and verified. An independent local replay matched the document, latent-view, and teacher streams and exposure counts. [Execution record](bert-modal-subtree-hybrid.json) · [Modal runner](../../research/stage_ii_b_modal.py)

The completed BERT block shares one backbone initialization across all four cells. Within each text policy the two objectives match on document order, view selection, and masked-target counts. The ordinary pair used 98.53M source tokens and the subtree pair used 36.63M at the common 100M emitted-token ceiling. Ordinary MLM trained on the local GB10. Ordinary hybrid resumed on a Modal H100 from the verified GB10 checkpoint at 44,335,093 emitted tokens, and both subtree arms trained on an H100. The ordinary hybrid publication recovery preserved the original H100 terminal model and ledger. Every checkpoint was scored with the same masked evaluator on an H100. [Verified comparison and gate ledgers](bert-companion/summary.json)

| BERT cell | Masked source NLL | Numerical composition | Numerical diagnosis | Routing composition | Routing diagnosis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary MLM | 6.1647 | 36.98% | 38.19% | 31.77% | 33.33% |
| Ordinary MLM + latent prediction | 6.1589 | 37.50% | 38.19% | 36.98% | 33.33% |
| Subtree MLM | 6.6234 | 33.33% | 35.42% | 38.54% | 33.33% |
| Subtree MLM + latent prediction | 6.6295 | 33.85% | 35.42% | 38.54% | 33.33% |

All four cells fell short of both development gates. Adding latent prediction left frozen diagnosis accuracy unchanged within each text policy on both panels. These figures describe one development training block.

The nine companion cells and their terminal numerical and routing checks are queued behind the ordinary calibrations. The reduced CPU replay accepted the verified ordinary cell and matched initialization and within-policy streams across all four cells. An initial smoke run used a scored-token group cap smaller than a subtree document and stopped that arm before training. The corrected smoke cap accommodates the full document. The full-size plan retains its 32,768 scored-token group cap. [Companion replay and failed preflight](companion-ordinary-reuse-cpu.json)

The GPT-2 companion grid's preparation check passed against the completed ordinary model and its archived training record. It verified the frozen implementation, checkpoint and log hashes, and the 251,026 documents eligible under both text policies. Training for the remaining three GPT-2 cells is queued. [Full-size GPT-2 companion inputs](gpt2-companion-grid-inputs.json)

With fresh full-size model weights and dropout disabled, the development losses and gradients agreed with the native masked or causal loss in BERT, GPT-2 and SmolLM2 on ordinary and subtree batches. The largest absolute difference in a gradient entry was about $1.53\times10^{-6}$. The BERT source evaluator uses a fixed masking schedule and reports loss per masked source token. On 11,601 development source tokens it scored the same masked tokens and reproduced the loss across two CPU batch sizes. [Full-size native loss audit](full-objective-conformance-cpu.json) · [BERT masked-source evaluation](masked-language-cpu.json)

The FLOP counter was checked on reduced-shape GPT-2, SmolLM2 and BERT using paired actual batches. Within each architecture, the base and hybrid paths had identical base-forward counts. The hybrid incurred additional forward and backward work, including the separate BERT context pass. [CPU operation-count checks](counted-profile-smoke.json)

The full-size GB10 matrix has nine verified base and hybrid pairs. Each pair had matching examples and base-forward counts, and the dense estimates differed from forward/backward counters by at most 2.05% in the initial matrix. The first ordinary GPT-2 hybrid attempt selected a batch without a latent view. The corrected pair measured about 2,150 emitted tokens per second for the base objective and 1,720 for the hybrid. These short measurements took place while upstream training was active. [Native CUDA profiles and failed attempt](dgx-full-size-profile-matrix.json) · [Selector conformance](profile-ordinary-selector-cpu.json)

The scored-accumulation restart audit reproduced the full recorded training state exactly on CUDA for reduced GPT-2 NTP, GPT-2 hybrid and BERT hybrid runs. It resumed each run from update two and checked the terminal and milestone states. [CUDA restart conformance](resume-gpu-after-recovery.json)

## Checkpoint recovery

The development trainer can resume from an atomic checkpoint containing the model, optimizer, scheduler, EMA teacher, predictor, random states, and replay offset. The implementation also checks the source, config and code hashes and replays the sample prefix. In reduced-shape GPT-2 and BERT CPU checks, stopping at step 3 and resuming to step 6 reproduced every backbone, EMA and predictor tensor exactly, as well as the scheduler and resource counters. Two earlier GPU attempts exhausted unified memory during model transfer. The follow-up CUDA checks passed after the other workload released memory. [CPU resume conformance and earlier attempts](checkpoint-resume.json) · [Successful CUDA checks](resume-gpu-after-recovery.json)

The dense operation estimate uses actual padded dimensions and counts the base, BERT prefix, target encoder, latent predictor and backward passes separately. Optimizer and EMA arithmetic are separately estimated. On reduced CPU batches, estimates matched the counted GPT-2 and BERT forward and backward operations within 0.006% and matched the SmolLM2 eager-attention counts within 0.001%. SmolLM2's SDPA counter omitted grouped-query attention matrix operations and reported lower totals. End-to-end resource accounting will use the recorded training, data preparation and evaluation costs for the relevant comparison. [CPU profile matrix](dense-cost-profiles-cpu.json) · [SmolLM2 operator audit](smollm2-attention-counter-cpu.json)

Reduced CPU runs exercised equal caps on estimated training operations, original source tokens, and scored tokens in separate training schedules. The schedules stop at whole optimizer groups for these three caps, so the logs record the actual attained budget and the ceiling. A separate hybrid restart reproduced both archived compute-budget states exactly. [Matched-resource smoke runs](matched-resource-smoke-cpu.json) · [Compute-schedule restart check](compute-schedule-resume-cpu.json)

Repacking within each scored-token update preserved the documents, group boundaries and target counts. On a replay of approximately 1M emitted tokens per policy, with eight documents per microbatch, the GPT-2 plan used 42.2% fewer padded base positions on ordinary text and 20.8% fewer on subtree text. The full-size ordinary development plan uses this packing on a separate 100M-token run. This change is selected using position counts. Sustained CUDA speed remains a separate measurement. [Packing replay](packing-replay.json) · [100M development plan](../../configs/stage-ii-b-development-scale-ordinary-v1.json)

The 100M-token ordinary GPT-2 calibration launched on the larger verified release with a fresh initialization. The step-zero checkpoint matches the release and implementation hashes in the frozen plan. The completed schedule calculation selected 3,038 updates and 99,999,773 emitted tokens under the whole-document budget cap. The first logged update processed 32,867 emitted tokens, including 32,405 source tokens. The evaluation queues cover numerical and routing sensitivity and ordinary source loss at the 10M, 30M and 100M milestones. Both sensitivity reports include the text-only control at the same readout label budget. [Launch identity](scale-ordinary-launch-identity.json) · [Pinned launch inputs](scale-ordinary-launch-inputs.json) · [First update](scale-ordinary-first-update.json)

The finished ordinary run reached the schedule's 3,038 updates and 99,999,773 emitted tokens. It processed 98,531,381 source tokens across all 251,026 unique release excerpts. Logged training time was 19,235 seconds on the shared device, and the training estimate was 6.1634 × 10¹⁶ operations. Terminal archiving checked the checkpoint, milestone and raw log hashes. Evaluation of the final checkpoint is underway. [Verified training completion](ordinary-terminal-training/gpt2/summary.json) · [Milestone resources](scale-ordinary-milestone-resources.json)

At the terminal cap, source loss was 4.2700 nats per token on the same 11,601-token development sample used at 10M and 30M. The 30M checkpoint scored 4.7135 nats per token. All six sources improved from 30M to 100M, with decreases from 0.2186 to 0.6319 nats per token. The archive reconciles checkpoint and model hashes and verifies both the token counts and the aggregate loss from per-source totals. [Matched loss curve](scale-ordinary-source-loss-curve.json)

The full-size untrained control comes from the ordinary calibration's step-zero checkpoint. The exported weights match the initialization hash retained in the first restart state. On the numerical panel it scored 26.04% primitive recall, 29.17% composition, and 37.50% frozen diagnosis. Its wiring-ablated readout scored 38.89%. On the routing panel it scored 37.50% primitive recall, 35.42% composition, and 33.33% frozen diagnosis. All three routing shortcuts also scored 33.33% on diagnosis. The simulator scored 100% in each family on both panels. The raw scores match the archived gate hashes. [Untrained export provenance](scale-ordinary-initialization-export.json) · [Untrained numerical gate](scale-ordinary-untrained/numeric-gate.json) · [Untrained routing gate](scale-ordinary-untrained/routing-gate.json)

Between updates 10 and 40, the run processed 987,199 emitted tokens in 172.7 elapsed seconds, about 5,717 tokens per second. The pinned upstream reproduction was active on the same GB10 throughout this interval. This timing excludes schedule preparation, checkpoint saves and evaluation. [Training counters and estimated operations](scale-ordinary-early-resource-use.json)

The first periodic restart checkpoint, at update 100 and 3,290,691 emitted tokens, matched the logged exposure and operation counts. The saved state contained the step-100 optimizer and scheduler states and both CPU and CUDA random states. The live checkpoint check was read-only. [Restart checkpoint audit](scale-ordinary-first-restart-state.json)

The public fast EWoK evaluation is queued at the same three milestones. It uses the pilot's pinned 1,100 items and official causal completion evaluator. The fast EWoK results are secondary development measurements. [Evaluator and item checksums](pilot-ewok-fast/summary.json)

The 30M-token ordinary checkpoint scored 50.22% on official COMPS with equal weight for the four subsets. It answered 45,942 of 91,028 items correctly. The published final BabyLM checkpoint scored 55.85% and answered 53,095 items correctly. Its novel-word subset scored 61.08% without a distractor, 48.81% with a preceding distractor, and 51.30% with an intervening distractor. Independent replay matched both official reports. The ordinary 100M checkpoint is next on the same pinned bundle. [Verified 30M COMPS results](public-comps/ordinary-30M-verified.json) · [Verified published reference](public-comps/published-final-verified.json) · [COMPS replay](../../research/stage_ii_b_comps_replay.py)

The official fast entity-tracking decoder retained 2,238 of 3,152 public rows, with five candidates per item. The longest decoded input took 235 positions under both tested tokenizers, within each checkpoint's 1,024-position limit. With equal weight per operation count, ordinary GPT-2 scored 17.16% at 30M and 17.31% at 100M. It answered 380 and 365 items correctly, respectively. At 100M it corrected 164 earlier errors and introduced 179 new ones. The published final checkpoint scored 16.46% by operation count, with 396 items correct. Uniform choice among five candidates yields 20%. [Entity-tracking input audit](public-entity-tracking-preflight.json) · [Verified 100M result](public-entity-tracking/ordinary-100M-verified.json) · [Paired predictions](public-entity-tracking/ordinary-100m-paired.json)

The ordinary checkpoint's official fast BLiMP score rose from 57.99% at 30M to 62.90% at 100M. The paired audit covers 13,400 items across 67 categories and flags three identical candidate pairs. The 100M checkpoint corrected 1,262 errors and introduced 605 errors on the remaining items. The published final BabyLM reference scored 75.04%. [30M and 100M prediction audit](public-blimp-fast/30m-100m-paired.json) · [100M official report](public-blimp-fast/100000000-report.txt) · [100M and published reference audit](public-blimp-fast/100000000-paired.json)

An item-level EWoK audit paired the 30M ordinary checkpoint with the published full BabyLM reference. Both were correct on 323 of 1,100 items. The 30M checkpoint alone was correct on 217, and the published checkpoint alone was correct on 270. Both were wrong on 290. The reconstructed accuracies match the official reports of 49.09% and 53.91%. The 100M ordinary checkpoint scored 48.73%, with 536 correct. It answered 161 items that the 30M checkpoint missed and missed 165 that the 30M checkpoint answered. The archive verifies all three comparisons against the same pinned inputs and official reports. [30M and published](scale-ordinary-ewok-30m-published-paired.json) · [30M and 100M](scale-ordinary-ewok-30m-100m-paired.json) · [100M and published](scale-ordinary-ewok-100m-published-paired.json) · [EWoK verifier](../../research/stage_ii_b_ewok_compare.py)

At the 10M and 30M caps, the checkpoints answered 538 and 540 EWoK items correctly. The 30M checkpoint got 220 items right that the 10M checkpoint missed and missed 218 items that the 10M checkpoint got right. Both exports cover the same 1,100 benchmark items. [Paired public scores](scale-ordinary-ewok-10m-30m-paired.json)

At the first cap, the full-size GPT-2 backbone trained for 1,735.1 elapsed seconds and processed 9,973,132 emitted tokens. On the routing panel it scored 35.94% on primitive recall, 31.25% on composition and 33.33% on frozen 32-label diagnosis. Each shortcut also scored 33.33%, and the simulator scored 100% in every family. The routing gate failed. A preflight caught that the supplemental scoring queue inherited an evaluator revision without lexical-control support. The queue now uses the repository's lexical-capable evaluator with the same fixed thresholds, scores, and label splits. [Resource audit](scale-ordinary-10m-resource-use.json) · [Routing gate with lexical control](scale-ordinary-10m-routing-gate.json)

The same checkpoint failed the numerical gate. It scored 31.77% on primitive recall, 32.81% on composition, and 37.50% on frozen diagnosis. Both the wiring-ablated and lexical readouts reached 37.50%. The full model readout answered all three questions correctly on zero of the 48 audit triplets on each panel. The verified archive contains the exact checkpoint identity, raw predictions, gate decisions, source loss, and public EWoK scores. [10M milestone archive](scale-ordinary-milestones/10000000/summary.json)

The milestone resource ledger records cumulative training time, exposure, and operation counts and the increments between saved caps. Its first entry matches the checkpoint and counters in the independent 10M resource audit. [Milestone resource ledger](scale-ordinary-milestone-resources.json)

The terminal training archive is queued for GPT-2, SmolLM2 and BERT. It verifies the complete run records against the grid identity, training log, initialization, final backbone and archived checkpoints. It records memory peaks, schedule preparation and training time, and preserves launcher and recovery logs for the ordinary calibrations.

Across the 48 routing audit triplets, the model's top candidate set stayed fixed as the wiring changed under both zero-shot likelihood and the frozen readout. On the numerical panel, the full readout changed its top set in 18 of 48 groups, and the wiring-ablated readout did so in 15 of 48. [Triplet response audit](scale-ordinary-10m-triplet-responsiveness.json)

At the 30M cap, source loss fell to 4.7135 nats per token on the same 11,601 development tokens. The routing gate failed again at 35.42% primitive recall, 29.69% composition, and 33.33% frozen diagnosis. All three shortcut controls reached 33.33% diagnosis, and the simulator reached 100% in every family. [30M routing gate](scale-ordinary-30m-routing-gate.json)

The 30M numerical gate also failed at 27.08% primitive recall, 34.90% composition, and 37.50% frozen diagnosis. The lexical shortcut also reached 37.50%. The full readout recovered zero complete triplets on either panel. The raw scores and checkpoint hashes are in the verified milestone archive. [30M milestone archive](scale-ordinary-milestones/30000000/summary.json)

For the proposed four-cell grid at one billion emitted tokens per cell, 24 runs would take about 1,160 elapsed training hours if every arm sustained the rate measured for the ordinary arm on the shared GB10. This scenario excludes preparation and evaluation. At a three-point effect and four Bonferroni-adjusted contrasts, the block count for 80% marginal power depends sharply on the paired standard deviation. It is six, nine, and fifteen blocks at assumed paired standard deviations of one, two, and three points, respectively. The available development runs do not estimate that variance, and the scenarios do not register a design. [Power and compute scenarios](primary-resource-power-scenarios.json)

A deterministic full-size replay matched the trained ordinary checkpoint's 911 updates, token counters and estimated operations exactly. At the same estimated-operation cap, the planned ordinary hybrid, subtree NTP and subtree hybrid streams reached 29.40M, 28.23M and 27.90M emitted tokens. Their training and task outcomes remain unmeasured at these caps. [Four-cell cost replay](development-30M-cost-replay.json)

The terminal replay matched the trained ordinary checkpoint's 3,038 updates and all recorded operation components. At its estimated-operation cap, the ordinary hybrid, subtree NTP, and subtree hybrid schedules reached 98.10M, 94.14M, and 93.10M emitted tokens. At 100M emitted tokens the ordinary schedules saw 98.53M source tokens, while the subtree schedules saw 36.63M source tokens. Those two matching rules set different exposures. These are deterministic schedule calculations for the companion arms, whose training outcomes remain pending. [Terminal cost replay](development-100M-cost-replay.json)

## Confirmatory allocation status

| Tier | Status | Protocol dependency |
| --- | --- | --- |
| GPT-2 primary | Unregistered and unrun | Finish the full upstream reproduction and establish development competence. Estimate paired training variation and fix the primary horizon, common total-cost endpoint, cells, independent blocks and held-out construction before opening test results. |
| GPT-2 mechanism tier | Unregistered and unrun | Include the additional policies in the full factorial or register a separate tier covering subtree versus restatement, canonical recursion versus matched direct content, subtree versus level order, and organizer versus subtree. |
| Same-corpus architecture replication | Unregistered and unrun | Establish the selected backbones’ reference and competence evidence and register independent seeds and test families. The queued ordinary-text calibrations are development runs. |
| Independent corpus and larger-scale replication | Unregistered and unrun | Fix the independent corpus snapshot and actual shard sample, then apply the matched comparison logic under a separate resource and precision plan. The FineWeb-Edu candidate revision has been recorded. |

The 10M, 30M, and 100M full-size development checkpoints failed both task gates. The terminal routing scores were 39.06% primitive recall, 29.69% composition, and 33.33% frozen diagnosis. The three shortcut controls also scored 33.33% on diagnosis. Terminal numerical scores were 28.65% primitive recall, 35.42% composition, and 35.42% frozen diagnosis. The lexical control scored 37.50% diagnosis. The simulator scored 100% in every family on both panels. The full upstream reproduction is still running. [100M verified archive](scale-ordinary-milestones/100000000/summary.json) · [Numerical gate](scale-ordinary-milestones/100000000/numeric-gate.json) · [Routing gate](scale-ordinary-milestones/100000000/routing-gate.json) · [Upstream reference](../stage-ii-b-upstream-v1/README.md)

Numerical gate replay reproduced the recorded decisions for the exact initial weights and all three trained checkpoints. On the paired comparison with the untrained model, the 100M checkpoint gained five correct primitive answers and 12 correct composition answers in net, and lost three credits on frozen diagnosis. This comparison uses one initialization and the same development items. [Matched numerical comparison](scale-ordinary-numeric-matched-control.json)

A development wording check replaced typed edge descriptions with shorter sentences while holding the graph, edge order, questions, candidates, labels, and model fixed. Across 384 primitive and composition questions, the compact versions used 99,055 unpadded positions across candidate sequences, compared with 162,415 for the original. Primitive accuracy changed from 75 to 78 correct out of 192. Composition changed from 57 to 58 correct out of 192. The original wording and gate govern the scheduled study. [Paired wording check](scale-ordinary-100m-routing-wording.json)

The ordinary versus subtree pairing is eligible on all 251,026 development training excerpts. Requiring all seven policies on every excerpt leaves 163,825 excerpts and 19.80M source tokens, compared with 33.68M source tokens for the primary pairing. The restatement match rate varies across sources, from about 41% for Gutenberg to 93% for OpenSubtitles, so a shared factorial sample changes the source mix. The ledger records each contrast’s exact eligible set hash and per-source exposure. [Common eligibility audit](scale-corpus-common-eligibility.json)

## Reproduce the larger ordinary calibration

Prepare the pinned BabyLM corpus and tokenizer as documented in the upstream ledger and extract the pinned WordNet archive. Use the recorded CUDA Python environment. These commands create a new bank, development release, and calibration run. [Upstream setup](../stage-ii-b-upstream-v1/README.md) · [Python environment](../stage-ii-b-upstream-v1/runtime-environment.json)

```sh
strict=artifacts/stage-ii-b-upstream/babylm-baselines/strict-gpt2
source_files="$strict/data/BabyLM-2026-Strict"
tokenizer="$strict/tokenizers/BabyLM-2026-Strict/tokenizer.json"
model="$strict/configs/BabyLM-2026-Strict/config.json"
wordnet=artifacts/stage-ii-b-upstream/wordnet/dict
bank=artifacts/replay-stage-ii-b-bank
release=artifacts/replay-stage-ii-b-scale-release

python -m research.stage_ii_b_bank "$wordnet" "$tokenizer" "$bank"
python -m research.stage_ii_b_release "$source_files" "$wordnet" "$tokenizer" "$release" \
  --train-groups 180000 --dev-groups 192
python -m research.stage_ii_b_verify_release "$release" "$bank" "$source_files" \
  "$wordnet" "$tokenizer" artifacts/replay-stage-ii-b-release-checks.json
python -m research.stage_ii_b_eligibility "$release" artifacts/replay-stage-ii-b-common-eligibility.json
python -m research.stage_ii_b_grid configs/stage-ii-b-development-scale-ordinary-v1.json \
  "$release/train.jsonl" "$bank/manifest.json" "$model" artifacts/replay-stage-ii-b-ordinary-100m
python -m research.stage_ii_b_companion_grid artifacts/replay-stage-ii-b-ordinary-100m \
  "$release/train.jsonl" "$bank/manifest.json" "$model" \
  artifacts/replay-stage-ii-b-common-eligibility.json artifacts/replay-stage-ii-b-companion-100m
```

To reproduce the four-cell cost replay, use the verified development release and the archived ordinary checkpoint’s counters.

```sh
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m research.stage_ii_b_cost_replay \
  configs/stage-ii-b-development-scale-ordinary-v1.json \
  "$release/train.jsonl" "$bank/manifest.json" "$model" \
  results/stage-ii-b-development-v1/scale-ordinary-milestone-resources.json \
  artifacts/replay-stage-ii-b-30m-cost.json --cap 30000000
```

For the terminal replay, use `--cap 100000000` and a new output path.

Export each available cap checkpoint and evaluate the same two development panels using the fixed controls.

```sh
run=artifacts/replay-stage-ii-b-ordinary-100m/seed-356365880/O-ntp
audit=artifacts/replay-stage-ii-b-ordinary-100m-audit
controls=results/stage-ii-b-development-v1
gate=configs/stage-ii-b-development-gates-v1.json
mkdir "$audit"
python -m research.stage_ii_b_tasks "$audit/numeric" --groups 96 --seed 950284
python -m research.stage_ii_b_routing_tasks "$audit/routing" --groups 96 --seed 83957
for cap in 10000000 30000000 100000000; do
  folder="$audit/$cap"
  mkdir "$folder"
  python -m research.stage_ii_b_export "$run" "$(dirname "$tokenizer")" "$folder/export" \
    --budget-checkpoint "$cap"
  python -m research.stage_ii_b_language_eval "$folder/export" "$release" "$folder/language.json" \
    --max-per-source 16 --device cpu
  for panel in numeric routing; do
    oracle="$controls/oracle-control.json"
    if [ "$panel" = routing ]; then
      oracle="$controls/routing-oracle-control.json"
    fi
    python -m research.stage_ii_b_task_eval "$folder/export" "$audit/$panel" "$folder/$panel.json" \
      --groups 64 --fit-labels 32 --batch 12 --device cpu
    python -m research.stage_ii_b_gates "$gate" "$audit/$panel/development.jsonl" \
      "$folder/$panel.json" "$oracle" "$folder/$panel-gate.json" \
      --simple-control "$controls/$panel-lexical-shortcut.json"
  done
done
```

Use `python -m research.stage_ii_b_export "$run" "$(dirname "$tokenizer")" "$audit/untrained" --initialization` to reproduce the paired untrained control. The exporter checks that the stored step-zero snapshot has no training progress and verifies the backbone initialization hash.

The two-hop external executor uses the exported checkpoint and the same routing cases. Its JSON includes the raw one-hop and unaided candidate scores, failure locations, and the empirical reference-parent check. The `replay_report` function recomputes its family counts and path decisions against the hashed panel.

```sh
python -m research.stage_ii_b_routed_eval "$audit/30000000/export" "$audit/routing" \
  "$audit/30000000/external-routing.json" --groups 64 --batch 12 --device cpu
```

For the public score, run the pinned official evaluator after exporting each checkpoint. Set the three paths to the absolute paths of the exported checkpoint, the pinned `ewok_fast` directory, and a new score directory. Use the same Python overlay as for the upstream checks.

```sh
cd artifacts/stage-ii-b-upstream/babylm-eval/strict
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 \
  python -m evaluation_pipeline.sentence_zero_shot.run \
  --model_path_or_name "$exported_model" --data_path "$ewok_fast" --output_dir "$result_dir" \
  --backend causal --task ewok --batch_size 16 --save_predictions
```

Use the same command with the task and directory below for the other public evaluations. Use a fresh output directory for each task and checkpoint.

| Task argument | Pinned directory under the evaluator checkout | Batch size |
| --- | --- | ---: |
| `blimp` | `evaluation_data/fast_eval/blimp_fast` | 32 |
| `comps` | `evaluation_data/full_eval/comps` | 32 |
| `entity_tracking` | `evaluation_data/fast_eval/entity_tracking_fast` | 16 |
