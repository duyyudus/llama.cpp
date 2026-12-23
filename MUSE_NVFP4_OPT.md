# Muse NVFP4 optimization

## RTX PRO 5000 baseline

The GGUF pins attention projections and output to Q8 activations. FFN uses Q8 for [few-row verification](ggml/src/ggml-cuda/mmq-few.cu#L1503) and Q4 for [wide prefill](ggml/src/ggml-cuda/mmq.cu#L134). Seven drafts plus one token fill one eight-row group.

[The few-row path ends at 24 rows](ggml/src/ggml-cuda/mmq-few.cu#L1722). Four streams batched as 32 rows or long `ngram-mod` drafts can switch FFN verification to Q4. With the default 64-token `ngram-mod` limit, one stream can reach 65 rows.

Track Q8 verification above 24 rows as a separate correctness change. Mark verification batches as Q8 in the graph. Do not raise the row cutoff: the kernel cannot tell verification from prefill by row count. Prefill precision must not change. Test 8, 24, 25, 32 and 65 rows.

### Measured 2026-12-23 at 07167d6a4

PRO 5000 at its 300 W limit, one stream, `ngram-mod` off, seven drafts, F16 KV, `-c 131072`. Each pass ran the four long prompts from [MUSE_LAUNCH_PROFILES.md](MUSE_LAUNCH_PROFILES.md) with seeds 42 and 7, xhigh, 2048 output tokens. Both passes gave identical text.

| Pass | Prefill, tok/s | Decode, tok/s | Tokens per round | Time per round |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4103 | 137.5 | 3.12 | 22.68 ms |
| 2, warm GPU | 3987 | 136.2 | 3.12 | 22.90 ms |

Verification takes 18.5 ms of a 22.8 ms round, drafting 3.7 ms, sampling and acceptance 0.5 ms. An `nsys` trace of 67 eight-row verifications (one prompt, 18.1 ms each) gave:

| Verification work | Time | Share |
| --- | ---: | ---: |
| FFN gate and up matmuls | 7.2 ms | 40% |
| FFN down matmul | 3.5 ms | 19% |
| Attention Q and gate matmuls | 2.2 ms | 12% |
| Flash attention | 1.4 ms | 8% |
| Attention output matmul | 0.9 ms | 5% |
| Attention K and V matmuls | 0.8 ms | 5% |
| Activation quantization | 0.7 ms | 4% |
| Output head, norms and other | 1.4 ms | 8% |

## Results

Commit 343b61899: [few-row groups](ggml/src/ggml-cuda/fusion.cu#L2198) quantize a shared input once and run its matmuls in one launch, for 7 and 8 rows. Feature prompt, seed 42, warm GPU, average of two runs:

| Build | Time per round | Decode, tok/s |
| --- | ---: | ---: |
| 07167d6a4 | 22.88 ms | 145.0 |
| Attention Q, K, V and gate grouped | 21.97 ms | 151.0 |
| FFN gate and up grouped too | 21.62 ms | 153.5 |

The text was identical. Logits were bitwise equal to 07167d6a4 after a 25,600-token prefix at 16 batch shapes from 1 to 65 rows.

Tried and dropped:

- NVFP4 draft instead of Q8, all eight requests: 142.3 against 143.0 tok/s. Rounds were 0.7 ms shorter, but tokens per round fell from 3.12 to 3.01.
- L2 prefetch, a third ring stage and 32-row tiles in the few-row kernel: slower or no better on every matrix shape.

The PRO 5000 reads at most 1237 GB/s in a raw read test. The output head reaches 1203 GB/s, so the kernel is close to the limit. The remaining loss is a few microseconds per launch.

### Q4 against Q8 verification

Measured 2026-12-23 on the PRO 5000. Two long prompts were read once with the default precision. Then 1536 tokens of xhigh output per prompt, sampled from the model, were replayed from that state. Each row is the mean over both prompts, against eight-row Q8 verification. Sampling difference is the total variation distance between the top_k 64, top_p 0.95 distributions at temperature 1.0.

| Replay | Mean KL | Same top token | Sampling difference |
| --- | ---: | ---: | ---: |
| 32 rows, Q8 | 0.0005 | 99.4% | 0.7% |
| 65 rows, Q8 | 0.0005 | 99.4% | 0.7% |
| 32 rows, default (FFN Q4) | 0.0122 | 95.2% | 3.8% |
| 65 rows, default (FFN Q4) | 0.0115 | 95.5% | 3.6% |
| 8 rows after a Q8 prefill | 0.0118 | 96.3% | 3.2% |

The precision causes the difference, not the batch size. It is about as large as the effect of Q4 prefill. This is the distance from Q8, not a measure of answer quality. `GGML_CUDA_MMQ_PREC=q8` is not a good fix: prefill fell from 3310 to 1870 tok/s.

### Q8 KV cache against F16

Measured 2026-12-23 on the PRO 5000 with `-ctk q8_0 -ctv q8_0` settings. Q8 is slower and changes the output, so keep F16. It only saves memory: 47% of the KV cache, about 6 GB at 1M context.

Speed, one run each. Verify is the median of 60 eight-row batches. Prefill covers the tokens since the previous depth. The text is one prompt repeated.

| Context | Verify F16 | Verify Q8 | Change | Prefill F16, tok/s | Prefill Q8, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 28k | 18.2 ms | 19.7 ms | +8% | 3521 | 3389 |
| 120k | 23.4 ms | 30.2 ms | +29% | 1571 | 1548 |
| 240k | 29.9 ms | 45.7 ms | +53% | 795 | 788 |

Distance from F16, same replay method as above, but each prompt was read with its own KV type:

| Prompt | Mean KL | Same top token | Sampling difference |
| --- | ---: | ---: | ---: |
| Feature, 31k | 0.0062 | 97.6% | 2.3% |
| Review, 25k | 0.0223 | 94.5% | 4.5% |

Both types use the same F16 attention kernel, and Q8 values are converted to F16 inside it. From 28k to 240k, F16 processes KV data at only about 240 GB/s, far below the 1237 GB/s read limit, so less data does not help. The Q8 loader also has no asynchronous copy. Not tested: quality above 31k tokens and the 24 GB cards.

## Priorities

1. Keep one-stream verification at 24 rows or fewer with `--spec-ngram-mod-n-max 23 --spec-ngram-mod-n-min 16`. The default minimum of 48 would drop shorter matches. Up to three streams with seven drafts also fit, if no prompt is read in the same batch and no long `ngram-mod` draft is used.
2. Fix Q8 verification above 24 rows only if four or more streams become common.
3. For more single-stream speed, use a better draft model. More kernel work has little left to gain.

## Allowed optimizations

- Try lossless repacking, vector loads, shared-memory tuning, TMA transfers and fewer launches. CUDA Graphs are enabled. Reduce rebuilds if measured.
- Keep exact rejection sampling with the [actual DFlash2 proposal probabilities](common/speculative.cpp#L1774). Greedy proposals require the corresponding point mass.

## Excluded optimizations

- Greedy target sampling, narrower sampling, lower reasoning effort or relaxed acceptance.
- Lower target, accumulation or KV precision, W4A4 attention, global `GGML_CUDA_MMQ_PREC=q4` or extending Q4 verification.

## Quality requirements for future benchmarks

- Remeasure the [old PRO 5000 baseline](MUSE_LAUNCH_PROFILES.md) with identical prompts over 25k tokens, xhigh, temperature 1.0, top_p 0.95, top_k 64, the same NVFP4 GGUF and F16 KV.
- Replay fixed token prefixes. Require bitwise-equal logits against the old build at each matching batch shape. No nonzero KL tolerance is approved for speed changes. Report mean and p99 KL across shapes for information only, because different shapes can use different kernels.
- The Q8 verification fix is exempt from parity with the old build above 24 rows. Compare those shapes with the old build under `GGML_CUDA_MMQ_PREC=q8`, for this test only. After the fix lands, use the fixed build as the parity baseline for speed changes.
- Until the fix lands, measure the baseline with one stream and `ngram-mod` off, so verification stays at eight rows and Q8.
- Test the sampler separately on fixed logits. Draw a new draft from the proposal distribution for each trial. Compare token counts over independent seeds with target probabilities using a chi-square test, pooling rare bins. Include rejection and bonus draws.
- Report wall time per round and committed tokens per round by batch shape. Profile verification, drafting, sampling and synchronization. Report tok/s secondarily.

## Benchmark caveats

- [Basalt](https://github.com/jesdga95/basalt/blob/14a54d72362ff3c92d15acc19fd3054cf20bc3b6/docs/models/museglimmer.md) used INT8 KV and [temperature 0 for 999 tok/s JSON, 0.6 for conversation and prose](https://github.com/jesdga95/basalt/blob/14a54d72362ff3c92d15acc19fd3054cf20bc3b6/src/program/bench_options.cpp#L41-L45). W4A4 prompt attention raised mean KL divergence against the NVFP4 reference from 0.0354 to 0.0430 versus A16.
- [ninfer](https://github.com/Neroued/ninfer/blob/06013e643f84b02ed73b3b01a21ff26dfb3aa224/src/runtime/contract/sampling.cpp) caps top_k at 20, even for 0. Its [stochastic benchmark](https://github.com/Neroued/ninfer/blob/06013e643f84b02ed73b3b01a21ff26dfb3aa224/tools/bench/run_serve_corpus.py#L376-L392) uses temperature 0.6 and presence penalty 1.0.
