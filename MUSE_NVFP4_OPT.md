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

### Multi-stream batching, scratch fusion, Q8 verification above 24 rows, and Blackwell shared-y kernels (2026-12-24)

Changes on top of `7b1434673` (PRO 5000, SM 12.0, 300 W limit, CUDA 13.3):

- GPU batched top-k enabled for `LLAMA_SPLIT_MODE_NONE` and multi-stream `LLAMA_SPLIT_MODE_LAYER` (`tools/server/server-context.cpp`, `src/llama-graph.cpp`).
- Batched multi-stream DFlash2 drafting and equal-length `use_dev_features` injection in one CUDA Graph (`src/llama-kv-cache.cpp`, `src/llama-kv-cache-iswa.cpp`, `common/speculative.cpp`). Verified via `nsys`: 100% of target and batched DFlash2 kernels run in CUDA Graphs.
- Direct `nvfp4_order` `mmq_few` scratch fusion in fused RMS norm and SwiGLU (`ggml/src/ggml-cuda/fusion.cu`, `norm.cu`, `unary.cu`) with coalesced 16-byte `int4` stores (`STACK: 0`), removing 209 of 211 standalone `quantize_mmq_few_q8_1` launches per round.
- Graph-level Q8 verification above 24 rows: verification batches (`n_outputs == n_tokens`) mark NVFP4 matmuls as `GGML_PREC_Q8` in `src/llama-graph.cpp` (and shared NVFP4 `lm_head` in `src/models/dflash.cpp`). Prefill batches (`n_outputs < n_tokens`) remain unchanged.
- Vectorized FP8 scale conversion in `load_tiles_nvfp4` (`ggml/src/ggml-cuda/mmq-load-tiles.cuh`), `Q8_0` `ncg = 4` stream kernel, and Blackwell `cp.async` shared-`y` `mul_mat_q_few_nvfp4_smem_y` kernels for `ncg = 4..8` (25 to 64 rows) in `ggml/src/ggml-cuda/mmq-few.cu` (`STACK: 0`, `REG: 115..152`, PDL `x` prefetch). For 32 rows, `ffn_gate+up` dropped from 220 to 159 us (75.9% DRAM), `ffn_down` from 113 to 84 us (70.4% DRAM), `attn QKVg` from 72 to 47 us, and `attn_wo` from 30 to 19 us.

Target-only Q8 verification pass time (2k context, 10-run average, default env without `GGML_CUDA_MMQ_PREC`):

| Batch rows | Target verify (full Q8) |
| --- | ---: |
| 8 | 15.76 ms |
| 24 | 21.90 ms |
| 32 | 21.62 ms |
| 48 | 35.35 ms |
| 64 | 38.91 ms |

Logit parity, WikiText-2 perplexity/KLD, and unit tests:

- Replay against `7b1434673` default precision at 1, 7, 8, 16, 24, and 512 rows: 6/6 bitwise equal (`bit_diff = 0`, `max_kl = 0.0`, top-1 match). Prefill precision is unchanged.
- Replay verification batches (`n_outputs == n_tokens`, default env) against `7b1434673` under `GGML_CUDA_MMQ_PREC=q8` at 8, 24, 25, 32, 64, and 65 rows: 6/6 full Q8 (`max_kl = 1.33e-3 .. 2.10e-3`, top-1 match; identical floor across 8 to 65 rows due to `ref_q8` using MMVQ on `lm_head` vs `mmq_few`).
- `test-backend-ops` on CUDA0: `MUL_MAT` (230/230 default `nvfp4|q8_0`, 94/94 `nvfp4` Q8), `RMS_NORM` (121/121), `GLU|SWIGLU|FUSE|RMS_NORM_MUL|RMS_NORM_ADD|CONV|GROUP` passed; `test-backend-sampler` passed.
- WikiText-2 (`wiki.test.raw`, `-c 512 -fa on`, F16 KV, full 563 chunks at `-b 512 -ub 512` default: `PPL = 6.8991 +/- 0.04696`). Per-batch-shape KLD and PPL over 32 chunks (8,192 scored tokens) against `-b 8 -ub 8` `GGML_CUDA_MMQ_PREC=q8` (`PPL = 6.2223 +/- 0.1791`, bitwise equal to `7b1434673`):

| Mode and batch size | Mean PPL (32 chunks) | Mean KLD vs `b=8 Q8` | Same top-1 | Notes |
| --- | ---: | ---: | ---: | --- |
| Default, `-b 8 -ub 8` | 6.2223 | 0.000000 | 100.00% | `ncg = 1` Q8, exact match |
| Default, `-b 16 -ub 16` | 6.2222 | 0.000592 | 99.09% | `ncg = 2` Q8 (bitwise equal to `7b1434673`) |
| `PREC=q8`, `-b 32 -ub 32` | 6.2196 | 0.000581 | 99.01% | New `smem_y<4>` Q8 kernel across all 512 tokens |
| `PREC=q8`, `-b 64 -ub 64` | 6.2242 | 0.000518 | 99.07% | New `smem_y<8>` Q8 kernel across all 512 tokens |
| Default, `-b 32 -ub 32` | 6.2265 | 0.002438 | 97.90% | Q4 prefill (`pos < 256`) + new Q8 verify (`pos >= 256`) |
| Default, `-b 64 -ub 64` | 6.2338 | 0.002509 | 98.04% | Q4 prefill (`pos < 256`) + new Q8 verify (`pos >= 256`) |
| Default, `-b 512 -ub 512` | 6.3112 | 0.020907 | 94.01% | Standard Q4 FFN prefill (bitwise equal to `7b1434673`) |
| `PREC=q4`, `-b 32 -ub 32` | 6.3807 | 0.032188 | 92.82% | All-Q4 contrast (FFN + attention Q4) |

End-to-end PRO 5000 results (>25k prompts, `xhigh`, temp 1.0, top_p 0.95, top_k 64, F16 KV, `ngram-mod` off, `-ub 512`, 0/0 graph reallocs; see [MUSE_LAUNCH_PROFILES.md](MUSE_LAUNCH_PROFILES.md) for full table including `-ub 1024` and production launch):

| Profile | 7b1434673 round time | Patched round time (full Q8) | Speedup | Effective / steady decode |
| --- | ---: | ---: | ---: | ---: |
| 1 x 1M (2048 tok x 4) | 20.60 ms/rd | 20.34 ms/rd | 1.01x | 150.0 tok/s (3.05 tok/rd) |
| 2 x 1M (2048 tok x 2) | - | 24.12 ms/rd | - | 244.8 / 259.0 tok/s |
| 4 x 512k (2048 tok x 4) | 42.35 ms/rd (Q4 FFN) | 29.67 ms/rd | 1.43x | 377.3 / 453.1 tok/s |
| 4 x 256k (2048 tok x 4) | - | 29.38 ms/rd | - | 380.4 / 483.7 tok/s |
| 8 x 256k (512 tok x 8) | 69.64 ms/rd (Q4 FFN) | 52.61 ms/rd | 1.32x | 413.4 / 484.6 tok/s |

Tried and dropped:

- Loop reorder and removing `dA` in `mmq-vec-dot.cuh`: register pressure stayed at 255 / spilled local memory.
- 1-unit ring stage for `ncg = 1` in `mmq-few.cu`: slowed single-stream from 20.03 to 20.82 ms/rd.
- Dynamic `bar.sync %0, 64` in `mmq-few.cu`: reserved all 16 hardware barriers per block, capping occupancy at 1 block/SM (fixed with compile-time `bar.sync 1/2, 128`).
- 2 K-warps x 2 C-warps without shared `y`: halved K-warps on `ffn_down` and slowed 4-stream rounds to 36.90 ms/rd.
- `#pragma unroll 1` on `xs[k]` in `norm.cu`: caused 32-byte stack spill.

## Priorities

1. Q8 verification above 24 rows is fixed at the graph level; `4 x 512k` and `8 x 256k` run full Q8 verification at 29.7 ms/rd and 52.6 ms/rd. Keeping `--spec-ngram-mod-n-max 23 --spec-ngram-mod-n-min 16` is still optional and slightly faster on `xhigh` copy workloads by avoiding false long matches during reasoning.
2. Single-stream (`20.34 ms/rd`) is near the 1237 GB/s raw DRAM weight floor (~14.9 ms for target + draft weights plus 1.7 ms flash attention and 0.6 ms host idle). Further single-stream gains need a higher-acceptance draft model.
3. With `kv_unified = false`, non-contiguous active slots (for example `{0, 1, 3}` after slot 2 finishes) currently split into two micro-batches in `llama_batch_allocr::split_equal`; compacting non-contiguous slot scheduling would eliminate that transient tail overhead.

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
