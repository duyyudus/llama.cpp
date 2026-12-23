# Muse tensor parallel optimization

## Scope and hardware

This note tracks `-sm tensor` multi-GPU optimizations for Muse Glimmer 1.5 30B (`Q6_K_XL`, F16 KV, DFlash2 speculative decoding) on non-P2P CUDA rigs:

- `PRO 5000 (72 GB, Blackwell) + RTX 4090 (24 GB)`: both at PCIe x8 (29 GB/s on PRO 5000, 13 GB/s on 4090), no P2P.
- `RTX 4090 (24 GB) + RTX 3090 (24 GB)`: 3090 at PCIe x4, no P2P.

The single-GPU decode kernel fusions (dual-RMS-norm + residual + direct `mmq_few` scratch, `unary_gated` to `mmq_few` scratch, fused `dflash2_conv`, grouped `Q8_0`/`Q6_K` `mmq-few`, and the ISWA K fusion fix) also apply to single-GPU and layer-split Q6/Q8 runs. The AllReduce, prefill overlap, META cache, and distributed top-k changes apply to `-sm tensor`.

## Summary of changes (commit ce768f1f7)

- Full-duplex host-staged AllReduce with 128-byte alignment, selected by default for 2 non-P2P Volta+ CUDA GPUs ([ggml-cuda.cu](ggml/src/ggml-cuda/ggml-cuda.cu#L1817)). FP32 payloads >= 128 KiB (>= 5 tokens at `n_embd = 6656`) are cast to BF16 on the PCIe wire and summed back to FP32 ([allreduce.cu](ggml/src/ggml-cuda/allreduce.cu#L552)); single-token decode stays exact FP32.
- Token-chunked prefill `MUL_MAT + AllReduce` overlap ([allreduce.cu](ggml/src/ggml-cuda/allreduce.cu#L1213)) hides PCIe AllReduce behind weight matrix computation during prompt eval.
- 8-slot LRU META compute and graph cache ([ggml-backend-meta.cpp](ggml/src/ggml-backend-meta.cpp#L426)), async META <-> CUDA copies, and aligned tensor splits eliminate META graph reallocations across mixed prefill, decode, and multi-stream batch shapes.
- Zero-copy DFlash target feature sharing via `layer_inp_dev` on simple device 0 ([llama-context.cpp](src/llama-context.cpp#L1869)) and distributed top-k over META ([llama-context.cpp](src/llama-context.cpp#L1250)).
- Decode kernel fusions: fused dual-RMS-norm + residual with direct `mmq_few` `q8_1` scratch output ([norm.cu](ggml/src/ggml-cuda/norm.cu#L1243), [fusion.cu](ggml/src/ggml-cuda/fusion.cu#L3508)), `unary_gated` to direct `mmq_few` scratch ([unary.cu](ggml/src/ggml-cuda/unary.cu#L378)), fused `dflash2_conv_f32_kernel` ([fusion.cu](ggml/src/ggml-cuda/fusion.cu#L2255)), grouped `Q8_0`/`Q6_K` `mmq-few` ([mmq-few.cu](ggml/src/ggml-cuda/mmq-few.cu#L1731)), and an ISWA K fusion fix.

## PRO 5000 + 4090: single stream (128k)

Measured 2026-12-23 on the `feature` prompt (31,446 tokens, from [MUSE_LAUNCH_PROFILES.md](MUSE_LAUNCH_PROFILES.md)), seed 42, 2048 output tokens, `xhigh`, temperature 1.0, without `ngram-mod`. One run each. Compare time per round rather than decode tok/s because probabilistic runs draw different answers:

| Setup | Prefill, tok/s | Decode, tok/s | Tokens per round | Time per round | Wall | VRAM (PRO 5000 / 4090) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PRO 5000 alone (baseline 890d21d66) | 2384 | 112.3 | 3.41 | 30.3 ms | - | - |
| Tensor split 55,45 (baseline 890d21d66, NCCL FP32) | 2162 | 132.5 | 3.58 | 26.9 ms | 30.0 s | - |
| Patched, exact flags (`-ts 55,45 -ub 512 -devd CUDA0`) | 3099 | 171.7 | 3.75 | 21.8 ms | 22.1 s | 21.3 / 13.4 GiB |
| Patched, `-ts 55,45 -ub 1024`, tensor-split draft (no `-devd`) | 3229 | 153.7 | 3.34 | 21.7 ms | 23.1 s | 21.1 / 15.9 GiB |
| Patched, `-ts 58,42 -ub 1024`, tensor-split draft (no `-devd`) | 3072 | 166.5 | 3.58 | 21.5 ms | 22.6 s | 22.3 / 14.8 GiB |
| Patched, exact flags, strict FP32 wire (`BF16_THRESHOLD=0`) | 2232 | 151.8 | 3.51 | 23.1 ms | 27.6 s | 21.3 / 13.4 GiB |

At 21.5-21.8 ms per round, Q6 tensor split matches or beats NVFP4 on the PRO 5000 alone (21.6 ms per round, see [MUSE_NVFP4_OPT.md](MUSE_NVFP4_OPT.md)).

Four-prompt long-context set (seed 42, 2048 output tokens, `xhigh`, temperature 1.0, without `ngram-mod`):

| Prompt (tokens) | Exact (`-ts 55,45 -ub 512 -devd CUDA0`) | Tuned (`-ts 55,45 -ub 1024`, no `-devd`) |
| --- | --- | --- |
| feature (31,446) | 3099 tok/s pp / 21.84 ms/rd (171.7 tok/s, 3.75 tok/rd) | 3229 tok/s pp / 21.69 ms/rd (153.7 tok/s, 3.34 tok/rd) |
| review (25,370) | 3077 tok/s pp / 21.78 ms/rd (117.0 tok/s, 2.55 tok/rd) | 3204 tok/s pp / 21.62 ms/rd (121.5 tok/s, 2.63 tok/rd) |
| bugs (27,754) | 3051 tok/s pp / 21.83 ms/rd (146.3 tok/s, 3.20 tok/rd) | 3215 tok/s pp / 21.68 ms/rd (146.9 tok/s, 3.19 tok/rd) |
| tests (26,941) | 3008 tok/s pp / 21.84 ms/rd (156.7 tok/s, 3.42 tok/rd) | 3210 tok/s pp / 21.64 ms/rd (143.6 tok/s, 3.11 tok/rd) |
| 4-prompt mean | 3059 tok/s pp / 21.82 ms/rd | 3214 tok/s pp / 21.66 ms/rd |

## PRO 5000 + 4090: 4 streams x 512k (-c 2097152 -np 4)

At `4 x 512k`, F16 KV cache takes ~26.7 GiB total (13 full-attention layers + 39 SWA layers, `n_head_kv = 2`). Because `n_head_kv = 2`, `-sm tensor` always splits the KV cache 50/50 (~13.4 GiB per GPU) regardless of `-ts`, which limits the RTX 4090 weight share to 30-34%.

Without capping draft ubatch, the DFlash draft context (`-devd CUDA0`) still reserves a full-ubatch META compute buffer on the 4090 via the shared `lm_head` (`408 MiB` at `-ub 512`, `815 MiB` at `-ub 1024`), so `-ts 65,35 -ub 512` and `-ts 70,30 -ub 1024` OOM on startup. Passing `--spec-draft-n-ubatch 64` has no speed penalty (DFlash decodes `4 x 8 = 32` tokens per step) and saves ~356 MiB at `-ub 512` and ~764 MiB at `-ub 1024`, unlocking `-ts 66,34 -ub 512` (peak 23.6 GiB on 4090), `-ts 68,32 -ub 512` (loaded 22.9 GiB on 4090), and `-ts 70,30 -ub 1024` (peak 23.9 GiB on 4090).

Measured 2026-12-23 at `-c 2097152 -np 4` (`xhigh`, temperature 1.0, seed 42, without `ngram-mod`, 0 graph reallocs across all runs). Cold 4-stream runs all four long prompts concurrently (`111.5k` prompt tokens + `4 x 2048` output tokens). Pure 4-stream decode primes all four slots (`25k-31k` cached KV each, `prompt_n = 1`) and decodes `4 x 2048` tokens simultaneously; `4-act ms/rd` is the round time of the first-finishing stream (100% overlapped with all 4 slots active), and steady decode is the mean sum of server `tg_3s` while all 4 slots decode:

| Setup (`-c 2097152 -np 4`) | 4-stream cold wall | 4-stream cold eff pp | 4-act decode, ms/rd | 4-act steady decode, tok/s | 1-stream feature (pp / ms/rd / tg) | Peak VRAM (PRO 5000 / 4090) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Patched TP `-ts 66,34 -ub 512 --spec-draft-n-ubatch 64` | 77.5 s | 2614 | 48.2 ms | 254.3 | 2612 / 23.7 ms / 143.9 | 36.4 / 23.6 GiB |
| Patched TP `-ts 70,30 -ub 1024 --spec-draft-n-ubatch 64` | 73.5 s | 2723 | 48.9 ms | 237.0 | 2719 / 24.2 ms / 141.2 | 37.8 / 23.9 GiB |
| Patched TP `-ts 70,30 -ub 512` | 76.0 s | 2712 | 49.0 ms | 239.5 | 2590 / 24.1 ms / 142.8 | 37.5 / 23.5 GiB |
| NCCL AR TP `-ts 70,30 -ub 512` (`AR=nccl`, no overlap/scratch) | 82.1 s | 2402 | 51.6 ms | 237.6 | 2401 / 25.4 ms / 136.5 | 37.8 / 23.7 GiB |
| Single PRO 5000 (`-sm none -ub 512`) | 87.1 s | 2189 | 54.6 ms | 222.9 | 2206 / 29.3 ms / 113.8 | 58.3 / 0.0 GiB |
| Layer split (`-sm layer -ts 36,17 -ub 512`) | 93.7 s | 2276 | 62.0 ms | 200.7 | 2362 / 33.0 ms / 103.5 | 42.6 / 20.0 GiB |

Note: the `NCCL AR TP` row disables custom AllReduce, prefill overlap, and scratch conversion via env vars, while keeping the compiled META LRU graph cache (0 reallocs), aligned splits, fused norms, `dflash2_conv`, and `mmq-few` kernels. Even at `66,34` / `70,30`, patched tensor split beats both a single PRO 5000 (+23.6% faster 1-stream decode round, +13.4% faster 4-stream decode round, 15.7% shorter cold wall at `-ub 1024`) and layer split, and matches or exceeds the single-PRO-5000 NVFP4 `4 x 512k` decode rates (`143 tok/s` 1-stream, `229 tok/s` 4-stream) at `Q6_K_XL`.

## PRO 5000 + 4090: 4 x 256k and 2 x 512k (-c 1048576)

Halving total KV cache to 1M tokens (`-c 1048576`, ~13.4 GiB total = ~6.7 GiB per GPU) frees ~6.7 GiB on the RTX 4090, restoring balanced `-ts 55,45` / `-ts 58,42` splits, `-ub 1024`, and tensor-split DFlash (no `-devd CUDA0` or `--spec-draft-n-ubatch` needed) with 2-3 GiB of 4090 headroom.

Measured 2026-12-23 (`xhigh`, temperature 1.0, seed 42, without `ngram-mod`, 0 graph reallocs across all runs). `4 x 256k` uses all four long prompts (`111.5k` prompt + `4 x 2048` out); `2 x 512k` uses `feature` + `bugs` (`59.1k` prompt + `2 x 2048` out):

| Setup (`-c 1048576`) | N-stream cold wall | N-stream cold eff pp | N-act decode, ms/rd | N-act steady decode, tok/s | 1-stream feature (pp / ms/rd) | Peak VRAM (PRO 5000 / 4090) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `4 x 256k` TP `-ts 55,45 -ub 1024` (no `-devd`) | 69.8 s | 3311 | 50.8 ms | 253.2 | 3221 / 22.2 ms | 27.5 / 22.3 GiB |
| `4 x 256k` TP `-ts 58,42 -ub 1024` (no `-devd`) | 71.0 s | 3031 | 49.1 ms | 248.5 | 3055 / 21.9 ms | 28.7 / 21.1 GiB |
| `2 x 512k` TP `-ts 58,42 -ub 1024` (no `-devd`) | 39.3 s | 3080 | 31.7 ms | 204.4 | 3038 / 21.9 ms | 29.0 / 21.5 GiB |
| `2 x 512k` TP `-ts 55,45 -ub 1024` (no `-devd`) | 40.0 s | 3240 | 32.6 ms | 203.5 | 3198 / 22.3 ms | 27.8 / 22.6 GiB |
| `2 x 512k` Single PRO 5000 (`-sm none -ub 512`) | 52.7 s | 2200 | 37.6 ms | 174.1 | 2192 / 29.3 ms | 44.7 / 0.0 GiB |

Key takeaways at `-c 1048576`:

- `2 x 512k` is the overall sweet spot: `2 x 8 = 16` verification rows stay inside `mmq-few` (`<= 24` rows), keeping full `1 x 128k` single-stream speed (`21.9 ms/rd`, `3038-3198 tok/s` pp) while running two concurrent 512k streams at `31.7 ms/rd` (`102-112 tok/s` per stream, `204 tok/s` steady, 25.3% shorter cold wall than a single PRO 5000).
- `4 x 256k` boosts 4-stream cold prefill by +22-27% (`3311 tok/s`, cutting cold wall from `77.5 s -> 69.8 s`) and restores full 1-stream speed (`21.9 ms/rd`, `3221 tok/s` pp), while freeing ~2.5 GiB on the 4090. Four-active decode stays around `49-51 ms/rd` (~`250 tok/s`) because 32 rows fall out of `mmq-few` into generic `mmq`, where the Blackwell PRO 5000 is faster relative to the 4090 (~`64/36` balance) and tensor-split draft adds 10 extra 32-row AllReduces.

## 4090 + 3090: single stream (128k)

Measured 2026-12-23 on `CUDA_VISIBLE_DEVICES=1,2` (`feature` prompt, 31,446 tokens, seed 42, 2048 output tokens, `xhigh`, temperature 1.0, without `ngram-mod`):

| Setup (`CUDA_VISIBLE_DEVICES=1,2`, `-sm tensor`) | Prefill, tok/s | Decode, tok/s | Tokens per round | Time per round | Wall | VRAM (4090 / 3090) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 2026-12-21 (4-prompt set, even split, `-ub 512`) | 1196 | 82.2 | - | 37.5 ms | - | 17.9 / 16.2 GiB |
| Patched, even split, `-ub 512 -devd CUDA0` | 1762 | 126.2 | 3.60 | 28.5 ms | 34.1 s | 18.1 / 16.1 GiB |
| Patched, `-ts 55,45 -ub 1024`, tensor-split draft (no `-devd`) | 1876 | 115.7 | 3.24 | 28.0 ms | 34.5 s | 18.5 / 17.7 GiB |

The patched engine cuts `4090 + 3090` decode round time by ~9 ms (`37.5 -> 28.0-28.5 ms`) and matches reversed layer split wall time on a 31k prompt at 2048 output tokens while decoding ~40% faster per round.

## Quality and numerical verification

Correctness checks passed on `ce768f1f7`:

- `test-backend-allreduce`: 81/81 passed with both BF16 wire (default) and strict FP32 wire (`GGML_CUDA_AR_BF16_THRESHOLD=0`) on `PRO 5000 + 4090` and `4090 + 3090`.
- `test-backend-ops`: 2,531/2,531 affected ops and 318/318 `MUL_MAT` (`q6_K`, `q8_0`, `q5_K`) passed on both `CUDA0` and `CUDA1`; `test-backend-sched` passed.
- Greedy token parity (4k prompt, 128 generated tokens): 128/128 exact match across patched BF16 wire, NCCL FP32, and single-GPU PRO 5000.

WikiText-2 (`wiki.test.raw`) perplexity and KL-divergence on `PRO 5000 + 4090` (`-sm tensor -ts 55,45`) against single-GPU PRO 5000 (`-sm none`) exact FP32 logits:

| Path | Mode | Mean PPL | Delta PPL | Mean KLD | Same top-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill (`-c 512 -b 512 -ub 512`, 32 chunks, base 6.0905) | NCCL FP32 (baseline AR) | 6.0948 | +0.0043 | 0.000833 | 98.90% |
| Prefill (`-c 512 -b 512 -ub 512`, 32 chunks, base 6.0905) | Internal FP32 wire | 6.0984 | +0.0079 | 0.000781 | 99.02% |
| Prefill (`-c 512 -b 512 -ub 512`, 32 chunks, base 6.0905) | Internal BF16 wire (default) | 6.0935 | +0.0030 | 0.000799 | 99.00% |
| Decode (`-c 512 -b 8 -ub 8`, 12 chunks, base 8.0671) | NCCL FP32 (baseline AR) | 8.0899 | +0.0228 | 0.000818 | 99.18% |
| Decode (`-c 512 -b 8 -ub 8`, 12 chunks, base 8.0671) | Internal FP32 wire | 8.0960 | +0.0289 | 0.000572 | 98.99% |
| Decode (`-c 512 -b 8 -ub 8`, 12 chunks, base 8.0671) | Internal BF16 wire (default) | 8.0950 | +0.0279 | 0.000698 | 99.05% |

Both prefill and decode BF16-wire KLD stay slightly below the baseline NCCL FP32 tensor-split KLD against single-GPU (dominated by FP32 split reduction order rather than BF16 wire rounding).

## Environment knobs

- `GGML_CUDA_ALLREDUCE=internal|nccl|host`: selects AllReduce backend (defaults to `internal` for 2 non-P2P Volta+ CUDA GPUs).
- `GGML_CUDA_AR_BF16_THRESHOLD=<bytes>`: minimum FP32 payload size for BF16 wire transport (default `131072`, 128 KiB). Set to `0` for strict FP32 on the wire (costs ~28% prefill and ~1.3 ms/rd decode on PCIe x8).
- `GGML_CUDA_AR_OVERLAP=0` / `GGML_CUDA_AR_OVERLAP_CHUNKS=<N>`: disable or tune chunked prefill `MUL_MAT + AllReduce` overlap.
- `GGML_CUDA_CONVERT_SCRATCH=0`: disable direct `mmq_few` `q8_1` scratch fusion from norms, `unary_gated`, and `dflash2_conv`.

## Remaining hardware limits

- On `PRO 5000 + 4090` at 128k (`-ts 58,42`), single-stream decode (`21.5 ms/rd`) is within ~`1 ms` (~95%) of the raw VRAM + PCIe floor (`~12.8 ms` weight reads + `~1.7 ms` attention/norms + `~1.9 ms` for 104 ARs at ~`18.5 us/call` + `~3.5-4.0 ms` DFlash2 draft). Single-stream prefill (`3214-3229 tok/s`) is at ~80-85% of ideal 2-GPU Q6 scaling, limited by PCIe Gen4 x8 AllReduce tail on `wo` and Q6 MMQ compute.
- At `-np 4` (32 verification rows = `4 x 8`), two separate gaps remain: at `4 x 512k`, the 50/50 KV split caps the 4090 at 30-34% weight share; and for any `-np 4` run, 32 rows exceed `mmq-few`'s 24-row cap (`MMQ_FEW_MAX_NCG = 3` in [mmq-few.cu](ggml/src/ggml-cuda/mmq-few.cu#L27)), falling back to generic `mmq` without grouped projections or direct `q8_1` scratch fusion, plus ~44 MB/round of non-overlapped 32-row AllReduces.
