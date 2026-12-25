# Muse Glimmer 1.5 30B launch lines

## Index

| Profile | Quant | Split | Context (streams) | 1-stream (pp / decode) | N-stream decode (all active) | VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| [PRO 5000: IQ4_XS, 4 x 512k](#pro-5000-iq4_xs-4-streams-x-512k-port-8081) | IQ4_XS | Single | 2M (`4 x 512k`, `2 x 1M`, `8 x 256k`) | 3369 tok/s / 20.3 ms/rd (141-152 tok/s) | 4s: 28.0-28.3 ms/rd (417-439 steady); 8s: 46.7 ms/rd (538 steady) | 47.0 GiB |
| [4090: IQ4_XS, 256k](#4090-iq4_xs-256k-mmproj-on-the-3090-port-8080) | IQ4_XS | Single (mmproj on 3090) | 256k (`1 x 256k`) | 3115 tok/s / 24.91 ms/rd (118.8 tok/s) | - | 21.4 / 2.5 GiB |
| [3090: IQ4_XS, 256k](#3090-iq4_xs-256k-mmproj-on-the-cpu-port-8082) | IQ4_XS | Single (mmproj on CPU) | 256k (`1 x 256k`) | 1500 tok/s / 29.96 ms/rd (102.6 tok/s) | - | 21.2 GiB |
| [4090 + 3090: IQ4_XS, 2 x 512k](#4090--3090-iq4_xs-tensor-split-2-streams-x-512k-port-8080) | IQ4_XS | Tensor (`55,45`) | 1M (`2 x 512k`, `4 x 256k`) | 1977 tok/s / 21.97 ms/rd (134.3 tok/s) | 2s: 28.1-28.8 ms/rd (225-228 steady); 4s: 40.1-40.4 ms/rd (298-300 steady) | 20.1 / 19.8 GiB |
| [PRO 5000 + 4090: IQ4_XS, 2 x 512k / 4 x 512k](#pro-5000--4090-iq4_xs-tensor-split-2-streams-x-512k-port-8081) | IQ4_XS | Tensor (`58,42`) | 1M-2M (`2 x 512k`, `4 x 256k`, `4 x 512k`) | 3831 tok/s / 16.48 ms/rd (180-192 tok/s) | 2s: 19.5-19.9 ms/rd (321-339 steady); 4s: 26.0-26.4 ms/rd (446-490 steady) | 23.0 / 17.1 GiB (1M); 28.7 / 22.7 GiB (2M) |
| [4090 + 3090: Q6, layer 128k](#4090--3090-q6-layer-split-128k-port-8080) | Q6_K_XL | Layer (`38,15`) | 128k (up to 512k) | 3070 tok/s / 39.7 ms/rd (75.0 tok/s) | - | 18.5 / 16.1 GB |
| [3090 + 4090: Q6, layer 128k coding](#3090--4090-q6-layer-split-128k-for-coding-port-8080) | Q6_K_XL | Layer (`18,35`, rev) | 128k (`1 x 128k`) | 3302 tok/s / 39.8 ms/rd (77.5 tok/s) | - | 11.3 (3090) / 22.4 GiB (4090) |
| [4090 + 3090: Q6, tensor 128k](#4090--3090-q6-tensor-split-128k-port-8080) | Q6_K_XL | Tensor (`55,45`) | 128k (`1 x 128k`) | 1876 tok/s / 28.0 ms/rd | - | 18.5 / 17.7 GiB |
| [PRO 5000 + 4090: Q6, tensor 128k](#pro-5000--4090-q6-tensor-split-128k-port-8081) | Q6_K_XL | Tensor (`55,45` / `58,42`) | 128k (`1 x 128k`) | 3059-3214 tok/s / 21.5-21.8 ms/rd | - | 21.3 / 13.4 GiB |
| [PRO 5000 + 4090: Q6, tensor 4 x 512k](#pro-5000--4090-q6-tensor-split-4-streams-x-512k-port-8081) | Q6_K_XL | Tensor (`66,34`) | 2M (`4 x 512k`, `2 x 512k`, `4 x 256k`) | 23.7 ms/rd (144 tok/s) | 4s: 48.2 ms/rd (254 steady); 2s (1M): 24.4 ms/rd (280.5 steady) | 36.4 / 23.6 GiB |
| [4090 + 3090: Q6, layer 4 x 128k](#4090--3090-q6-4-streams-layer-split-port-8080) | Q6_K_XL | Layer (`35,18`) | 512k (`4 x 128k`, `2 x 256k`) | 75.6 tok/s | 4s: 129.2 tok/s steady | 20.4 / 19.6 GB |

Notes and benchmark sections:
- [Extra args for prompt cache reuse](#extra-args-for-prompt-cache-reuse)
- [PRO 5000 IQ4_XS benchmarks](#pro-5000-iq4_xs-benchmarks)
- [Q4 engine and kernel optimization (before vs after)](#q4-engine-and-kernel-optimization-before-vs-after)
- [Dual-24GB Q4 tensor split tuning and 2 x 500k benchmark](#dual-24gb-q4-tensor-split-tuning-and-2-x-500k-benchmark)
- [PRO 5000 + 4090 Q4 tuning and 1M/2M benchmarks](#pro-5000--4090-q4-tuning-and-1m2m-benchmarks)
- [Draft length at long context](#draft-length-at-long-context)
- [Engine optimization for speculative decoding](#engine-optimization-for-speculative-decoding)
- [Long-prompt comparison of the 4090 + 3090 Q6 profiles](#long-prompt-comparison-of-the-4090--3090-q6-profiles)
- [Long-prompt set with 1, 2 and 4 streams](#long-prompt-set-with-1-2-and-4-streams)
- [Reference: PRO 5000 NVFP4 benchmarks](#reference-pro-5000-nvfp4-benchmarks)

Measured 2026-12-20 on branch `opt/muse-glimmer-1.5-multi-cuda` (3c6cba0a6). Prefill speeds are for a 28k prompt unless stated otherwise.

All five `IQ4_XS` launch profiles below (`PRO 5000`, `4090`, `3090`, `4090 + 3090`, and `PRO 5000 + 4090`) are measured directly on `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf` (14,953 MiB); historical `UD-Q4_K_XL` (14,960 MiB) tuning sweeps are kept below each section for reference.

Benchmark rule from 2026-12-21: every test uses a prompt of more than 25k tokens at the default `xhigh` reasoning effort. Short and low-effort prompts do not show real work speed, so their results were removed. The three single-stream Q6 profiles on the 4090 + 3090 were measured again with a long-prompt set (see the comparison after the reversed profile). The other decode speeds in the profile headers predate this rule and need a new measurement before you compare profiles.

`--spec-draft-sampling probabilistic` matters at the default temperature 1.0 (measured on short prompts only). Unless noted, single-stream decode speeds were measured at temperature 0, where it makes no difference. Multi-stream decode totals were measured at temperature 1.0 without it.

Run from the repo root. Sampling defaults (temp 1.0, top_p 0.95, top_k 64) come from the GGUF, no flags needed. Clients should not send temperature 0: Q4 got stuck repeating a 240k prompt.

```bash
./build.sh

export CUDA_DEVICE_ORDER=PCI_BUS_ID
M=models/Muse-Glimmer-1.5-30B-GGUF
EXTRA="--cache-ram 32768 -cms 2048 -sps 0.5"
```

### Extra args for prompt cache reuse

Every launch line below ends with `$EXTRA`. These args make the server read a prompt again less often, for example when you switch between chats. Their effect is not yet measured.

- `--cache-ram 32768`: keeps up to 32 GiB of slot states in host RAM (default 8 GiB). When a chat comes back, the server loads its state instead of reading the prompt again. Two servers that run at the same time use up to 64 GiB together.
- `-cms 2048`: makes context checkpoints at least 2048 tokens apart (default 8192). The model uses sliding-window attention on 39 of 52 layers, so when a prompt changes, the server can only roll back to a checkpoint. Closer checkpoints mean fewer tokens to read again. The server does not make checkpoints after an image.
- `-sps 0.5`: a request reuses a busy slot only if at least half of its prompt matches (default 0.1). Chats that share only a long system prompt then go to a free slot and do not replace each other. With `-np 1` it has no effect.

Optional: `--cache-disk <dir>` (experimental) saves states dropped from RAM to disk and keeps them after a restart. `-lv 4` logs why each prompt is read again ("forcing full prompt re-processing", "restored context checkpoint", "removing oldest entry").

Do not use `--swa-full`: it removes the rollback limit, but needs about 39 KiB more per token (about 5 GB at 128k).

`ngram-mod` drafts by copying text from the context. Verification batches stay in `Q8_1` activations at all batch sizes, and keeping `--spec-ngram-mod-n-max 23 --spec-ngram-mod-n-min 16` avoids verifying false long matches during reasoning (on a 31k-token verbatim copy test at `xhigh`, 23/16 ran at 20.82 ms/rd / 311.1 tok/s vs 21.78 ms/rd / 267.0 tok/s at `n-max 63` and 21.93 ms/rd / 256.4 tok/s uncapped). Thinking defaults to `xhigh`: a 178 line file edit took about 9000 tokens, against 2900 with `"chat_template_kwargs": {"reasoning_effort": "low"}` in the request.

## PRO 5000: IQ4_XS, 4 streams x 512k (port 8081)

Long-prompt set (>25k tokens, `xhigh`, temp 1.0, F16 KV, Blackwell MXFP8 + `cp.async` `raw_x` prefill, lossless `HMMA.1688` Q8_1 verification): 3369 tok/s prefill (3488 first-prompt / 3335 warm) and 20.3 ms/rd (141.3 tok/s; 20.3 ms/rd / 151.6 tok/s under Q8_1 prefill) with one stream; 28.0 ms/rd (351 tok/s post-prefill effective, 419 tok/s steady 4-active, 58.45 s cold wall without `ngram-mod`) or 28.3 ms/rd (390 tok/s post-prefill effective, 439 tok/s steady 4-active, 56.10 s cold wall with the full launch line below) with four streams. Uses 47.0 GiB (`48,141 MiB`) with `-ub 512`.

```bash
CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all \
  --spec-ngram-mod-n-max 23 --spec-ngram-mod-n-min 16 \
  -sm none -ngl all -ub 512 -fa on -fit off \
  -c 2097152 -np 4 --jinja \
  --host 127.0.0.1 --port 8081 $EXTRA
```

On Blackwell (`sm_120a`), wide prefill (`n_outputs < n_tokens`) for `Q4_K`, `Q5_K`, `Q6_K`, and `IQ3_S` uses block-scaled `MXFP8` (`mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`, `e4m3 x e4m3` + `ue8m0` scales) with `cp.async` double-buffered `tile_y`, `cp.async` `raw_x` weight prefetching for `Q4_K`/`Q5_K`, and fused `IQ3_S` FFN gate+up; decode and verification (`n_outputs == n_tokens`) stay on lossless `Q8_1` (now using FP32 `x_d`, `HMMA.1688` min-term MMA, and `raw_x` prefetch; `GGML_CUDA_MMQ_PREC=q8` forces `Q8_1` for prefill too). Together, that raises `UD-IQ4_XS` 28k prefill by +34% (`2510 -> 3369 tok/s` 1-stream, `2334 -> 3135 tok/s` 4-stream full launch, cutting 4-stream cold wall from `68.81 s` to `56.10 s` and 8-stream cold wall from `105.76 s` to `79.62 s`; `llama-bench` `pp1024` rises from `2946` to `4042 tok/s` at `-ub 1024`, or `3303 tok/s` in lossless `Q8_1`). Compared to NVFP4 on the PRO 5000, `UD-IQ4_XS` matches or beats decode round time at 1 to 8 streams (`20.3` vs `20.3 ms/rd` at 1 stream, `23.1` vs `24.1 ms/rd` at 2 streams, `28.0-28.3` vs `29.7-31.1 ms/rd` at 4 streams, `46.7` vs `52.6 ms/rd` at 8 streams) and uses ~1.2 GiB less VRAM, while NVFP4 prefills ~1.2x faster (`4061` vs `3335 tok/s` warm). Optional tuned flag: add `-b 4096 -ub 1024` for +5.9% faster 4-stream cold prefill (`3306` vs `3122 tok/s`, +1.2 GiB VRAM, 56.21 s cold wall, same 28.0 ms/rd decode).

`-c` is the total, each stream gets `-c / -np` (measured 2026-12-25 on the 4-prompt >25k set, `xhigh`, temp 1.0, `ngram-mod` off, `-ub 512`, Blackwell MXFP8 + `raw_x` prefill, lossless `Q8_1` verification; add ~2.2 GiB for `--mmproj`):

- 8 x 256k: `-c 2097152 -np 8` (45.2 GiB without mmproj, 46.7 ms/rd, 437 tok/s post-prefill effective / 538 tok/s steady 8-active, 3041 tok/s cold pp, 79.6 s cold wall)
- 4 x 256k: `-c 1048576 -np 4` (31.6 GiB without mmproj, 28.0 ms/rd, 367 tok/s post-prefill effective / 417 tok/s steady 4-active, 3127 tok/s cold pp, 57.4 s cold wall)
- 2 x 1M: `-c 2097152 -np 2` (45.0 GiB without mmproj, 23.1 ms/rd, 289 tok/s post-prefill effective / 296 tok/s steady 2-active, 3190 tok/s cold pp, 32.6 s cold wall; full launch with `--mmproj` + `ngram-mod` + `$EXTRA`: 47.2 GiB, 23.5 ms/rd, 290 tok/s post-prefill effective / 290 tok/s steady, 3179 tok/s cold pp, 32.6 s cold wall)
- 1 x 1M: `-c 1048576 -np 1` (31.9 GiB without mmproj, 20.3 ms/rd, 141.3 tok/s decode, 3369 tok/s combined / 3335 tok/s warm / 3488 tok/s first-prompt prefill)

### PRO 5000 IQ4_XS benchmarks

Measured 2026-12-25 on the PRO 5000 (300 W limit, CUDA 13.3, Blackwell MXFP8 + `raw_x` prefetch prefill and lossless `HMMA.1688` Q8_1 verification; Q8_1 baseline measured on commit `2734cc93d`) using the four >25k prompts (25,370 to 31,446 tokens; `2 x 1M` uses `feature` + `bugs`; `8 x 256k` runs all four prompts with seeds 42 and 7), `xhigh`, temp 1.0, top_p 0.95, top_k 64, F16 KV, seed 42, 2048 output tokens per stream (`512` for `8 x 256k`). Every run had 0/0 graph reallocs. Post-prefill effective decode is tokens generated after the last slot finishes prefill divided by the remaining decode wall time; steady decode is the rate while all N streams decode together.

| Profile | Prefill path | Round time (all active) | Tok/rd (range) | Steady / post-pp eff decode | Cold eff pp | Cold wall | VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 x 1M (`-ub 512`, no ngram) | Q8_1 (`2734cc93d`) | 20.32 ms/rd | 3.08 (2.78-3.61) | 151.6 tok/s | 2510 tok/s | - | 31.9 GiB |
| 1 x 1M (`-ub 512`, no ngram) | MXFP8 + `raw_x` | 20.32 ms/rd | 2.87 (2.47-3.32) | 141.3 tok/s | 3369 tok/s | - | 31.9 GiB |
| 2 x 1M (`-ub 512`, no ngram) | Q8_1 (`2734cc93d`) | 23.01 ms/rd | 3.45-3.53 | 299.1 / 290.4 tok/s | 2374 tok/s | 38.54 s | 45.0 GiB |
| 2 x 1M (`-ub 512`, no ngram) | MXFP8 + `raw_x` | 23.05 ms/rd | 3.34-3.50 | 295.9 / 289.3 tok/s | 3190 tok/s | 32.59 s | 45.0 GiB |
| 2 x 1M (full launch + mmproj + ngram + `$EXTRA`, `-ub 512`) | MXFP8 + `raw_x` | 23.52 ms/rd | 3.43-3.45 | 289.5 / 290.3 tok/s | 3179 tok/s | 32.64 s | 47.2 GiB |
| 4 x 512k (`-ub 512`, no ngram) | Q8_1 (`2734cc93d`) | 27.92 ms/rd | 2.83-3.42 | 437.1 / 414.9 tok/s | 2324 tok/s | 67.17 s | 44.8 GiB |
| 4 x 512k (`-ub 512`, no ngram) | MXFP8 + `raw_x` | 27.98 ms/rd | 2.51-3.20 | 418.5 / 351.0 tok/s | 3122 tok/s | 58.45 s | 44.8 GiB |
| 4 x 512k (`-b 4096 -ub 1024`, no ngram) | MXFP8 + `raw_x` | 28.02 ms/rd | 2.42-3.61 | 434.8 / 356.9 tok/s | 3306 tok/s | 56.21 s | 46.0 GiB |
| 4 x 512k (full launch + mmproj + ngram + `$EXTRA`, `-ub 512`) | Q8_1 (`2734cc93d`) | 27.93 ms/rd | 2.51-3.41 | 427.6 / 374.6 tok/s | 2334 tok/s | 68.81 s | 47.0 GiB |
| 4 x 512k (full launch + mmproj + ngram + `$EXTRA`, `-ub 512`) | MXFP8 + `raw_x` | 28.26 ms/rd | 2.60-3.78 | 438.7 / 390.0 tok/s | 3135 tok/s | 56.10 s | 47.0 GiB |
| 4 x 256k (`-ub 512`, no ngram) | MXFP8 + `raw_x` | 27.99 ms/rd | 2.62-3.20 | 417.4 / 367.3 tok/s | 3127 tok/s | 57.38 s | 31.6 GiB |
| 8 x 256k (`-ub 512`, no ngram, 512 tok) | Q8_1 (`2734cc93d`) | 50.73 ms/rd | 2.71-4.12 | 449.8 / 369.9 tok/s | 2273 tok/s | 105.76 s | 45.1 GiB |
| 8 x 256k (`-ub 512`, no ngram, 512 tok) | MXFP8 + `raw_x` | 46.71 ms/rd | 2.83-3.84 | 537.8 / 436.9 tok/s | 3041 tok/s | 79.62 s | 45.2 GiB |

4-prompt single-stream breakdown on `1 x 1M` (`-ub 512`, `ngram-mod` off, seed 42, 2048 out, MXFP8 + `raw_x` prefill): `review` 3488 tok/s pp / 20.03 ms/rd (123.3 tok/s, 2.47 tok/rd), `feature` 3379 tok/s pp / 20.36 ms/rd (163.1 tok/s, 3.32 tok/rd), `bugs` 3329 tok/s pp / 20.44 ms/rd (136.1 tok/s, 2.78 tok/rd), `tests` 3292 tok/s pp / 20.49 ms/rd (148.8 tok/s, 3.05 tok/rd); combined 3369 tok/s pp, 141.3 tok/s decode, 2.87 tok/rd, 20.32 ms/rd mean.

Verification: `test-backend-ops` (`MUL_MAT`, `q4_K`/`q5_K`/`q6_K`/`iq3_s`/`q4_1`/`q5_1`/`iq1_s`) passed on PRO 5000 (`GGML_CUDA_MMQ_PREC=q8`), RTX 4090 (`sm_89`), and RTX 3090 (`sm_86`). Op perf (`m=4096, n=512, k=14336`): PRO 5000 `MXFP8` `Q4_K` `239.7`, `Q5_K` `224.6`, `Q6_K` `175.4`, `IQ3_S` `197.6 TFLOPS`; lossless `Q8_1` `Q4_K`/`Q5_K`: PRO 5000 `184.9`/`175.2` (+11.5%/+10.9%), RTX 4090 `206.4`/`190.5` (+11.6%/+13.3%), RTX 3090 `87.1`/`82.2 TFLOPS` (+9.9%/+9.9%). KLD on `src/llama-kv-cache.cpp` (`-c 512 -b 512 -ub 512 -fa on`, `UD-IQ4_XS`): lossless `Q8_1` MMQ PPL `2.6278` (8 chunks, vs `-ub 1` `mmvq` reference `2.6260`, mean KLD `0.000918`, 3.7x closer PPL than old FP16-scale `Q8_1` MMQ `2.6328`); Blackwell `MXFP8` (`GGML_CUDA_MMQ_PREC=fp8` vs `q8`, 32 chunks): mean KLD `0.0117`, median KLD `0.00046`, same top-1 `97.29%`.

## 4090: IQ4_XS, 256k, mmproj on the 3090 (port 8080)

Long-prompt set (>25k tokens, `xhigh`, temp 1.0, F16 KV, `ngram-mod` off, `UD-IQ4_XS`, lossless `HMMA.1688` + `raw_x` Q8_1 MMQ): 3115 tok/s prefill (+7.9% vs 2887 tok/s before INT8 MMQ tuning; `llama-bench` `pp1024` `3655 tok/s` at `-ub 1024`), 24.91 ms/rd (118.8 tok/s, 2.96 tok/rd). Uses 21.4 GiB (`21,865 MiB`) on the 4090 and 2.5 GiB (`2,531 MiB`) on the 3090.

```bash
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA1 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA0 \
  -dev CUDA0 -sm none -ngl all -ub 512 -fa on -fit off \
  -c 262144 -np 1 --jinja \
  --host 127.0.0.1 --port 8080 $EXTRA
```

## 3090: IQ4_XS, 256k, mmproj on the CPU (port 8082)

Long-prompt set (>25k tokens, `xhigh`, temp 1.0, F16 KV, `ngram-mod` off, `UD-IQ4_XS`, lossless `HMMA.1688` + `raw_x` Q8_1 MMQ): 1500 tok/s prefill (+8.3% vs 1385 tok/s before INT8 MMQ tuning; `llama-bench` `pp1024` `1790 tok/s` at `-ub 1024`), 29.96 ms/rd (102.6 tok/s, 3.07 tok/rd). Uses 21.2 GiB (`21,715 MiB`). Do not run it together with the 4090 line above, which needs 2.5 GiB of the 3090: give the 4090 this same line with `CUDA_VISIBLE_DEVICES=1` and port 8080 instead.

```bash
CUDA_VISIBLE_DEVICES=2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --no-mmproj-offload \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all \
  -sm none -ngl all -ub 512 -fa on -fit off \
  -c 262144 -np 1 --jinja \
  --host 127.0.0.1 --port 8082 $EXTRA
```

## 4090 + 3090: IQ4_XS, tensor split, 2 streams x 512k (port 8080)

Long-prompt set (>25k tokens, `xhigh`, temp 1.0, F16 KV, `UD-IQ4_XS`, lossless `HMMA.1688` + `raw_x` Q8_1 MMQ): 1977 tok/s prefill (+4.5% vs old `UD-Q4_K_XL` 1892 tok/s; `llama-bench` `pp1024` `2237 tok/s`) and 21.97 ms/rd (134.3 tok/s, 2.95 tok/rd) with one stream (`ngram-mod` off); 28.11 ms/rd (227.9 tok/s steady / 218.1 tok/s post-prefill effective, 1938 tok/s cold eff prefill, 49.21 s cold wall) with two streams (`feature` + `bugs`, `ngram-mod` off). With the full launch line below (`ngram-mod` 23/16 + `$EXTRA`), 2-stream runs at 1938 tok/s cold eff prefill, 28.76 ms/rd (224.8 tok/s steady / 214.8 tok/s post-prefill effective, 49.49 s cold wall). Peak VRAM is 20.1 GiB (`20,563 MiB`) on the 4090 and 19.8 GiB (`20,301 MiB`) on the 3090 (~4 GiB free on each GPU).

```bash
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA1 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all \
  --spec-ngram-mod-n-max 23 --spec-ngram-mod-n-min 16 \
  -ngl all -sm tensor -ts 55,45 -b 8192 -ub 1024 -fa on -fit off \
  -c 1048576 -np 2 --jinja \
  --host 127.0.0.1 --port 8080 $EXTRA
```

Placing `--mmproj` on `CUDA1` (3090) balances VRAM against the 4090's 55% weight share, and leaving DFlash2 tensor-split (no `-devd`) matches or beats `-devd CUDA0` while saving ~1.3 GiB on the 4090. Keeping `--spec-ngram-mod-n-max 23 --spec-ngram-mod-n-min 16` caps single-stream verification at 24 rows (inside `mmq-few`). Optional variants at `-c 1048576`:

- Lower VRAM (`-ub 512`): 18.7 / 18.5 GiB peak, ~8% slower prefill, same decode round time (measured on `UD-Q4_K_XL`).
- `4 x 256k` (`-np 4`): 19.8 / 19.5 GiB peak (`20,239 / 19,973 MiB`), 1931 tok/s cold eff prefill, 40.11 ms/rd (300.3 tok/s steady / 259.7 tok/s post-prefill effective), 88.92 s cold wall across all four >25k prompts (`ngram-mod` off); full launch with `ngram-mod` 23/16 + `$EXTRA`: 1934 tok/s cold eff prefill, 40.39 ms/rd (298.1 tok/s steady / 272.5 tok/s post-prefill effective), 87.35 s cold wall.
- `1 x 1M` (`-np 1`): same single-stream speed as `2 x 512k`.

### Q4 engine and kernel optimization (before vs after)

Measured 2026-12-25 on `UD-IQ4_XS` (4090 + 3090 at 300 W limits, CUDA 13.3, 3090 at PCIe x4, no P2P, lossless `HMMA.1688` + `cp.async` `raw_x` Q8_1 MMQ) using the >25k 4-prompt set (`xhigh`, temp 1.0, top_p 0.95, top_k 64, F16 KV, seed 42, 2048 output tokens per stream). Every run had 0/0 graph reallocs.

| Profile (`UD-IQ4_XS`) | Cold eff pp | Round time (all active) | Tok/rd (range) | Steady / post-pp eff decode | Cold wall | Peak VRAM (4090 / 3090) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4090 `256k` 1-stream (4-prompt seq, no ngram) | 3115 tok/s | 24.91 ms/rd | 2.96 (2.49-3.58) | 118.8 tok/s | - | 21.4 / 2.5 GiB |
| 3090 `256k` 1-stream (4-prompt seq, no ngram) | 1500 tok/s | 29.96 ms/rd | 3.07 (2.64-3.53) | 102.6 tok/s | - | - / 21.2 GiB |
| `4090 + 3090` `2 x 512k` 1-stream (4-prompt seq, no ngram) | 1977 tok/s | 21.97 ms/rd | 2.95 (2.50-3.46) | 134.3 tok/s | - | 20.1 / 19.8 GiB |
| `4090 + 3090` `2 x 512k` 2-stream (no ngram) | 1938 tok/s | 28.11 ms/rd | 3.01-3.37 | 227.9 / 218.1 tok/s | 49.21 s | 20.1 / 19.8 GiB |
| `4090 + 3090` `2 x 512k` 2-stream full launch (ngram + `$EXTRA`) | 1938 tok/s | 28.76 ms/rd | 3.00-3.52 | 224.8 / 214.8 tok/s | 49.49 s | 20.1 / 19.8 GiB |
| `4090 + 3090` `4 x 256k` 4-stream (no ngram) | 1931 tok/s | 40.11 ms/rd | 2.46-3.58 | 300.3 / 259.7 tok/s | 88.92 s | 19.8 / 19.5 GiB |
| `4090 + 3090` `4 x 256k` 4-stream full launch (ngram + `$EXTRA`) | 1934 tok/s | 40.39 ms/rd | 2.51-3.53 | 298.1 / 272.5 tok/s | 87.35 s | 19.8 / 19.5 GiB |

4-prompt single-stream breakdown on `UD-IQ4_XS` (`ngram-mod` off, seed 42, 2048 out):
- 4090 `256k`: `review` 3128 tok/s pp / 24.84 ms/rd (100.2 tok/s, 2.49 tok/rd), `feature` 3098 tok/s pp / 25.02 ms/rd (143.0 tok/s, 3.58 tok/rd), `bugs` 3120 tok/s pp / 24.91 ms/rd (119.6 tok/s, 2.98 tok/rd), `tests` 3116 tok/s pp / 24.89 ms/rd (119.7 tok/s, 2.98 tok/rd); combined 3115 tok/s pp, 118.8 tok/s decode, 2.96 tok/rd, 24.91 ms/rd.
- 3090 `256k`: `review` 1527 tok/s pp / 29.79 ms/rd (88.6 tok/s, 2.64 tok/rd), `feature` 1491 tok/s pp / 30.11 ms/rd (117.2 tok/s, 3.53 tok/rd), `bugs` 1495 tok/s pp / 30.00 ms/rd (100.9 tok/s, 3.03 tok/rd), `tests` 1493 tok/s pp / 30.00 ms/rd (107.6 tok/s, 3.23 tok/rd); combined 1500 tok/s pp, 102.6 tok/s decode, 3.07 tok/rd, 29.96 ms/rd.
- `4090 + 3090` `2 x 512k`: `review` 1983 tok/s pp / 21.84 ms/rd (114.4 tok/s, 2.50 tok/rd), `feature` 1972 tok/s pp / 22.03 ms/rd (157.0 tok/s, 3.46 tok/rd), `bugs` 1979 tok/s pp / 22.05 ms/rd (135.5 tok/s, 2.99 tok/rd), `tests` 1973 tok/s pp / 22.00 ms/rd (136.8 tok/s, 3.01 tok/rd); combined 1977 tok/s pp, 134.3 tok/s decode, 2.95 tok/rd, 21.97 ms/rd.

Historical `UD-Q4_K_XL` before-vs-after comparison measured 2026-12-24 against commit `25f4f3ab6` (same hardware and prompt set). Changes: grouped `Q4_K` `mmq-few` projections (`ncg = 1..4`) and `ncg = 2` (16-row) grouping across `Q4_K`/`Q6_K`/`Q8_0`/`NVFP4`, direct `DS4` scratch fusion up to 32 rows, an Ampere+ shared-`y` `cp.async` `Q4_K` `ncg = 4` kernel (`32` rows), multi-stream distributed GPU batched top-k for `-sm tensor`, and clearing stale scratch metadata on `allreduce.cu` chunk sub-tensors.

| Profile | Build | 1-stream / combined (pp / ms/rd / tg) | N-act decode, ms/rd | N-act steady / eff decode | Cold wall | Peak VRAM (4090 / 3090) |
| --- | --- | --- | ---: | --- | ---: | --- |
| 4090 `256k` (4-prompt, no ngram) | 25f4f3ab6 | 2869 / 24.88 ms / 129.1 | - | - | - | 21.3 / 2.5 GiB |
| 4090 `256k` (4-prompt, no ngram) | Patched | 2887 / 24.47 ms / 131.3 | - | - | - | 21.3 / 2.5 GiB |
| 3090 `256k` (4-prompt, no ngram) | 25f4f3ab6 | 1383 / 29.51 ms / 101.3 | - | - | - | - / 21.2 GiB |
| 3090 `256k` (4-prompt, no ngram) | Patched | 1385 / 28.59 ms / 104.6 | - | - | - | - / 21.2 GiB |
| `4090 + 3090` `2 x 512k` (no ngram) | 25f4f3ab6 | 1893 / 22.66 ms / 133.5 | 29.81 ms | 218.4 / 211.0 tok/s | 49.80 s | 20.1 / 19.8 GiB |
| `4090 + 3090` `2 x 512k` (no ngram) | Patched | 1892 / 21.36 ms / 141.7 | 27.05 ms | 251.1 / 241.0 tok/s | 48.15 s | 20.1 / 19.8 GiB |
| `4090 + 3090` `2 x 512k` (full launch) | 25f4f3ab6 | 1890 / 22.80 ms / 144.3 (`feature`) | 30.18 ms | 212.0 / 204.2 tok/s | 50.05 s | 20.1 / 19.8 GiB |
| `4090 + 3090` `2 x 512k` (full launch) | Patched | 1888 / 21.58 ms / 152.4 (`feature`) | 27.80 ms | 244.9 / 235.9 tok/s | 49.70 s | 20.1 / 19.8 GiB |
| `4090 + 3090` `4 x 256k` (no ngram) | 25f4f3ab6 | - | 47.37 ms | 256.9 / 209.0 tok/s | 92.52 s | 19.8 / 19.5 GiB |
| `4090 + 3090` `4 x 256k` (no ngram) | Patched | - | 37.54 ms | 319.7 / 258.8 tok/s | 85.42 s | 19.8 / 19.5 GiB |
| `4090 + 3090` `4 x 256k` (full launch) | Patched | - | 38.32 ms | 327.3 / 271.3 tok/s | 87.56 s | 19.8 / 19.5 GiB |

Patched 4-prompt single-stream breakdown on `2 x 512k` (`-ts 55,45 -ub 1024`, `ngram-mod` off, seed 42, 2048 out): `review` 1901 tok/s pp / 21.27 ms/rd (131.6 tok/s, 2.80 tok/rd), `feature` 1887 tok/s pp / 21.45 ms/rd (145.9 tok/s, 3.13 tok/rd), `bugs` 1892 tok/s pp / 21.37 ms/rd (155.4 tok/s, 3.32 tok/rd), `tests` 1891 tok/s pp / 21.33 ms/rd (136.0 tok/s, 2.90 tok/rd); combined 1892 tok/s pp, 141.7 tok/s decode, 3.04 tok/rd, 21.36 ms/rd mean.

Verification: `test-backend-ops` (`MUL_MAT`, `GROUP`, `FUSE`, `RMS_NORM`, `GLU`) passed on 4090 (`1202/1202`), 3090 (`1201/1201`), and PRO 5000 (`1579/1579`); `test-backend-allreduce` passed (`189/189`) on 4090 + 3090; single-stream 4090/3090 and 2-stream TP matched baseline greedy/seeded outputs and acceptance counts (`tok/rd`) identically, including mixed `top_k` and mixed JSON grammar + top-k fallback batches. WikiText-2 perplexity/KLD (32 chunks, `-c 512 -fa on`, F16 KV, vs baseline 4090 `-b 8` reference PPL `6.2440`): patched 4090 `-b 8` PPL `6.2440` (median KLD `0.000000`, `99.988%` same top token), patched 4090 `-b 32` (`smem_y`) PPL `6.2400` (median KLD `0.000185`, `95%` KLD `0.001884`, `99.069%` same top token; tighter than baseline 4090 `-b 32` `mul_mat_q` median KLD `0.000193`, `95%` KLD `0.002018`), and patched `4090 + 3090` TP `-b 32` PPL `6.2426` (median KLD `0.000186`, `95%` KLD `0.001951`).

### Dual-24GB Q4 tensor split tuning and 2 x 500k benchmark

Pre-patch tuning sweep measured 2026-12-24 on `UD-Q4_K_XL`, commit `07b7d6201` (4090 + 3090 at 300 W limits, 3090 at PCIe x4, no P2P) using the >25k prompts (`feature` for 1-stream, `feature` + `bugs` for 2-stream, all four prompts for 4-stream), `xhigh`, temp 1.0, top_p 0.95, top_k 64, F16 KV, seed 42, 2048 output tokens per stream. Every run had 0/0 graph reallocs and `--mmproj ... -mmdev CUDA1`.

| Config (`-c 1048576`, `-sm tensor`) | 1-stream `feature` (pp / ms/rd) | N-stream cold eff pp | N-stream cold wall | N-act decode, ms/rd | N-act steady / eff decode | Peak VRAM (4090 / 3090) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `2 x 512k` `-ts 50,50 -ub 1024` (no ngram) | 1877 / 23.36 ms | 1868 | 50.48 s | 30.64 ms | 211.3 / 204.6 tok/s | 19.6 / 20.3 GiB |
| `2 x 512k` `-ts 52,48 -ub 1024` (no ngram) | 1886 / 23.12 ms | 1879 | 51.88 s | 30.21 ms | 207.9 / 205.1 tok/s | 19.7 / 20.2 GiB |
| `2 x 512k` `-ts 55,45 -ub 512` (no ngram) | 1778 / 22.64 ms | 1767 | 53.62 s | 29.70 ms | 207.6 / 198.0 tok/s | 18.7 / 18.5 GiB |
| `2 x 512k` `-ts 55,45 -ub 1024` (no ngram) | 1900 / 22.65 ms | 1887 | 49.80 s | 29.81 ms | 218.4 / 211.0 tok/s | 20.1 / 19.8 GiB |
| `2 x 512k` `-ts 55,45 -ub 1024 -devd CUDA0` (no ngram) | 1901 / 22.89 ms | 1895 | 49.98 s | 29.70 ms | 226.2 / 216.0 tok/s | 21.3 / 18.2 GiB |
| `2 x 512k` `-ts 56,44 -ub 1024` (no ngram) | 1919 / 23.07 ms | 1910 | 51.76 s | 30.16 ms | 210.7 / 203.5 tok/s | 20.4 / 19.5 GiB |
| `2 x 512k` `-ts 58,42 -ub 1024` (no ngram) | 1937 / 23.26 ms | 1931 | 50.90 s | 29.86 ms | 215.5 / 217.5 tok/s | 20.8 / 19.1 GiB |
| `2 x 512k` `-ts 60,40 -ub 1024` (no ngram) | 1936 / 23.34 ms | 1930 | 50.95 s | 29.90 ms | 219.3 / 217.3 tok/s | 20.8 / 19.1 GiB |
| `2 x 512k` `-ts 52,48 -ub 2048` (no ngram) | 1856 / 23.29 ms | 1851 | 51.75 s | 30.70 ms | 202.6 / 191.9 tok/s | 22.5 / 22.9 GiB |
| `2 x 512k` full launch (`-ts 55,45 -ub 1024` + ngram + `$EXTRA`) | 1890 / 22.80 ms | 1884 | 50.05 s | 30.18 ms | 212.0 / 204.2 tok/s | 20.1 / 19.8 GiB |
| `4 x 256k` `-ts 55,45 -ub 1024` (no ngram) | - | 1881 | 92.52 s | 47.37 ms | 256.9 / 209.0 tok/s | 19.8 / 19.5 GiB |

Full `2 x 500k` context stress test on the full launch line above (measured on commit `07b7d6201` with two distinct ~500k-token C++/CUDA source prompts from this repo filled into both slots simultaneously: `499,590` and `499,972` tokens live in KV cache, `xhigh`, temp 1.0, seed 42, 512 output tokens per decode pass):

- Prefill 0 -> 500k: 977.3 tok/s (511.1 s for 499,445 tokens) on slot 0 and 975.6 tok/s (512.3 s for 499,827 tokens) on slot 1 while slot 0 kept its 500k KV cache.
- 1-stream decode at 500k depth: 31.97 ms/rd (114.8 tok/s, 3.67 tok/rd).
- 2-stream concurrent decode at 500k depth (~1.00M active KV tokens): 47.87 ms/rd (2-active, 156.5 tok/s steady `tg_3s` / 115.9 tok/s effective; 88.8 and 63.3 tok/s per stream).
- Peak VRAM stayed flat at 20.0 GiB on the 4090 (`20,527 MiB`) and 19.8 GiB on the 3090 (`20,257 MiB`) with 0/0 graph reallocs.

## PRO 5000 + 4090: IQ4_XS, tensor split, 2 streams x 512k (port 8081)

Long-prompt set (>25k tokens, `xhigh`, temp 1.0, F16 KV, `UD-IQ4_XS`, MXFP8 + `raw_x` prefill on PRO 5000 + lossless `HMMA.1688` + `raw_x` Q8_1 on 4090, Q8_1 verification on both): 3831 tok/s prefill (+8.5% vs 3531 tok/s under Q8_1 prefill on both GPUs, +16.2% vs old `UD-Q4_K_XL` 3298 tok/s) and 16.48 ms/rd (179.7 tok/s, 2.96 tok/rd; 16.48 ms/rd / 191.7 tok/s under Q8_1 prefill) with one stream; 19.47 ms/rd (321.4 tok/s steady / 307.9 tok/s post-prefill effective, 3789 tok/s cold eff prefill, 28.35 s cold wall) with two streams (`feature` + `bugs`, `ngram-mod` off). With the full launch line below (`ngram-mod` 23/16 + `$EXTRA`), 2-stream runs at 3787 tok/s cold eff prefill, 19.85 ms/rd (339.3 tok/s steady / 330.0 tok/s post-prefill effective, 27.81 s cold wall). Peak VRAM is 23.0 GiB (`23,569 MiB`) on the PRO 5000 and 17.1 GiB (`17,459 MiB`) on the 4090 (~6.5 GiB free on the 4090).

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA0 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all \
  --spec-ngram-mod-n-max 23 --spec-ngram-mod-n-min 16 \
  -ngl all -sm tensor -ts 58,42 -b 8192 -ub 1024 -fa on -fit off \
  -c 1048576 -np 2 --jinja \
  --host 127.0.0.1 --port 8081 $EXTRA
```

In tensor-split mode, `CUDA0` (PRO 5000, `sm_120a`) automatically uses block-scaled `MXFP8` + `raw_x` prefetch during wide prefill (`n_outputs < n_tokens`) while `CUDA1` (4090, `sm_89`) runs lossless `HMMA.1688` + `raw_x` `Q8_1`, and both GPUs stay on `Q8_1` during decode and verification (`GGML_CUDA_MMQ_PREC=q8` forces `Q8_1` prefill on both). Placing `--mmproj` on `CUDA0` (PRO 5000) keeps 4090 VRAM low, and leaving DFlash2 tensor-split (no `-devd`) beats `-devd CUDA0` at both 1 and 2 streams. Optional variants:

- `4 x 256k` (`-c 1048576 -np 4`): 22.7 / 16.7 GiB peak (`23,245 / 17,109 MiB`), 3762 tok/s cold eff prefill, 26.24 ms/rd (458.5 tok/s steady / 404.5 tok/s post-prefill effective), 49.33 s cold wall across all four >25k prompts (`ngram-mod` off); full launch with `ngram-mod` 23/16 + `$EXTRA`: 3774 tok/s cold eff prefill, 26.33 ms/rd (454.1 tok/s steady / 394.6 tok/s post-prefill effective), 50.09 s cold wall.
- `4 x 512k` (`-c 2097152 -np 4 --spec-draft-n-ubatch 64`): fits with the same `-ts 58,42 -ub 1024` split and tensor-split draft at 28.7 / 22.7 GiB peak (`29,353 / 23,253 MiB`, ~850 MiB free on 4090), 3681 tok/s cold eff prefill, 26.02 ms/rd (490.3 tok/s steady / 457.5 tok/s post-prefill effective), 47.89 s cold wall (`ngram-mod` off); full launch (`ngram-mod` 23/16 + `$EXTRA`): 3693 tok/s cold eff prefill, 26.37 ms/rd (446.4 tok/s steady / 401.4 tok/s post-prefill effective), 50.38 s cold wall, 28.7 / 22.7 GiB peak (`29,353 / 23,253 MiB`). For extra 4090 headroom at `4 x 512k`, add `-devd CUDA0` or use `-ub 512` (see historical `UD-Q4_K_XL` sweep below).
- Faster prefill (`-ts 55,45`): `llama-bench` `pp1024` rises from `4416` to `4488 tok/s` (+1.6%, vs `3886 tok/s` original `Q8_1`), at ~0.5-1.5 ms/rd slower decode and +0.8 GiB on the 4090.
- Lower VRAM (`-ub 512`): ~1.3 GiB lower VRAM per GPU at 1M, ~8% slower prefill, same decode round time (measured on `UD-Q4_K_XL`).

### PRO 5000 + 4090 Q4 tuning and 1M/2M benchmarks

Measured 2026-12-25 on `UD-IQ4_XS` (PRO 5000 + 4090 at 300 W limits, CUDA 13.3, `-sm tensor -ts 58,42 -b 8192 -ub 1024`, `--mmproj ... -mmdev CUDA0`, `MXFP8` + `raw_x` on PRO 5000 and lossless `HMMA.1688` + `raw_x` `Q8_1` on 4090) using the >25k 4-prompt set (all four prompts sequentially for 1-stream, `feature` + `bugs` for 2-stream, all four concurrently for 4-stream), `xhigh`, temp 1.0, top_p 0.95, top_k 64, F16 KV, seed 42, 2048 output tokens per stream. Every run had 0/0 graph reallocs.

| Config (`UD-IQ4_XS`, `-sm tensor -ts 58,42`) | Prefill path (PRO 5000 / 4090) | Round time (all active) | Tok/rd (range) | Steady / post-pp eff decode | Cold eff pp | Cold wall | Peak VRAM (PRO 5000 / 4090) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `2 x 512k` 1-stream (4-prompt seq, no ngram) | Q8_1 / Q8_1 | 16.48 ms/rd | 3.16 (2.81-3.48) | 191.7 tok/s | 3531 tok/s | - | 23.0 / 17.1 GiB |
| `2 x 512k` 1-stream (4-prompt seq, no ngram) | MXFP8 / Q8_1 | 16.48 ms/rd | 2.96 (2.47-3.42) | 179.7 tok/s | 3831 tok/s | - | 23.0 / 17.1 GiB |
| `2 x 512k` 2-stream (no ngram) | MXFP8 / Q8_1 | 19.47 ms/rd | 3.15-3.17 | 321.4 / 307.9 tok/s | 3789 tok/s | 28.35 s | 23.0 / 17.0 GiB |
| `2 x 512k` 2-stream full launch (ngram + `$EXTRA`) | MXFP8 / Q8_1 | 19.85 ms/rd | 3.38-3.46 | 339.3 / 330.0 tok/s | 3787 tok/s | 27.81 s | 23.0 / 17.1 GiB |
| `4 x 256k` 4-stream (no ngram) | MXFP8 / Q8_1 | 26.24 ms/rd | 2.52-3.58 | 458.5 / 404.5 tok/s | 3762 tok/s | 49.33 s | 22.7 / 16.7 GiB |
| `4 x 256k` 4-stream full launch (ngram + `$EXTRA`) | MXFP8 / Q8_1 | 26.33 ms/rd | 2.41-3.53 | 454.1 / 394.6 tok/s | 3774 tok/s | 50.09 s | 22.7 / 16.7 GiB |
| `4 x 512k` 4-stream (`--spec-draft-n-ubatch 64`, no ngram) | MXFP8 / Q8_1 | 26.02 ms/rd | 2.90-3.68 | 490.3 / 457.5 tok/s | 3681 tok/s | 47.89 s | 28.7 / 22.7 GiB |
| `4 x 512k` 4-stream full launch (`--spec-draft-n-ubatch 64` + ngram + `$EXTRA`) | MXFP8 / Q8_1 | 26.37 ms/rd | 2.48-3.37 | 446.4 / 401.4 tok/s | 3693 tok/s | 50.38 s | 28.7 / 22.7 GiB |

4-prompt single-stream breakdown on `UD-IQ4_XS` (`2 x 512k`, `-ts 58,42 -ub 1024`, `ngram-mod` off, seed 42, 2048 out):
- `MXFP8 / Q8_1`: `review` 3835 tok/s pp / 16.48 ms/rd (150.1 tok/s, 2.47 tok/rd), `feature` 3833 tok/s pp / 16.49 ms/rd (207.4 tok/s, 3.42 tok/rd), `bugs` 3840 tok/s pp / 16.56 ms/rd (204.1 tok/s, 3.38 tok/rd), `tests` 3813 tok/s pp / 16.39 ms/rd (170.1 tok/s, 2.79 tok/rd); combined 3831 tok/s pp, 179.7 tok/s decode, 2.96 tok/rd, 16.48 ms/rd mean.
- `Q8_1 / Q8_1`: `review` 3560 tok/s pp / 16.44 ms/rd (170.9 tok/s, 2.81 tok/rd), `feature` 3539 tok/s pp / 16.55 ms/rd (210.3 tok/s, 3.48 tok/rd), `bugs` 3522 tok/s pp / 16.50 ms/rd (194.6 tok/s, 3.21 tok/rd), `tests` 3504 tok/s pp / 16.44 ms/rd (195.1 tok/s, 3.21 tok/rd); combined 3531 tok/s pp, 191.7 tok/s decode, 3.16 tok/rd, 16.48 ms/rd mean.

`llama-bench` TP `pp1024` (`-b 8192 -ub 1024`, `UD-IQ4_XS`): original `Q8_1 / Q8_1` (`-ts 58,42`) `3886 tok/s`; `MXFP8 + raw_x / Q8_1 + HMMA + raw_x`: `-ts 58,42` `4416 tok/s` (+13.6%), `-ts 55,45` `4488 tok/s` (+15.5%).

Logit parity (`llama-perplexity`, `src/llama-kv-cache.cpp`, 32 chunks, `-c 512 -b 512 -ub 512 -fa on`, `UD-IQ4_XS`, `-sm tensor -ts 58,42` MXFP8/Q8_1 vs single-GPU PRO 5000 Q8_1 baseline PPL 2.3092): Mean KLD `0.00744`, Median KLD `0.000289`, 95% KLD `0.0365`, RMS delta-p `3.26%`, Same top-1 `97.62%` (tighter than single-GPU PRO 5000 MXFP8 at `0.0117` mean KLD / `97.29%` top-1 because the 4090 half runs in `Q8_1`).

Historical split/batch/draft-placement sweep measured 2026-12-24 on `UD-Q4_K_XL`, commit `6a85065aa` (same hardware and prompt set; `UD-IQ4_XS` decode round time is ~0.4-1.5 ms/rd slower than `UD-Q4_K_XL` due to `Q5_K` attention weights, while `MXFP8` + lossless INT8 MMQ raises `UD-IQ4_XS` 1-stream prefill +16.2% above `UD-Q4_K_XL`):

| Config (`-sm tensor`) | 1-stream `feature` (pp / ms/rd) | N-stream cold eff pp | N-stream cold wall | N-act decode, ms/rd | N-act steady / eff decode | Peak VRAM (PRO 5000 / 4090) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `2 x 512k` `-ts 55,45 -ub 1024` (no ngram) | 3527 / 16.54 ms | 3494 | 29.55 s | 19.77 ms | 319.1 / 299.7 tok/s | 22.3 / 17.8 GiB |
| `2 x 512k` `-ts 58,42 -ub 1024` (no ngram) | 3375 / 16.06 ms | 3303 | 30.94 s | 19.09 ms | 358.5 / 348.6 tok/s | 23.0 / 17.0 GiB |
| `2 x 512k` `-ts 60,40 -ub 1024` (no ngram) | 3325 / 16.10 ms | 3282 | 31.01 s | 19.11 ms | 357.1 / 348.3 tok/s | 23.0 / 17.0 GiB |
| `2 x 512k` `-ts 58,42 -ub 1024 -devd CUDA0` (no ngram) | 3349 / 16.33 ms | 3316 | 31.19 s | 19.45 ms | 348.3 / 328.1 tok/s | 24.1 / 15.5 GiB |
| `2 x 512k` `-ts 58,42 -ub 512` (no ngram) | 3113 / 16.09 ms | 3082 | 32.14 s | 18.93 ms | 362.3 / 354.9 tok/s | 21.7 / 15.7 GiB |
| `2 x 512k` full launch (`-ts 58,42 -ub 1024` + ngram + `$EXTRA`) | 3333 / 16.12 ms | 3301 | 30.97 s | 19.63 ms | 338.2 / 312.6 tok/s | 23.0 / 17.0 GiB |
| `4 x 256k` `-ts 55,45 -ub 1024` (no ngram) | - | 3399 | 52.56 s | 26.24 ms | 470.5 / 381.6 tok/s | 22.0 / 17.4 GiB |
| `4 x 256k` `-ts 58,42 -ub 1024` (no ngram) | - | 3278 | 52.80 s | 24.69 ms | 503.6 / 403.7 tok/s | 22.7 / 16.7 GiB |
| `4 x 256k` full launch (`-ts 58,42 -ub 1024` + ngram + `$EXTRA`) | - | 3273 | 52.73 s | 26.21 ms | 480.2 / 376.0 tok/s | 22.7 / 16.7 GiB |
| `4 x 512k` `-ts 58,42 -ub 1024 --spec-draft-n-ubatch 64` (no ngram) | - | 3302 | 52.95 s | 24.68 ms | 534.2 / 413.2 tok/s | 28.7 / 22.7 GiB |
| `4 x 512k` `-ts 58,42 -ub 1024 -devd CUDA0 --spec-draft-n-ubatch 64` (no ngram) | - | 3250 | 51.87 s | 24.93 ms | 485.5 / 372.0 tok/s | 29.6 / 21.4 GiB |
| `4 x 512k` `-ts 58,42 -ub 512` (no ngram) | - | 3079 | 53.65 s | 24.67 ms | 521.0 / 406.6 tok/s | 28.3 / 22.3 GiB |
| `4 x 512k` full launch (`-ts 58,42 -ub 1024 --spec-draft-n-ubatch 64` + ngram + `$EXTRA`) | - | 3243 | 51.92 s | 25.40 ms | 477.6 / 392.2 tok/s | 28.7 / 22.7 GiB |

4-prompt single-stream breakdown on `2 x 512k` (`-ts 58,42 -ub 1024`, `ngram-mod` off, seed 42, 2048 out): `review` 3296 tok/s pp / 15.96 ms/rd (172.3 tok/s, 2.75 tok/rd), `feature` 3293 tok/s pp / 16.11 ms/rd (206.1 tok/s, 3.32 tok/rd), `bugs` 3301 tok/s pp / 16.01 ms/rd (173.7 tok/s, 2.78 tok/rd), `tests` 3304 tok/s pp / 16.00 ms/rd (186.2 tok/s, 2.98 tok/rd); combined 3298 tok/s pp, 183.6 tok/s decode, 2.96 tok/rd, 16.02 ms/rd mean.

## 4090 + 3090: Q6, layer split, 128k (port 8080)

Long-prompt set: prefill 3070 tok/s, decode 75.0 tok/s. Uses 18.5 GB and 16.1 GB.

```bash
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA1 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA1 \
  -ngl all -sm layer -ts 38,15 -b 8192 -ub 512 -fa on -fit off \
  -c 131072 -np 1 --jinja \
  --host 127.0.0.1 --port 8080 $EXTRA
```

For 512k use `-c 524288`. It fits, but the 4090 is nearly full: 23,457 MiB of 24,564, and 19,277 MiB on the 3090, including the vision projector and after a 419k prompt. At temperature 1.0 with the batched top-k patch, a 25k prompt gave prefill 3080 tok/s and decode 64 tok/s. A 419k prompt gave prefill 1872 tok/s and decode 52 tok/s (single runs).

### Draft length at long context

Measured 2026-12-21 with the long-prompt set (see the long-prompt comparison below): 8 requests of 25k to 31k tokens, `xhigh`, 2048 output tokens, temperature 1.0. Each profile used its launch line with only the draft settings changed. Adaptive means `LLAMA_DFLASH_ADAPTIVE=1` and `--spec-draft-n-max 15` from commit 2875dc73a, which switched between 7 and 15 draft tokens. It was reverted after these results. Decode is in tok/s, combined over the 8 requests. Prefill did not change (about 3060 tok/s on 38,15 and 3300 on 18,35).

| Profile | Drafts | Decode | Time per request | Tokens per round | Time per round |
| --- | --- | ---: | ---: | ---: | ---: |
| Layer split 38,15 | Fixed 7 | 75.0 | 36.4 s | 3.04 | 39.7 ms |
| Layer split 38,15 | Fixed 15 | 76.7 | 35.8 s | 3.38 | 43.3 ms |
| Layer split 38,15 | Adaptive | 74.3 | 36.6 s | 3.12 | 41.2 ms |
| Reversed 18,35 | Fixed 7 | 77.5 | 34.8 s | 3.11 | 39.8 ms |
| Reversed 18,35 | Fixed 15 | 70.8 | 37.4 s | 3.08 | 42.7 ms |
| Reversed 18,35 | Adaptive | 79.6 | 34.2 s | 3.33 | 41.4 ms |

At long context the draft length changes decode by only a few percent, and no setting wins on both profiles. Longer drafts make each round 2 to 4 ms slower, and the target accepts few more tokens. Reversed with adaptive drafts was the fastest run, 2.7% ahead of reversed with fixed 7, but a different answer can move decode by several percent, so this lead is not certain. The launch lines keep fixed 7 draft tokens. Changing draft lengths changes the random draws and can change the answer at a fixed seed.

### Engine optimization for speculative decoding

The batched top-k patch (commit 633415297) speeds up the original 38,15 profile after rebuilding llama-server. The launch line above works as written. For eligible single-stream, layer-split speculative completions, the engine selects the top-k logits and token IDs on the output GPU in one batch. The CPU still performs the original sampling and rejection sampling. Requests with logprobs, grammar, reasoning control, or active filters ahead of top-k use the existing path.

Measured against the stock 3c6cba0a6 build on the 4090 + 3090 (CUDA, 300 W limits). All rates are in tok/s, using the long prompt below, temperature 1.0, default sampler settings and the original launch line.

| Workload | Stock | Patched | Change |
| --- | ---: | ---: | ---: |
| 25,372-token prompt, prefill | 3063.8 | 3091.9 | +0.9% |
| Same long prompt, decode | 63.53 | 65.18 | +2.6% |

Text and draft acceptance counts matched between the paired runs. Equal logits can have a different tie order on the GPU. The 25k prompt had zero graph reallocations, and GPU memory at the end of the run was about 18.5 GB and 16.1 GB.

With `--spec-type draft-dflash` only, the old and new paths gave identical text in six paired short requests. With `ngram-mod` on, repeated requests to one server gave different text at the same seed, even on the old path. The likely cause is n-gram state kept between requests. Turn `ngram-mod` off to compare text.

The patch accepts `top_k` up to 128.

## 3090 + 4090: Q6, layer split, 128k for coding (port 8080)

This reverses the visible device order. CUDA0 is the 3090 with the first 18 layers and the vision projector. CUDA1 is the 4090 with the remaining layers, output projection and Q8 draft. Keep `CUDA_DEVICE_ORDER=PCI_BUS_ID` from the setup above.

```bash
CUDA_VISIBLE_DEVICES=2,1 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA0 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA1 \
  --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 96 \
  -ngl all -sm layer -ts 18,35 -b 8192 -ub 512 -fa on -fit off --backend-sampling \
  -c 131072 -np 1 --jinja \
  --host 127.0.0.1 --port 8080 $EXTRA
```

Measured 22,987 MiB on the 4090 and 11,583 MiB on the 3090. Use the original split above for larger contexts. The n-gram settings let the server copy shorter matches and propose up to 96 tokens at once. `--backend-sampling` is experimental. The same seed can produce different answers across profiles.

### Long-prompt comparison of the 4090 + 3090 Q6 profiles

Measured 2026-12-21. Each profile ran the launch line from this file (tensor split from the section below) with the four prompts in the details block, two seeds each, `xhigh` reasoning, 2048 output tokens and temperature 1.0. Prompts were 25,371 to 31,446 tokens. Prefill and decode are combined over the 8 requests. The time is the average for one request, prefill plus decode.

| Profile | Prefill, tok/s | Decode, tok/s | Decode range | Time per request | Tokens per round | Time per round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer split 38,15 | 3070 | 75.0 | 61.9 - 88.5 | 36.4 s | 3.04 | 39.7 ms |
| Reversed layer split 18,35 | 3302 | 77.5 | 66.1 - 84.5 | 34.8 s | 3.11 | 39.8 ms |
| Tensor split | 1196 | 82.2 | 68.3 - 95.1 | 48.2 s | 3.11 | 37.5 ms |

The reversed layer split is the fastest end to end. Tensor split decodes about 6% faster than it, but its prefill takes about 23 s instead of 8 s, so it only wins when an answer is longer than about 20,000 tokens after a 28k prompt. Draft acceptance on these prompts (about 3.1 tokens per round) is much lower than on the short prompts measured before (4.6 to 5.9). Decode depends more on the prompt than on the profile: the review prompt was the slowest and the feature prompt the fastest on every profile.

<details>
<summary>Reproduce the long-prompt comparison</summary>

Warm up each server with "Explain what a stack is." and `max_tokens: 56`. Send each prompt in a separate request to `/v1/chat/completions` with one user message, `cache_prompt: false`, `max_tokens: 2048` and seeds 42 and 7. Do not set `reasoning_effort`, so the default `xhigh` applies. Restart the server between profiles, because `ngram-mod` keeps state between requests. Combined prefill is the sum of `prompt_n` over the sum of `prompt_ms / 1000`. Combined decode is the sum of `predicted_n - 1` over the sum of `predicted_ms / 1000`. Tokens per round is the `mean len` that the server logs after each request.

Each prompt is an instruction followed by a source file from c29861af8, cut at the last full line within the byte limit:

1. Review (25,371 tokens): "Summarize the following C++ code in detail and recommend five changes. " followed by the first 100000 bytes of `common/speculative.cpp`.
2. Feature (31,446 tokens): "Add a function to this KV cache that reports, for each sequence id, how many cells it uses and the min and max position it holds. Write the complete implementation, the header changes and a short usage example." and a blank line, followed by all of `src/llama-kv-cache.cpp`.
3. Bugs (27,754 tokens): "Find the three most likely bugs or race conditions in the following code. For each one, explain the failure and give a corrected code snippet." and a blank line, followed by the first 110000 bytes of `ggml/src/ggml-backend-meta.cpp`.
4. Tests (26,941 tokens): "Write unit tests that cover the batch splitting and output buffer logic in the following code. Provide complete, compilable code." and a blank line, followed by the first 105000 bytes of `src/llama-context.cpp`.

</details>

## 4090 + 3090: Q6, tensor split, 128k (port 8080)

Both GPUs hold half of every weight matrix and run at the same time, so decode is faster at long context. Prefill is much slower than layer split because the GPUs exchange data over PCIe through host memory twice per layer. The 3090 runs at PCIe x4 and the GPUs have no P2P. Uses 17.9 GB and 16.2 GB.

```bash
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA1 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA0 \
  -ngl all -sm tensor -b 8192 -ub 512 -fa on -fit off \
  -c 131072 -np 1 --jinja \
  --host 127.0.0.1 --port 8080 $EXTRA
```

Long-prompt set (baseline 2026-12-21): prefill 1196 tok/s, decode 82.2 tok/s, 37.5 ms per round (see the comparison above).

After the tensor-parallel optimization patches (commit ce768f1f7, measured 2026-12-23 on the feature prompt, 31k tokens, `xhigh`, temperature 1.0, without `ngram-mod`): prefill 1762 tok/s and 28.5 ms per round with even split `-ub 512 -devd CUDA0` (18.1 / 16.1 GiB), or 1876 tok/s and 28.0 ms per round with `-ts 55,45 -ub 1024` and tensor-split draft (no `-devd`, 18.5 / 17.7 GiB). See [MUSE_TENSOR_PARALLEL_OPT.md](MUSE_TENSOR_PARALLEL_OPT.md).

## PRO 5000 + 4090: Q6, tensor split, 128k (port 8081)

Prefill 3059-3214 tok/s (4-prompt mean), decode 21.5-21.8 ms per round (144-172 tok/s on `feature`), matching or beating NVFP4 on the PRO 5000 alone (21.6 ms per round). Uses 21.3 GiB on the PRO 5000 and 13.4 GiB on the 4090 with `-devd CUDA0` (21.1 / 15.9 GiB with tensor-split draft and `-ub 1024`, or 22.3 / 14.8 GiB at `-ts 58,42 -ub 1024`).

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA0 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA0 \
  -ngl all -sm tensor -ts 55,45 -b 8192 -ub 512 -fa on -fit off \
  -c 131072 -np 1 --jinja \
  --host 127.0.0.1 --port 8081 $EXTRA
```

Optional tuned flags:
- Higher prefill + faster decode round: use `-ub 1024` and omit `-devd CUDA0` (tensor-split DFlash).
- Fastest decode round (`21.5 ms/rd`): also change `-ts 55,45` to `-ts 58,42`.
- Strict FP32 AllReduce wire (no BF16 rounding): set `GGML_CUDA_AR_BF16_THRESHOLD=0`.

See [MUSE_TENSOR_PARALLEL_OPT.md](MUSE_TENSOR_PARALLEL_OPT.md) for the full single-stream and 4-prompt comparison tables, WikiText-2 PPL/KLD checks, environment knobs, and patch details.

## PRO 5000 + 4090: Q6, tensor split, 4 streams x 512k (port 8081)

Decode 144 tok/s (23.7 ms per round) with one stream, 254 tok/s steady total (48.2 ms per round) with four, 77.5 s cold wall for four >25k prompts + 8192 output tokens (73.5 s with `-ts 70,30 -ub 1024`). Uses 36.4 GiB on the PRO 5000 and 23.6 GiB on the 4090.

Because `n_head_kv = 2`, tensor split divides the ~26.7 GiB F16 KV cache 50/50 (~13.4 GiB per GPU) regardless of `-ts`, which caps the 4090 weight share at 30-34%. `--spec-draft-n-ubatch 64` stops the DFlash draft context from reserving a full-ubatch META compute buffer on the 4090 via the shared `lm_head`. Use `-ts 68,32 -ub 512` (36.6 / 22.9 GiB loaded) for extra 4090 headroom, or `-ts 70,30 -ub 1024` (37.8 / 23.9 GiB peak) for faster cold prefill. Full 6-config comparison against single PRO 5000, NCCL, and layer split is in [MUSE_TENSOR_PARALLEL_OPT.md](MUSE_TENSOR_PARALLEL_OPT.md).

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA0 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA0 \
  --spec-draft-n-ubatch 64 \
  -ngl all -sm tensor -ts 66,34 -b 8192 -ub 512 -fa on -fit off \
  -c 2097152 -np 4 --jinja \
  --host 127.0.0.1 --port 8081 $EXTRA
```

1M-context variants (omit `-devd CUDA0` and `--spec-draft-n-ubatch 64`, raise `-ub 1024`):

- `2 x 512k`: `-c 1048576 -np 2 -ts 58,42 -ub 1024` (28.3 / 20.9 GiB peak; 1-stream `feature` 21.4 ms/rd, 3219 tok/s pp; 2-stream 24.4 ms/rd, 280.5 tok/s steady / 262.6 tok/s effective, 134-142 tok/s per stream, down from 31.7 ms/rd / 204 tok/s before `ncg = 2` grouping and multi-stream TP top-k). Stays inside 16-row `mmq-few`.
- `4 x 256k`: `-c 1048576 -np 4 -ts 55,45 -ub 1024` (27.5 / 22.3 GiB peak; 1-stream 22.2 ms/rd, 3221 tok/s pp; 4-stream 50.8 ms/rd, 253 tok/s steady, 3311 tok/s cold pp, 69.8 s cold wall; or `-ts 58,42` for 28.7 / 21.1 GiB and 21.9 / 49.1 ms/rd).

## 4090 + 3090: Q6, 4 streams, layer split (port 8080)

4 x 128k. Uses 20.4 GB and 19.6 GB. Same line for 2 x 256k with `-np 2` (20.8 GB and 19.9 GB).

```bash
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA1 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA1 \
  -ngl all -sm layer -ts 35,18 -b 8192 -ub 512 -fa on -fit off \
  -c 524288 -np 4 --jinja \
  --host 127.0.0.1 --port 8080 $EXTRA
```

4 x 256k: use `-c 1048576 -ts 31,22` and replace `-mmdev CUDA1` with `--no-mmproj-offload`. Uses 22.4 GB and 23.0 GB, images are slower on the CPU.

### Long-prompt set with 1, 2 and 4 streams

Measured 2026-12-21 with the launch line above and only `-np` changed, at temperature 1.0. The 8 requests of the long-prompt set (see the details block above) went through N parallel clients, so N slots were busy until the queue was empty. Overall is all generated tokens over the wall time for the 8 requests, prefill included. Steady decode is the total decode rate while all N streams decoded and no prompt was read. SM is the `nvidia-smi dmon` SM activity in that time, sampled every second.

| Streams | Wall time | Overall, tok/s | Steady decode, tok/s | Decode per stream | SM 4090 | SM 3090 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `-np 1` | 286.8 s | 57.1 | 75.6 | 75.6 | 52% | 48% |
| `-np 2` | 214.1 s | 76.5 | 97.8 | 48.9 | 43% | 58% |
| `-np 4` | 170.9 s | 95.9 | 129.2 | 32.3 | 36% | 62% |

Four streams give 1.7x the decode rate of one stream, but each stream decodes at less than half the speed. Neither GPU is fully used in decode, at any stream count. Layer split runs the 4090 layers and then the 3090 layers, and the two only overlap when a batch is cut into more than one micro-batch. A decode batch of N x (1 + 7 draft tokens) is far below `-ub 512`, so the GPUs take turns. The 3090 becomes the slower half as the batch grows. While a prompt is read alone, both GPUs show 80% to 88%. Draft acceptance stayed at about 3.1 tokens per round. Use more streams for several clients at the same time, not to make one chat faster.

Not tested: several instances running at the same time.

## Reference: PRO 5000 NVFP4 benchmarks

Superseded as a daily launch profile by `PRO 5000: IQ4_XS` (which uses 1.2 GiB less VRAM, matches or beats decode at 1-8 streams, and runs natively on all GPUs; NVFP4 keeps a ~1.2x prefill edge on single PRO 5000 at 4061 tok/s warm / 4253 tok/s first-prompt). To run NVFP4 on the PRO 5000, use the `PRO 5000: IQ4_XS` launch line with `-m $M/Muse-Glimmer-1.5-30B-NVFP4.gguf`.

Measured 2026-12-24 on the PRO 5000 (300 W limit, CUDA 13.3) against commit `7b1434673` using the four >25k prompts (25,370 to 31,446 tokens; `2 x 1M` uses `feature` + `bugs`), `xhigh`, temp 1.0, top_p 0.95, top_k 64, F16 KV, seed 42, 2048 output tokens per stream (`512` for 8x256k). Every run had 0/0 graph reallocs. Baseline `4 x 512k` and `8 x 256k` fell back to Q4 FFN activations above 24 rows; patched runs use full Q8 verification at all stream counts while running faster. See [MUSE_NVFP4_OPT.md](MUSE_NVFP4_OPT.md) for patch details, logit parity, and WikiText-2 perplexity/KLD checks.

| Profile | Build | Round time (all active) | Tok/rd (range) | Steady / eff decode | Cold wall | VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 x 1M (`-ub 512`, no ngram) | 7b1434673 | 20.60 ms/rd | 3.08 (2.49-3.53) | 149.6 tok/s | - | 32.6 GiB |
| 1 x 1M (`-ub 512`, no ngram) | Patched | 20.34 ms/rd | 3.05 (2.49-3.43) | 150.0 tok/s | - | 32.6 GiB |
| 1 x 1M (`-b 4096 -ub 1024`, no ngram) | Patched | 20.54 ms/rd | 2.91 (2.48-3.43) | 141.8 tok/s | - | 34.2 GiB |
| 2 x 1M (`-ub 512`, no ngram) | Patched (full Q8) | 24.12 ms/rd | 2.92-3.31 | 259.0 / 244.8 tok/s | 30.12 s | 46.0 GiB |
| 2 x 1M (`-b 4096 -ub 1024`, no ngram) | Patched (full Q8) | 24.24 ms/rd | 3.31-3.32 | 280.5 / 270.6 tok/s | 28.23 s | 47.7 GiB |
| 2 x 1M (full launch + mmproj + ngram + `$EXTRA`, `-ub 512`) | Patched (full Q8) | 25.00 ms/rd | 3.56-3.58 | 292.6 / 282.6 tok/s | 31.14 s | 48.3 GiB |
| 4 x 512k (`-ub 512`, no ngram) | 7b1434673 (Q4 FFN) | 42.35 ms/rd | 3.04-3.83 | ~320 / 301.4 tok/s | 58.24 s | 45.8 GiB |
| 4 x 512k (`-ub 512`, no ngram) | Patched (full Q8) | 29.67 ms/rd | 2.96-4.19 | 453.1 / 377.3 tok/s | 50.80 s | 45.9 GiB |
| 4 x 512k (`-b 4096 -ub 1024`, no ngram) | Patched (full Q8) | 29.84 ms/rd | 2.46-3.51 | 401.1 / 346.0 tok/s | 49.28 s | 47.0 GiB |
| 4 x 512k (full launch + mmproj + ngram + `$EXTRA`, `-ub 1024`) | Patched (full Q8) | 31.07 ms/rd | 2.62-3.56 | 401.2 / 352.8 tok/s | 50.62 s | 49.3 GiB |
| 4 x 256k (`-ub 512`, no ngram) | Patched (full Q8) | 29.38 ms/rd | 2.96-4.19 | 483.7 / 380.4 tok/s | 48.81 s | 32.3 GiB |
| 8 x 256k (`-ub 512`, no ngram, 512 tok) | 7b1434673 (Q4 FFN) | 69.64 ms/rd | 2.58-3.98 | ~360 / 293.0 tok/s | - | 46.2 GiB |
| 8 x 256k (`-ub 512`, no ngram, 512 tok) | Patched (full Q8) | 52.61 ms/rd | 2.70-4.37 | 484.6 / 413.4 tok/s | - | 46.2 GiB |
