# Muse Glimmer 1.5 30B launch lines

Measured 2026-12-20 on branch `opt/muse-glimmer-1.5-multi-cuda` (3c6cba0a6). Prefill speeds are for a 28k prompt unless stated otherwise.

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

## PRO 5000: NVFP4, 4 streams x 512k (port 8081)

Decode 143 tok/s with one stream, 229 tok/s total with four. Uses about 48 GB.

```bash
CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all \
  --spec-ngram-mod-n-max 23 --spec-ngram-mod-n-min 16 \
  -sm none -ngl all -ub 512 -fa on -fit off \
  -c 2097152 -np 4 --jinja \
  --host 127.0.0.1 --port 8081 $EXTRA
```

`ngram-mod` drafts by copying text from the context. It helped file edits and did not change new code in short-prompt tests. It is not yet measured on long prompts.

The `ngram-mod` limits keep verification at 24 tokens or fewer with one active stream. Larger batches use 4-bit FFN activations, see [MUSE_NVFP4_OPT.md](MUSE_NVFP4_OPT.md). The limits make copying slower: 293 against 337 tok/s when the model had to repeat 120 lines of a 31k token prompt (one run each, one stream). The speeds above were measured without these limits.

Thinking defaults to `xhigh`: a 178 line file edit took about 9000 tokens, against 2900 with `"chat_template_kwargs": {"reasoning_effort": "low"}` in the request.

`-c` is the total, each stream gets `-c / -np`:

- 8 x 256k: `-c 2097152 -np 8` (48 GB, decode 267 tok/s total)
- 4 x 256k: `-c 1048576 -np 4` (34 GB, decode 224 tok/s total)
- 1 x 1M: `-c 1048576 -np 1` (35 GB, decode 145 tok/s, prefill 4008 tok/s)

## 4090: Q4, 256k, mmproj on the 3090 (port 8080)

Decode 109 tok/s, prefill 2849 tok/s. Uses 21.8 GB on the 4090 and 2.5 GB on the 3090.

```bash
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA1 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA0 \
  -dev CUDA0 -sm none -ngl all -ub 512 -fa on -fit off \
  -c 262144 -np 1 --jinja \
  --host 127.0.0.1 --port 8080 $EXTRA
```

## 3090: Q4, 256k, mmproj on the CPU (port 8082)

Decode 90 tok/s, prefill 1363 tok/s. Uses 21.6 GB. Do not run it together with the 4090 line above, which needs 2.5 GB of the 3090: give the 4090 this same line with `CUDA_VISIBLE_DEVICES=1` and port 8080 instead.

```bash
CUDA_VISIBLE_DEVICES=2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --no-mmproj-offload \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all \
  -sm none -ngl all -ub 512 -fa on -fit off \
  -c 262144 -np 1 --jinja \
  --host 127.0.0.1 --port 8082 $EXTRA
```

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

Measured 2026-12-23 after the tensor-parallel AllReduce, overlap, META cache, and decode kernel fusion patches (feature prompt, 31,446 tokens, seed 42, 2048 output tokens, `xhigh`, temperature 1.0, without `ngram-mod`):

| Setup (`CUDA_VISIBLE_DEVICES=1,2`) | Prefill, tok/s | Decode, tok/s | Tokens per round | Time per round | Wall | VRAM (4090 / 3090) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Even split, `-ub 512 -devd CUDA0` | 1762 | 126.2 | 3.60 | 28.5 ms | 34.1 s | 18.1 / 16.1 GiB |
| `-ts 55,45 -ub 1024`, tensor-split draft (no `-devd`) | 1876 | 115.7 | 3.24 | 28.0 ms | 34.5 s | 18.5 / 17.7 GiB |

With the patched engine, `4090 + 3090` tensor split cuts decode round time by ~9 ms (37.5 -> 28.0-28.5 ms) and matches the reversed layer split wall time on a 31k prompt at 2048 output tokens while decoding ~40% faster per round.

## PRO 5000 + 4090: Q6, tensor split, 128k (port 8081)

Uses 21.3 GiB on the PRO 5000 and 13.4 GiB on the 4090 with `-devd CUDA0` (21.1 / 15.9 GiB with tensor-split draft and `-ub 1024`, or 22.3 / 14.8 GiB at `-ts 58,42 -ub 1024`). At 21.5-21.8 ms per round, Q6 tensor split matches or beats NVFP4 on the PRO 5000 alone (21.6 ms per round, ~3960 tok/s prefill).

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
- Fastest decode round (`21.5 ms/rd`): also change `-ts 55,45` to `-ts 58,42` (trades ~150 tok/s prefill for ~0.2 ms/rd faster decode).
- Strict FP32 AllReduce wire (no BF16 rounding): set `GGML_CUDA_AR_BF16_THRESHOLD=0`.

Measured 2026-12-23 on the feature prompt (31,446 tokens), seed 42, 2048 output tokens, `xhigh`, temperature 1.0, without `ngram-mod`. One run each. Compare time per round rather than decode tok/s because probabilistic runs draw different answers:

| Setup | Prefill, tok/s | Decode, tok/s | Tokens per round | Time per round | Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| PRO 5000 alone (baseline 890d21d66) | 2384 | 112.3 | 3.41 | 30.3 ms | - |
| Tensor split 55,45 (baseline 890d21d66, NCCL FP32) | 2162 | 132.5 | 3.58 | 26.9 ms | 30.0 s |
| Patched, exact flags (`-ts 55,45 -ub 512 -devd CUDA0`) | 3099 | 171.7 | 3.75 | 21.8 ms | 22.1 s |
| Patched, `-ts 55,45 -ub 1024`, tensor-split draft | 3229 | 153.7 | 3.34 | 21.7 ms | 23.1 s |
| Patched, `-ts 58,42 -ub 1024`, tensor-split draft | 3072 | 166.5 | 3.58 | 21.5 ms | 22.6 s |
| Patched, exact flags, strict FP32 wire (`BF16_THRESHOLD=0`) | 2232 | 151.8 | 3.51 | 23.1 ms | 27.6 s |

Four-prompt long-context set (seed 42, 2048 output tokens, `xhigh`, temperature 1.0, without `ngram-mod`):

| Prompt (tokens) | Exact (`-ts 55,45 -ub 512 -devd CUDA0`) | Tuned (`-ts 55,45 -ub 1024`, no `-devd`) |
| --- | --- | --- |
| feature (31,446) | 3099 tok/s pp / 21.84 ms/rd (171.7 tok/s, 3.75 tok/rd) | 3229 tok/s pp / 21.69 ms/rd (153.7 tok/s, 3.34 tok/rd) |
| review (25,370) | 3077 tok/s pp / 21.78 ms/rd (117.0 tok/s, 2.55 tok/rd) | 3204 tok/s pp / 21.62 ms/rd (121.5 tok/s, 2.63 tok/rd) |
| bugs (27,754) | 3051 tok/s pp / 21.83 ms/rd (146.3 tok/s, 3.20 tok/rd) | 3215 tok/s pp / 21.68 ms/rd (146.9 tok/s, 3.19 tok/rd) |
| tests (26,941) | 3008 tok/s pp / 21.84 ms/rd (156.7 tok/s, 3.42 tok/rd) | 3210 tok/s pp / 21.64 ms/rd (143.6 tok/s, 3.11 tok/rd) |
| 4-prompt mean | 3059 tok/s pp / 21.82 ms/rd | 3214 tok/s pp / 21.66 ms/rd |

### Quality and numerical verification (PRO 5000 + 4090)

For 2 non-P2P Volta+ CUDA GPUs, `GGML_CUDA_ALLREDUCE` now defaults to `internal` (full-duplex host-staged kernel + chunked prefill `MUL_MAT + AllReduce` overlap), which casts FP32 AllReduce payloads >= 128 KiB (>= 5 tokens at `n_embd=6656`) to BF16 on the PCIe wire and sums back to FP32. Single-token decode stays exact FP32. Set `GGML_CUDA_AR_BF16_THRESHOLD=0` for strict FP32 on the wire, or `GGML_CUDA_ALLREDUCE=nccl` to use NCCL.

WikiText-2 (`wiki.test.raw`) perplexity and KL-divergence against single-GPU PRO 5000 (`-sm none`) exact FP32 logits:

| Path | Mode (`-sm tensor -ts 55,45`) | Mean PPL | Delta PPL | Mean KLD | Same top-1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Prefill (`-c 512 -b 512 -ub 512`, 32 chunks, base 6.0905) | NCCL FP32 (baseline AR) | 6.0948 | +0.0043 | 0.000833 | 98.90% |
| Prefill (`-c 512 -b 512 -ub 512`, 32 chunks, base 6.0905) | Internal FP32 wire | 6.0984 | +0.0079 | 0.000781 | 99.02% |
| Prefill (`-c 512 -b 512 -ub 512`, 32 chunks, base 6.0905) | Internal BF16 wire (default) | 6.0935 | +0.0030 | 0.000799 | 99.00% |
| Decode (`-c 512 -b 8 -ub 8`, 12 chunks, base 8.0671) | NCCL FP32 (baseline AR) | 8.0899 | +0.0228 | 0.000818 | 99.18% |
| Decode (`-c 512 -b 8 -ub 8`, 12 chunks, base 8.0671) | Internal FP32 wire | 8.0960 | +0.0289 | 0.000572 | 98.99% |
| Decode (`-c 512 -b 8 -ub 8`, 12 chunks, base 8.0671) | Internal BF16 wire (default) | 8.0950 | +0.0279 | 0.000698 | 99.05% |

Both GPUs run at PCIe x8 (29 GB/s on PRO 5000, 13 GB/s on 4090) with no P2P. Remaining bottlenecks are hardware ceilings: RTX 4090 VRAM bandwidth on `mul_mat_q_few` (~90-95% peak) and PCIe Gen4 x8 bandwidth on `wo` prefill AllReduce and decode AR (~18.5 us/call).

## PRO 5000 + 4090: Q6, tensor split, 4 streams x 512k (port 8081)

4 x 512k (`-c 2097152 -np 4`) uses ~26.7 GiB of F16 KV cache. Because `n_head_kv = 2`, tensor split always divides the KV cache 50/50 (~13.4 GiB per GPU) regardless of `-ts`, which limits the RTX 4090 weight share to 30-34%. Adding `--spec-draft-n-ubatch 64` prevents the DFlash draft context from reserving a full-ubatch META compute buffer on the 4090 via the shared `lm_head` (~356 MiB saved at `-ub 512`, ~764 MiB at `-ub 1024`), unlocking `-ts 66,34 -ub 512` (peak 36.4 / 23.6 GiB) or `-ts 70,30 -ub 1024` (peak 37.8 / 23.9 GiB). Use `-ts 68,32 -ub 512 --spec-draft-n-ubatch 64` (loaded 36.6 / 22.9 GiB) for extra 4090 VRAM headroom.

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

For faster cold prefill and shorter end-to-end 4-stream wall time, change `-ts 66,34 -ub 512` to `-ts 70,30 -ub 1024` (keeps `--spec-draft-n-ubatch 64`).

Measured 2026-12-23 at `-c 2097152 -np 4` (`xhigh`, temperature 1.0, seed 42, without `ngram-mod`, 0 graph reallocs across all runs). Cold 4-stream runs all four long prompts concurrently (`feature`, `review`, `bugs`, `tests`: 111.5k prompt tokens + 4 x 2048 output tokens). Pure 4-stream decode primes all four slots (`25k-31k` cached KV each, `prompt_n = 1`) and decodes 4 x 2048 tokens simultaneously; `4-act ms/rd` is the round time of the first-finishing stream (100% overlapped with all 4 slots active), and steady decode is the mean sum of server `tg_3s` while all 4 slots decode:

| Setup (`-c 2097152 -np 4`) | 4-stream cold wall | 4-stream cold eff pp | 4-act decode, ms/rd | 4-act steady decode, tok/s | 1-stream feature (pp / ms/rd / tg) | Peak VRAM (PRO 5000 / 4090) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Patched TP `-ts 66,34 -ub 512 --spec-draft-n-ubatch 64` | 77.5 s | 2614 | 48.2 ms | 254.3 | 2612 / 23.7 ms / 143.9 | 36.4 / 23.6 GiB |
| Patched TP `-ts 70,30 -ub 1024 --spec-draft-n-ubatch 64` | 73.5 s | 2723 | 48.9 ms | 237.0 | 2719 / 24.2 ms / 141.2 | 37.8 / 23.9 GiB |
| Patched TP `-ts 70,30 -ub 512` | 76.0 s | 2712 | 49.0 ms | 239.5 | 2590 / 24.1 ms / 142.8 | 37.5 / 23.5 GiB |
| NCCL AR TP `-ts 70,30 -ub 512` (`AR=nccl`, no overlap/scratch) | 82.1 s | 2402 | 51.6 ms | 237.6 | 2401 / 25.4 ms / 136.5 | 37.8 / 23.7 GiB |
| Single PRO 5000 (`-sm none -ub 512`) | 87.1 s | 2189 | 54.6 ms | 222.9 | 2206 / 29.3 ms / 113.8 | 58.3 / 0.0 GiB |
| Layer split (`-sm layer -ts 36,17 -ub 512`) | 93.7 s | 2276 | 62.0 ms | 200.7 | 2362 / 33.0 ms / 103.5 | 42.6 / 20.0 GiB |

At 4 x 512k, patched tensor split beats both a single PRO 5000 (+23.6% faster 1-stream decode round, +13.4% faster 4-stream decode round, 15.7% shorter cold wall at `-ub 1024`) and layer split, while matching or exceeding the single-PRO-5000 NVFP4 4 x 512k decode speeds above (143 tok/s 1-stream, 229 tok/s 4-stream) at Q6_K_XL.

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
