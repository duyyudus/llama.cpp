# Muse Glimmer 1.5 30B launch lines

Measured 2026-12-20 on branch `opt/muse-glimmer-1.5-multi-cuda` (3c6cba0a6). Prefill speeds are for a 28k prompt unless stated otherwise.

`--spec-draft-sampling probabilistic` matters at the default temperature 1.0: decode 148 tok/s instead of 117 on the PRO 5000 (8 prompts). Unless noted, single-stream decode speeds were measured at temperature 0, where it makes no difference. Multi-stream decode totals were measured at temperature 1.0 without it.

Run from the repo root. Sampling defaults (temp 1.0, top_p 0.95, top_k 64) come from the GGUF, no flags needed. Clients should not send temperature 0: Q4 got stuck repeating a 240k prompt.

```bash
./build.sh

export CUDA_DEVICE_ORDER=PCI_BUS_ID
M=models/Muse-Glimmer-1.5-30B-GGUF
```

## PRO 5000: NVFP4, 4 streams x 512k (port 8081)

Decode 143 tok/s with one stream, 229 tok/s total with four. Uses about 48 GB.

```bash
CUDA_VISIBLE_DEVICES=0 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all \
  -sm none -ngl all -ub 512 -fa on -fit off \
  -c 2097152 -np 4 --jinja \
  --host 127.0.0.1 --port 8081
```

`ngram-mod` drafts by copying text from the context. Coding mix, one stream, temperature 1.0: decode 204 tok/s with it, 182 without (file edits 315 vs 210, new code 176 vs 177). With 4 busy streams it works but the total output speed does not improve (301 vs 303 tok/s new code, 399 vs 427 file edits), only single edits finish faster.

Short coding mix on the 24 GB cards, decode speed (answers capped at 1800 tokens, which favors file edits), old flags -> `ngram-mod` + `probabilistic`:

- Q4 on the 4090: 129 -> 194 tok/s (new code 120 -> 128)
- Q4 on the 3090: 152 tok/s with the new flags (new code 108)
- Q6 layer split: 92 -> 121 tok/s (new code 81 -> 88)
- Q6 tensor split: 133 tok/s with the new flags (new code 94), but prefill is about 2.6x slower than layer split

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
  --host 127.0.0.1 --port 8080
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
  --host 127.0.0.1 --port 8082
```

## 4090 + 3090: Q6, layer split, 128k (port 8080)

Decode 73 tok/s, prefill 3080 tok/s. Uses 18.5 GB and 16.1 GB.

```bash
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA1 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA1 \
  -ngl all -sm layer -ts 38,15 -b 8192 -ub 512 -fa on -fit off \
  -c 131072 -np 1 --jinja \
  --host 127.0.0.1 --port 8080
```

For 512k use `-c 524288`. It fits, but the 4090 is nearly full: 23,457 MiB of 24,564, and 19,277 MiB on the 3090, including the vision projector and after a 419k prompt. At temperature 1.0 with the batched top-k patch, a 25k prompt gave prefill 3080 tok/s and decode 64 tok/s. A 419k prompt gave prefill 1872 tok/s and decode 52 tok/s (single runs).

### Adaptive DFlash2 for generating new code

With commit 2875dc73a, use the 38,15 launch line above with `LLAMA_DFLASH_ADAPTIVE=1` before the command and change `--spec-draft-n-max 7` to `--spec-draft-n-max 15`. Keep `-np 1` and probabilistic draft sampling. The startup log should show `adaptive DFlash2 drafts (7 or 15 tokens)`. Omit the environment variable to use fixed drafts.

The engine starts each request at 7 draft tokens. Every 16 DFlash2 rounds, it switches to 15 for the next window if the target accepted at least 7 draft tokens in at least two rounds. Otherwise it uses 7. N-gram rounds do not count. This also applies at temperature 0. The maximum and minimum draft settings still apply.

Measured on the 4090 + 3090 with layer split and the batched top-k patch enabled for all runs. Each low-effort request generated 2048 tokens, including reasoning.

Temperature 1.0, the three new-code prompts below:

| Coding workload | Fixed 7, tok/s | Adaptive, tok/s |
| --- | ---: | ---: |
| Low, seed 123 | 125.1 | 130.7 |
| Low, seed 314 | 119.3 | 130.1 |
| Low, seed 1 | 116.9 | 130.8 |
| Low, seed 2 | 118.1 | 136.9 |
| Low, seed 3 | 112.8 | 134.5 |
| Low, all five seeds combined | 118.3 | 132.6 |
| Default xhigh, seed 42, 512 tokens | 74.66 | 77.52 |

Over the five seeds, the average round took 38.65 ms with fixed 7 and 41.36 ms with adaptive drafts. Throughput rose because each round emitted 5.48 tokens on average, up from 4.57. The Go prompt gained least. In an earlier run, fixed 15 on seed 123 gave 119.99 tok/s.

Short answers may not gain: with 768 tokens per prompt on seed 123, adaptive gave 92.5 tok/s and fixed 7 gave 99.0 (single run). Short xhigh requests mostly measure reasoning, and the Go prompt slowed down on seed 42. Changing draft lengths changes the random draws and can change the answer at a fixed seed.

Temperature 0, low effort, eight coding prompts (the three below plus five more), one run each:

| Drafts | Decode, tok/s | Time per round, ms | Tokens per round |
| --- | ---: | ---: | ---: |
| Fixed 7 | 120.1 | 38.50 | 4.62 |
| Fixed 15 | 135.0 | 41.82 | 5.65 |
| Adaptive | 141.1 | 41.58 | 5.87 |

Most of this gain comes from drafting 15 tokens. The lead of adaptive over fixed 15 is uncertain: time per round is almost the same, and the Go prompt accounts for about half of the gap.

### Engine optimization for speculative decoding

The batched top-k patch (commit 633415297) speeds up the original 38,15 profile after rebuilding llama-server. The launch line above works as written. For eligible single-stream, layer-split speculative completions, the engine selects the top-k logits and token IDs on the output GPU in one batch. The CPU still performs the original sampling and rejection sampling. Requests with logprobs, grammar, reasoning control, or active filters ahead of top-k use the existing path.

Measured against the stock 3c6cba0a6 build on the 4090 + 3090 (CUDA, 300 W limits). All rates are in tok/s, using the prompts below, temperature 1.0, default sampler settings and the original launch line.

| Workload | Stock | Patched | Change |
| --- | ---: | ---: | ---: |
| Coding, xhigh, 512 tokens, seed 42 | 72.57 | 74.66 | +2.9% |
| Coding, low, 1024 tokens, seed 123 | 95.63 | 98.63 | +3.1% |
| File edit, xhigh, 512 tokens | 235.73 | 245.92 | +4.3% |
| File edit, low, 1024 tokens | 652.62 | 736.68 | +12.9% |
| 25,372-token prompt, prefill | 3063.8 | 3091.9 | +0.9% |
| Same long prompt, decode | 63.53 | 65.18 | +2.6% |

The coding tests averaged 39.49 -> 38.38 ms per verification round at xhigh and 39.62 -> 38.42 ms at low reasoning effort. Text and draft acceptance counts matched for every paired benchmark in this table. Equal logits can have a different tie order on the GPU. The 25k prompt had zero graph reallocations, and GPU memory at the end of the run was about 18.5 GB and 16.1 GB.

With `--spec-type draft-dflash` only, the old and new paths gave identical text in six paired requests (three coding prompts, seeds 123 and 314, 512 tokens). With `ngram-mod` on, repeated requests to one server gave different text at the same seed, even on the old path. The likely cause is n-gram state kept between requests. Turn `ngram-mod` off to compare text.

At `top_k` 128, the largest value the patch accepts, rounds took about 38.4 ms with the patch and 40.8 ms without. One-token requests showed no measurable slowdown.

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
  --host 127.0.0.1 --port 8080
```

Measured 22,987 MiB on the 4090 and 11,583 MiB on the 3090. Use the original split above for larger contexts. The n-gram settings let the server copy shorter matches and propose up to 96 tokens at once. `--backend-sampling` is experimental. The same seed can produce different answers across profiles.

All three columns use layer split and temperature 1.0. The last column changes only `--spec-draft-n-max` on the reversed profile. Rates are in tok/s. The short `xhigh` coding tests mostly measured reasoning. The edit asks the model to repeat a file with one rename, so its speed depends heavily on copying.

| Workload | Original 38,15 | Reversed 18,35 | Reversed with 15 draft tokens |
| --- | ---: | ---: | ---: |
| Coding, default `xhigh`, 512 tokens | 72.6 | 72.0 | 72.9 |
| Coding, low, 1024 tokens, two seeds | 96.4 | 104.2 | 108.0 |
| File edit, `xhigh`, 512 tokens | 235.5 | 308.0 | 301.8 |
| File edit, low, 1024 tokens | 651.0 | 686.2 | 844.3 |
| 25,372-token prompt, prefill | 3086 | 3322 | 3322 |
| Same long prompt, decode | 63.5 | 63.9 | 63.5 |

Try `--spec-draft-n-max 15` for low-effort coding and long edits. On the two coding runs it gave 99.7 and 117.7 tok/s, compared with 102.6 and 105.8 at 7. Keep 7 for general use. Each default reasoning and edit result is a single run.

<details>
<summary>Reproduce the single-stream comparison</summary>

Warm up each server with "Explain what a stack is." and `max_tokens: 56`. Send each prompt in a separate request to `/v1/chat/completions` with one user message and `cache_prompt: false`. For combined decode, divide the sum of `predicted_n - 1` by the sum of `predicted_ms / 1000` from the response timings.

Use seed 42 and `max_tokens: 512` for the default reasoning tests, including the long prompt. For low reasoning, set `"chat_template_kwargs": {"reasoning_effort": "low"}` and `max_tokens: 1024`. Use seeds 123 and 314 for the coding prompts and seed 123 for the edit.

1. Implement a thread-safe LRU cache in C++17 with TTL, O(1) lookups, a capacity bound and full unit tests. Provide complete code.
2. Write a Python JSON parser from scratch with no dependencies. Support escape sequences and detailed error messages. Include tests.
3. Write a Go package implementing a durable file backed FIFO queue. Include tests for crash recovery and concurrent writers.

For the edit, append a newline and `src/models/muse-glimmer.cpp` to "Return this entire file verbatim with only the function name build_arch_graph changed to make_graph. No explanation."

For the long prompt, append a space and the first 100000 bytes of `common/speculative.cpp` to "Summarize the following C++ code in detail and recommend five changes."

</details>

## 4090 + 3090: Q6, 4 streams, layer split (port 8080)

4 x 128k: decode 70 tok/s with one stream, 137 tok/s total with four. Uses 20.4 GB and 19.6 GB. Same line for 2 x 256k with `-np 2` (decode 103 tok/s total).

For four busy streams, try `--spec-draft-n-max 5` on the layer split below. With probabilistic drafting, 5 draft tokens gave 141 tok/s end to end, 3 gave 138 and 7 gave 129.

These rates include prefill and the wait for the last request. Each run used the three coding prompts above and one database question sent together, 384 output tokens each, temperature 1.0, seed 42, default reasoning.

```bash
CUDA_VISIBLE_DEVICES=1,2 ./build/bin/llama-server \
  -m $M/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf \
  --mmproj $M/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf -mmdev CUDA1 \
  -md $M/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash,ngram-mod --spec-draft-n-max 7 --spec-draft-sampling probabilistic -ngld all -devd CUDA1 \
  -ngl all -sm layer -ts 35,18 -b 8192 -ub 512 -fa on -fit off \
  -c 524288 -np 4 --jinja \
  --host 127.0.0.1 --port 8080
```

4 x 256k: use `-c 1048576 -ts 31,22` and replace `-mmdev CUDA1` with `--no-mmproj-offload`. Decode 140 tok/s total with four streams. Uses 22.4 GB and 23.0 GB, images are slower on the CPU.

Not tested: several instances running at the same time.
