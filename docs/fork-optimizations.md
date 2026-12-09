# Fork Optimizations Summary (`opt/qwen4-35b-dual-ada-16gb`)

This document summarizes the performance, multi-GPU placement, VRAM, and MTP speculative decoding optimizations added in this fork on top of `6606b17dd` (`master`).

Target testbed: Windows (WDDM), AMD Ryzen 7 7800X3D (8C/16T, 31.4 GiB DDR5-5600), `CUDA0` RTX 4070 Ti SUPER (16 GiB, `sm_89`, 672 GB/s, PCIe 4.0 x16, display GPU) + `CUDA1` RTX 4060 Ti (16 GiB, `sm_89`, 288 GB/s, PCIe 3.0 x1, headless), running `Qwen4-35B-A3B-UD-Q4_K_XL` (`qwen4exp`, 40 trunk layers = 30 GDN + 10 QSA + 1 MTP layer `blk.40`, 256-expert top-8 MoE, `n_embd=2048`, `hc=4`, `head_dim=256`, `gqa_ratio=8`, `indexer_top_k=2048`, `kpool=4`, `n_vocab=248320`, PLE lazy `IQ4_NL` on host) + `mmproj-BF16.gguf` on `CUDA1` with `q8_0` KV cache at 196,608 context (`-c 196608`).

## Summary of Changes

### 1. Native Sparse & Dense `Q8_0` MMA FlashAttention (`D=256, GQA=8`)
- Files: `ggml/src/ggml-cuda/fattn-mma-q8.cu`, `fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`
- Added `flash_attn_load_tile_impl<..., block_q8_0, half2>` and native `GGML_TYPE_Q8_0` MMA instantiations for `(DKQ=256, DV=256, ncols1 in {1, 2, 4, 8}, ncols2=8)` supporting both sparse (QSA) and dense attention.
- Eliminates full-cache `Q8_0 -> F16` KV conversion scratch buffers and kernels across all 10 QSA layers (plus MTP `blk.40`), reclaiming **392 MiB** of compute VRAM per GPU at `-c 196608` and accelerating both long-context decode (`+17.3%` at `d=32768`) and multi-token MTP verification (`Q->ne[1] = 3`).
- Requires `q8_0-q8_0` in `-DGGML_CUDA_FA_QUANTS` (or `-DGGML_CUDA_FA_ALL_QUANTS=ON`) at CMake configure time.

### 2. QSA Indexer Range-Mask, Persistent `kpool` Tables, & Parallel Sparse Compaction
- Files: `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/{lightning-indexer.cu,set-rows.cu,top-k-mask.cu,fattn-common.cuh,fattn.cu,ggml-cuda.cu}`, `src/{llama-cparams.h,llama-graph.h,llama-context.cpp,llama-memory-hybrid-idx.h,llama-memory-hybrid-idx.cpp,models/qwen4exp.cpp}`, `tests/test-backend-ops.cpp`
- **Range-mask `lightning_indexer`**: Replaced the `[n_pool, n_tokens]` F16 `pool_mask` with a compact `I32 [2, n_tokens]` valid-range tensor (`[start, end)`), eliminating `191.5 MiB` x 3 `pool_mask` scratch allocations on `CUDA0`, `CUDA1`, and `CUDA_Host` (**-583.5 MiB** total compute VRAM reclaimed per GPU at `-c 196608`: `1,032 -> 449 MiB`, and `CUDA_Host`: `248 -> 56 MiB`).
- **Persistent per-GPU `kpool` tables**: Stored `kpool` row-index tables on device and updated only newly written rows via `I32 -> I32` `SET_ROWS`, shrinking decode H2D traffic over `CUDA1`'s PCIe 3.0 x1 link from ~983 KB to 24 B per step.
- **Parallel `top_k_mask` & 2-pass `uint4` sparse mask compaction**: Parallelized `top_k_mask` across multiple blocks per row and replaced scalar `isfinite` scans in `flash_attn_mask_to_sparse_indices` with vectorized `uint4` bit-checks and 2-pass multi-block chunk compaction for long contexts.

### 3. Ada (`sm_89`) `Q8_0` MMVQ, `Q8_1` Reuse, & Qwen4 Kernel Fusions
- Files: `ggml/src/ggml-cuda/{common.cuh,mmvq.cu,mmq.cu,dsv4-hc.cuh,dsv4-hc.cu,norm.cuh,norm.cu,unary.cuh,unary.cu,fusion.cuh,fusion.cu,ggml-cuda.cu}`, `src/{llama-context.cpp,models/qwen4exp.cpp}`, `tests/test-backend-ops.cpp`
- **Per-graph `Q8_1` `src1_cache` & producer-side side-outputs**: Added `ggml_cuda_src1_cache` (shared across MMVQ/MMQ plus LIFO-safe read-only `peek` for `MUL_MAT_ID`) and bit-exact `ggml_cuda_store_q8_1_float4` side-outputs on `dsv4_hc_pre_gated_vec4_f32` (including `head_mix` `il == -1`), `rms_norm_mul_f32_q8_1`, `scale_silu_f32_vec4`, `unary_mul_f32_vec4_q8_1`, and the fused GDN head norm/gate kernel. Eliminates **~393 `quantize_row_q8_1` kernel launches per decode token** (~99.5% of theoretical max).
- **Independent-warp `mul_mat_vec_q_warp<GGML_TYPE_Q8_0, 1>`**: Zero-shared-memory 1-warp/row `Q8_0` decode GEMV for Turing+ generic NVIDIA GPUs (with negative-ID expert-skip support for `MUL_MAT_ID`).
- **Qwen4 fusions & vectorization**:
  - Vectorized `float4` `dsv4_hc_pre_gated_vec4_f32` and `dsv4_hc_post_nocomb_vec4_f32`.
  - Multi-row `rms_norm_mul_f32_q8_1<512, 1/2>` matching standard `rms_norm` reduction order bit-for-bit on `[2048, 4, 1]` -> `[8192, 1]` `hc_norm`.
  - Fused 1-warp/head GDN `rms_norm_mul_sigmoid_mul_128_f32` (`RMS_NORM -> MUL -> [VIEW] -> SIGMOID -> MUL` + optional `Q8_1` side-output).
  - Split `lo_inject` before scaling in `qwen4exp.cpp` so `lo` fuses `SCALE + SILU + Q8_1` and `inject` fuses `SCALE + SIGMOID + SCALE + DSV4_HC_POST`.
- **Progressive CUDA graph chunking**: Default `GGML_CUDA_GRAPH_CHUNK_SIZE=-1` chunks graphs progressively (`128, 384, 1152, ...`) to overlap early GPU execution with Windows WDDM submission latency.

### 4. 2-GPU Layer-Split Accounting & Lazy-Grammar Backend Sampling (`-bs`)
- Files: `include/llama.h`, `src/{llama.cpp,llama-model.cpp,llama-sampler.h,llama-sampler.cpp,llama-context.h,llama-context.cpp}`, `common/sampling.cpp`
- **Unloaded MTP slot exclusion**: Excluded unloaded `nextn` (`blk.40`) layers from `i_gpu_start` / `act_gpu_layers` split slot math when `!ml.load_mtp`, preventing skewed 2-GPU splits.
- **Zero-distribution & lazy-grammar `-bs`**: Added `llama_sampler_chain_params::skip_distributions` (transfers only the 4-byte sampled token ID instead of 248,320-vocab logits/probs when `n_probs == 0`) and keeps `-bs` active alongside lazy grammars (such as tool calling / JSON schemas), falling back to CPU grammar filtering only when needed.

### 5. Qwen4-35B-A3B GGUF Utility (`tools/qwen4-gguf`)
- Files: `tools/qwen4-gguf/qwen4_gguf_tool.py`, `tools/qwen4-gguf/README.md`
- Pure-Python utility (optional `huggingface_hub`, automatic `build/bin/ggml-base.dll` `gguf_init_from_file` check) for inspecting, grafting updated MTP layers (`blk.40.*`), and stripping built-in engram tables (`per_layer_token_embd.weight`) on Qwen4-35B-A3B GGUF variants, including custom/mixed repacks not supported by upstream `graft_mtp.py`.
- Supports fast zero-extra-space in-place MTP patching when the 30-tensor `blk.40.*` layout matches, as well as verified staging-directory rebuilds for changing built-in MTP precision (e.g. `Q5_K -> Q8_0`) or stripping `per_layer_token_embd.weight` when pairing with a standalone engram GGUF.

## Measured Performance

### `llama-bench` (`Qwen4-35B-A3B-UD-Q4_K_XL`, `-ctk q8_0 -ctv q8_0 -fa 1 -ngl 99 -sm layer -ub 512 -lm none -p 512 -n 64 -r 2`)

| Depth | Test | `master` (`52/48`) | Branch (`52/48`, code-only) | Branch (`CUDA1/CUDA0 48/52`) | Branch (`CUDA1/CUDA0 44/56`) |
|---|---|---:|---:|---:|---:|
| `d=0` | `pp512` | `2,186.72` | **`2,242.23`** (+2.5%) | `2,116.79` | `2,128.92` |
| `d=0` | `tg64` | `67.22` | `69.30` (+3.1%) | `81.02` (+20.5%) | **`81.62`** (+21.4%) |
| `d=8192` | `pp512` | `1,953.73` | **`2,038.36`** (+4.3%) | `1,732.14` | `1,757.79` |
| `d=8192` | `tg64` | `61.30` | `67.52` (+10.1%) | `74.50` (+21.5%) | **`77.26`** (+26.0%) |
| `d=32768` | `pp512` | `1,816.68` | **`1,976.04`** (+8.8%) | `1,852.21` (+2.0%) | `1,853.01` (+2.0%) |
| `d=32768` | `tg64` | `52.24` | `62.12` (+18.9%) | `72.29` (+38.4%) | **`77.61`** (+48.6%) |
| `d=65536` | `pp512` | - | **`1,878.28`** | `1,631.17` | `1,736.41` |
| `d=65536` | `tg64` | - | `60.46` | `72.06` | **`75.01`** |
| `d=131072` | `pp512` | - | **`1,593.80`** | `1,381.24` | `1,448.86` |
| `d=131072` | `tg64` | - | `51.26` | `62.24` | **`71.74`** |

### Live `llama-server` at Full 196k Context (`-c 196608 -ub 512 -np 1 -ctk q8_0 -ctv q8_0 -fa on -fit off -lm none -bs --mmproj-device CUDA1`)

| Server Profile (`-dev CUDA1,CUDA0`) | `CUDA0` Used / Free | `CUDA1` Used / Free | WDDM Spill | Decode (`tg`) | Notes |
|---|---:|---:|---:|---:|---|
| `-ts 48,52` (no MTP) | `14,879 / 1,183 MiB` | `13,443 / 2,665 MiB` | `0 MiB` | **`80.5-81.0 t/s`** | Best VRAM headroom on display GPU (`~1.18 GiB` free) |
| `-ts 44,56` (no MTP) | `15,683 / 379 MiB` | `12,645 / 3,463 MiB` | `0 MiB` | **`83.7 t/s`** | Fastest non-MTP; safe when desktop VRAM is light |
| `-ts 48,52` + MTP (`n_max=3`, `f16` draft KV, `ub=512`) | `15,905 / 157 MiB` | `13,985 / 2,123 MiB` | `0 MiB` | `96.7-97.6 t/s` | Default MTP flags (`acc=(83%, 42%, 12%)`); tight on `CUDA0` |
| **`-ts 48,52` + MTP (`n_max=2`, `q8_0` draft KV, `ub=128`)** | **`15,395 / 667 MiB`** | **`14,007 / 2,101 MiB`** | **`0 MiB`** | **`112.1-114.5 t/s`** | `70-73%` draft acc (`mean len 2.42`), **`112.5 t/s`** under strict JSON schema; 3,014-tok prefill `1,349 t/s` |

### Why Reversed Placement (`-dev CUDA1,CUDA0`) & MTP Work Together Here
- **Bandwidth asymmetry**: `Qwen4-35B-A3B-UD-Q4_K_XL` puts lighter `Q4_K`/`Q5_K` layers in `blk.0..19` and heavier `Q5_K`/`Q6_K` layers + `417 MiB` `output.weight` + `594 MiB` MTP `blk.40` at the top. Reversing to `-dev CUDA1,CUDA0` keeps a single cross-GPU hop while placing light layers on 288 GB/s `CUDA1` and heavy tail layers, `lm_head`, sampler/logits D2H, and `blk.40` on 672 GB/s PCIe 4.0 x16 `CUDA0`.
- **Why MTP slowed `master` down**: On `master` with `-ts 52,48`, `blk.40` + `output.weight` + `f16` draft KV (`480 MiB`) + `ub=512` draft compute (`447 MiB`) + `mmproj` all landed on `CUDA1` (slow 288 GB/s + PCIe 3.0 x1 + WDDM spill). On this branch, `-583.5 MiB` target compute savings + `-ctkd q8_0 -ctvd q8_0` (`-225 MiB`) + `--spec-draft-n-ubatch 128` (`-282 MiB`) fit MTP cleanly on `CUDA0` (`667 MiB` free), `--spec-draft-n-max 2` eliminates the low-yield 3rd draft token (12% acc), and native `Q8_0` MMA FA (`ncols1=4`) + `Q8_1` reuse + persistent `kpool` keep the 3-token verify pass fast.
- **MTP trade-off**: Prompt prefill runs `blk.40` across the prompt at `--spec-draft-n-ubatch 128` (`1,349 t/s` on a 3,014-tok prompt vs `~2,100 t/s` without MTP, ~0.8s extra per 3k tokens), and dense novel summarization drops acceptance to ~54% (`89.3 t/s`, still ahead of `81 t/s` non-MTP). For workloads dominated by huge uncached prompts with short replies, drop the MTP flags.

## Correctness & Accuracy Verification

- **CUDA backend unit tests (`test-backend-ops`)**: **979 / 979 passed on `CUDA0`** and **979 / 979 passed on `CUDA1`** (**1,958 / 1,958** total) across:
  - `FLASH_ATTN_EXT` (`hsk=256`, `q8_0-q8_0`, sparse & dense): `22/22` per GPU
  - `LIGHTNING_INDEXER`, `TOP_K_MASK`, `SET_ROWS`: `511/511` per GPU
  - `DSV4_HC_PRE`, `DSV4_HC_POST`, `RMS_NORM`, `MUL_MAT_SHARED_SRC1`, `QWEN4_Q8_1_FUSIONS`: `188/188` per GPU
  - `MUL_MAT`, `MUL_MAT_ID` (`type_a=q8_0`, including negative-ID expert skip): `258/258` per GPU
- **Greedy 64-token parity (`--temp 0 -no-cnv`)**: Bit-exact (`EXACT_MATCH=True`) for `kpool` optimization (including multi-ubatch) and for all `Q8_1` producer fusions (`GGML_CUDA_DISABLE_Q8_1_REUSE=0` vs `1`).
- **Perplexity (`llama-perplexity`, `-ctk q8_0 -ctv q8_0 -fa on`, repo docs corpus)**:
  - `-c 4096 -ub 512 --chunks 2`: `KPOOL_OPT` and `Q8_1_REUSE` match reference to all 4 decimals (`8.2928, 5.2953`).
  - `-c 1024 -ub 8 --chunks 1`: Native `FA_MMA_Q8_0` matches converted `FA_MMA_F16` bit-for-bit (`5.4740 +/- 0.81095` on both).
  - `-c 4096 -ub 512 --chunks 4` (16,384 tokens, sparse QSA active): `3.8584 +/- 0.11158` (all optimizations on) vs `3.8810 +/- 0.11197` (all opt-out toggles on) -- within `0.2 sigma`, caused solely by Stream-K `rotate=false` (`nstages=0`) vs `rotate=true` (`nstages=2`) FP16 `VKQ_C` accumulation order.
- **End-to-end server stress**: Verified `llama-server` at `-c 196608` with `mmproj` on `CUDA1`, 3,014-token multi-ubatch prefill, and strict `json_schema` constrained generation (`-bs` lazy grammar + MTP active).

## Recommended Launch Commands

Template scripts are included at the repository root: copy `example.build.ps1` -> `build.ps1` and `example.run.ps1` -> `run.ps1`, then fill in your local CUDA/model paths.

### Profile A: Maximum Decode Speed with MTP (`~112-114 t/s`, 667 MiB free on `CUDA0`, 2.1 GiB free on `CUDA1`)

```powershell
llama-server.exe `
    -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
    --mmproj mmproj-BF16.gguf --mmproj-device CUDA1 `
    -c 196608 -ub 512 -np 1 -ctk q8_0 -ctv q8_0 `
    -ngl 99 -sm layer -dev CUDA1,CUDA0 -ts 48,52 `
    --spec-type draft-mtp -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 128 --spec-draft-n-max 2 `
    -fa on -fit off -lm none -bs `
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

### Profile B: Maximum Prefill Speed & VRAM Headroom without MTP (`~81 t/s`, 1.18 GiB free on `CUDA0`)

```powershell
llama-server.exe `
    -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
    --mmproj mmproj-BF16.gguf --mmproj-device CUDA1 `
    -c 196608 -ub 512 -np 1 -ctk q8_0 -ctv q8_0 `
    -ngl 99 -sm layer -dev CUDA1,CUDA0 -ts 48,52 `
    -fa on -fit off -lm none -bs `
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```
*(Swap `-ts 48,52` for `-ts 44,56` for `~83.7 t/s` short-ctx / `~71.7 t/s` at 131k when desktop VRAM usage on `CUDA0` is light.)*

## Qwen4 GGUF Maintenance (`tools/qwen4-gguf`)

For custom or mixed Qwen4-35B-A3B GGUF variants (which upstream `graft_mtp.py` rejects due to header/whole-file SHA-256 checks), use [tools/qwen4-gguf/qwen4_gguf_tool.py](../tools/qwen4-gguf/qwen4_gguf_tool.py) (see [tools/qwen4-gguf/README.md](../tools/qwen4-gguf/README.md) for all flags):

```powershell
# Inspect MTP precision, built-in engram status, and blk.40.* SHA-256
python tools/qwen4-gguf/qwen4_gguf_tool.py inspect path/to/model.gguf --hash-mtp

# Patch updated MTP in place from Hugging Face (downloads only blk.40.* bytes)
python tools/qwen4-gguf/qwen4_gguf_tool.py graft-mtp path/to/model.gguf --from-hf auto --backup old_mtp.bin

# Strip built-in per_layer_token_embd.weight (~11.5 GB) when using a standalone engram GGUF
python tools/qwen4-gguf/qwen4_gguf_tool.py strip-engram path/to/model.gguf --in-place --staging-dir D:\
```

## Hardware Switching Guide & Caveats

- **Single GPU (e.g. 24-32 GB RTX 3090 / 4090 / 5090)**: Remove `-dev CUDA1,CUDA0 -ts ...` and `--mmproj-device CUDA1`. All CUDA kernels (native `Q8_0` MMA FA, range-mask `lightning_indexer`, persistent `kpool`, parallel `top_k_mask`, `Q8_1` caching & Qwen4 fusions, `mul_mat_vec_q_warp<Q8_0>`, and `-bs` `skip_distributions` / lazy grammar) stay active automatically on 1 GPU.
- **Non-Ada NVIDIA GPUs (`sm_75` Turing, `sm_80`/`sm_86` Ampere, `sm_120` Blackwell)**: Set `$cudaArch = "native"` (or your target arch) in `build.ps1` and rebuild with `.\build.ps1 -reconfigure`. Make sure `q8_0-q8_0` stays in `-DGGML_CUDA_FA_QUANTS`.
- **Windows vs Linux**: Progressive CUDA graph chunking (`GGML_CUDA_GRAPH_CHUNK_SIZE=-1`) targets WDDM submission latency; on Linux, `GGML_CUDA_GRAPH_CHUNK_SIZE=0` (single whole graph) may match or beat it.
- **CUDA-only optimizations**: `fattn-mma-q8.cu`, `mul_mat_vec_q_warp<Q8_0>`, `dsv4-hc` `vec4`, and Qwen4 `Q8_1` fusions target NVIDIA CUDA (`warp_size == 32`, Turing+ MMA); other backends and non-`Q8_0` KV caches fall back cleanly to standard paths.

### Debug & Opt-Out Environment Toggles
- `GGML_CUDA_DISABLE_FA_MMA_Q8_0=1` (disable native `Q8_0` MMA FlashAttention and fall back to `F16` conversion)
- `LLAMA_DISABLE_KPOOL_OPT=1` (disable persistent per-GPU `kpool` table updates via `SET_ROWS`)
- `GGML_CUDA_DISABLE_Q8_1_REUSE=1` (disable `src1_cache` and producer-side `Q8_1` side-outputs)
- `GGML_CUDA_Q8_1_REUSE_STATS=1` (log `src1_cache` hit/miss stats per graph)
- `GGML_CUDA_DISABLE_Q8_0_WARP=1` (disable independent-warp `mul_mat_vec_q_warp<Q8_0, 1>`)
- `GGML_CUDA_DISABLE_FUSION=1` (disable all CUDA graph fusions)
- `GGML_CUDA_GRAPH_CHUNK_SIZE=<N>` (`-1` progressive default, `0` single whole graph, `512` legacy fixed chunks)
