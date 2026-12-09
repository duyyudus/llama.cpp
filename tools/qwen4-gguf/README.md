# Qwen4-35B-A3B GGUF Tool (`qwen4_gguf_tool.py`)

Fork utility for inspecting, grafting updated MTP layers (`blk.40.*`), and stripping built-in engram tables (`per_layer_token_embd.weight`) on Qwen4-35B-A3B GGUF variants (including custom/mixed repacks that cannot be patched by upstream `graft_mtp.py`).

Uses only the Python standard library (automatically uses `huggingface_hub` if installed, falling back to `urllib.request` with `HF_TOKEN` support). When a compiled `ggml-base.dll` / `libggml-base.so` is present in `build/bin`, output GGUFs are also validated through `gguf_init_from_file`.

## Commands

### Inspect a GGUF

Shows GGUF metadata, built-in `per_layer_token_embd.weight` status/size, and `blk.40.*` MTP precision, layout, and optional SHA-256:

```powershell
python tools/qwen4-gguf/qwen4_gguf_tool.py inspect path/to/model.gguf --hash-mtp
```

### Graft Updated MTP (`blk.40.*`)

Fetches only the `blk.40.*` byte range via HTTP Range from `unsloth/Qwen4-35B-A3B-GGUF` (`MTP/mtp-Qwen4-35B-A3B-<prec>.gguf`), or copies from a local donor GGUF.

- **Same MTP precision (fast in-place patch, 0 extra disk space):**

```powershell
# Preview compatibility and byte offsets first
python tools/qwen4-gguf/qwen4_gguf_tool.py graft-mtp path/to/model.gguf --from-hf auto --dry-run

# Patch in place (optionally backing up the old blk.40.* slice)
python tools/qwen4-gguf/qwen4_gguf_tool.py graft-mtp path/to/model.gguf --from-hf auto --backup old_mtp.bin

# Or graft from an already-downloaded local GGUF / standalone MTP file
python tools/qwen4-gguf/qwen4_gguf_tool.py graft-mtp path/to/model.gguf --from-local path/to/donor.gguf
```

- **Change built-in MTP precision (e.g. `Q4_K`/`Q5_K` -> `Q8_0`) and/or strip engram in one pass:**

```powershell
python tools/qwen4-gguf/qwen4_gguf_tool.py graft-mtp path/to/model.gguf `
    --from-hf Q8_0 --strip-engram --in-place --staging-dir D:\
```

### Strip Built-in Engram Table (`per_layer_token_embd.weight`)

Removes the built-in `per_layer_token_embd.weight` table (reclaiming ~11.5 GB on IQ4_NL mixes) when running with a standalone engram GGUF (such as `Qwen4-35B-A3B-engram-Q8_0.gguf_file`).

```powershell
# Preview size savings
python tools/qwen4-gguf/qwen4_gguf_tool.py strip-engram path/to/model.gguf --dry-run

# Strip in place using a staging directory on a drive with enough free space
python tools/qwen4-gguf/qwen4_gguf_tool.py strip-engram path/to/model.gguf --in-place --staging-dir D:\

# Or write to a new file without modifying the original
python tools/qwen4-gguf/qwen4_gguf_tool.py strip-engram path/to/model.gguf --output path/to/model-no-engram.gguf
```

Note: Once stripped, load the model together with your standalone engram GGUF (for example `-m model.gguf -m Qwen4-35B-A3B-engram-Q8_0.gguf_file`).

## Safety & Verification

- **Fast in-place MTP graft:** Requires exact 30-tensor `blk.40.*` layout match (names, order, shapes, quant types, alignment, and contiguous span), `fsync`s the write, and verifies unchanged header SHA-256, unchanged file size, read-back `blk.40.*` SHA-256, and `gguf_init_from_file`.
- **Full rebuild (precision change / engram strip):** Checks free disk space upfront, writes to the output/staging path, verifies full read-back SHA-256 and `gguf_init_from_file`, and for cross-volume `--in-place` swaps keeps the verified staging file intact until the copied target file passes full read-back SHA-256 on the destination drive.
