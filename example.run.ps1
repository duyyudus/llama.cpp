# Copy to run.ps1 and set $models to your local GGUF directory.
# Asymmetric dual-GPU note: `-dev CUDA1,CUDA0 -ts 48,52` places light early layers + mmproj on CUDA1
# and heavy late layers + lm_head + MTP (blk.40) on the faster primary CUDA0.
# Single-GPU users: remove `-dev CUDA1,CUDA0 -ts 48,52` and `--mmproj-device CUDA1`.
# For maximum prefill speed & VRAM headroom (~81 t/s, 1.18 GiB free on CUDA0), remove the `--spec-*` and `-ctkd`/`-ctvd` flags.

$cuda = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5" }
$env:PATH = "$cuda\bin\x64;$cuda\bin;$env:PATH"

$models = "C:\path\to\models\Qwen4-35B-A3B-UD-Q4_K_XL"

& "$PSScriptRoot\build\bin\llama-server.exe" `
    -m "$models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" `
    --mmproj "$models\mmproj-BF16.gguf" --mmproj-device CUDA1 `
    --alias Qwen4-35B-A3B-UD-Q4_K_XL `
    -c 196608 -ub 512 -np 1 -ctk q8_0 -ctv q8_0 `
    -ngl 99 -sm layer -dev CUDA1,CUDA0 -ts 48,52 `
    --spec-type draft-mtp -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 128 --spec-draft-n-max 2 `
    -fa on -fit off -lm none -bs `
    --ctx-checkpoints 6 --slot-prompt-similarity 0.9 `
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 `
    --host 127.0.0.1 --port 8001 @args
