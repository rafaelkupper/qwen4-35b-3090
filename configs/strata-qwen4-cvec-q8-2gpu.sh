#!/usr/bin/env bash
# Qwen4-35B-A3B True 8-Bit Q8_0 + 316 KB refusal-projection control vector on 2x RTX 3090 (256K int8 KV)
# Requires Strata built with patches/strata-sm86-2gpu-df2-deferred-taps.patch.
set -euo pipefail

STRATA_ROOT="${STRATA_ROOT:-/opt/strata-qwen4-sm86}"
MODELS_DIR="${MODELS_DIR:-/models/Qwen4-35B-A3B}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18055}"
GPU_PAIR="${GPU_PAIR:-0, 1}"
CFG="${CFG_PATH:-/tmp/strata-qwen4-cvec-q8-2gpu.json}"

export LANG=C.UTF-8
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_NO_ARENA_THP=1
export STRATA_DF2_HEAD=native
export STRATA_ROOT MODELS_DIR CFG GPU_PAIR

"$PYTHON_BIN" - <<'PY'
import json, os

root = os.environ["STRATA_ROOT"]
models = os.environ["MODELS_DIR"]
cfg = {
    "exe": f"{root}/bin/strata",
    "cwd": f"{root}/terminal",
    "tokenizer": f"{models}/pack-Q8_0-trunk40/tokenizer",
    "model_name": "qwen4-35b-a3b-cvec-q8-2gpu",
    "split_engine_note": "qwen4-dflash2",
    "gpu": [int(x.strip()) for x in os.environ["GPU_PAIR"].split(",") if x.strip()],
    "layer_split": "20",
    "log": "/tmp/strata-qwen4-cvec-q8-2gpu.engine.log",
    "vision": {
        "exe": f"{root}/bin/strata-vision",
        "mmproj": f"{models}/mmproj-BF16.gguf",
        "model": f"{models}/qwen4-35b-a3b-Q8_0-trunk40.gguf",
        "gpu": False,
        "threads": 8,
    },
    "env": {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "STRATA_NO_ARENA_THP": "1",
        "STRATA_DF2_HEAD": "native",
    },
    "args": [
        "--pack", f"{models}/pack-Q8_0-trunk40",
        "--native", f"{models}/qwen4-35b-a3b-Q8_0-trunk40.gguf",
        "--native-dense-gguf", f"{models}/qwen4-35b-a3b-Q8_0-trunk40.gguf",
        "--ple-gguf", f"{models}/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
        "--ple-io", "ram",
        "--expert-profile", f"{models}/expert-profile.bin",
        "--expert-cache", "auto",
        "--prefill", "4096",
        "--max-context", "262144",
        "--kv", "int8",
        "--vram-reserve-mib", "512",
        "--vision",
        "--control-vector-scaled", f"{models}/qwen4-35b-a3b-cvec-nht.gguf:1.0",
        "--cvec-mode", "project",
        "--control-vector-layer-range", "1", "39",
        "--draft", "dflash2",
        "--draft-model", f"{models}/dflash2-qwen4-35b-a3b-q8.pack",
        "--draft-tap", "block-input",
        "--draft-fallback", "none",
        "--mtp-draft-vocab", f"{models}/dummy_vocab.bin",
        "--spec", "8",
        "--draft-cap", "8",
        "--draft-conf", "0.35",
    ],
}
with open(os.environ["CFG"], "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY

exec "$PYTHON_BIN" "$STRATA_ROOT/terminal/serve/server.py" \
  --engine strata \
  --config "$CFG" \
  --tokenizer "$MODELS_DIR/pack-Q8_0-trunk40/tokenizer" \
  --host "$HOST" \
  --port "$PORT" \
  --no-api-key
