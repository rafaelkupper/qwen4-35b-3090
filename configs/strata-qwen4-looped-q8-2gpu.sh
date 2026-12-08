#!/usr/bin/env bash
# Qwen4-35B-A3B Looped T=2 True 8-Bit Q8_0 on 2x RTX 3090 (layer-split 20, 256K int8 KV, CPU Vision)
# Uses loop_direct_t1=true: T=2 recurrent pass when thinking is ON, fast T=1 when thinking is OFF.
set -euo pipefail

STRATA_ROOT="${STRATA_ROOT:-/opt/strata-qwen4-sm86}"
MODELS_DIR="${MODELS_DIR:-/models/Qwen4-35B-A3B}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18048}"
GPU_PAIR="${GPU_PAIR:-0, 1}"
CFG="${CFG_PATH:-/tmp/strata-qwen4-looped-q8-2gpu.json}"

export LANG=C.UTF-8
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_NO_ARENA_THP=1

export STRATA_ROOT MODELS_DIR CFG GPU_PAIR

"$PYTHON_BIN" - <<'PY'
import json, os

root = os.environ["STRATA_ROOT"]
models = os.environ["MODELS_DIR"]
cfg = {
    "exe": f"{root}/bin/strata",
    "cwd": f"{root}/terminal",
    "tokenizer": f"{models}/pack-Q8_0-trunk40/tokenizer",
    "model_name": "qwen4-35b-a3b-looped-q8-2gpu",
    "split_engine_note": "qwen4-looped",
    "gpu": [int(x.strip()) for x in os.environ["GPU_PAIR"].split(",") if x.strip()],
    "layer_split": "20",
    "loop_direct_t1": True,
    "log": "/tmp/strata-qwen4-looped-q8-2gpu.engine.log",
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
        "--spec", "2",
        "--loop-adapter", f"{models}/Qwen4-35B-A3B-Loop.safetensors",
        "--loop-passes", "2",
        "--loop-coda", "universal",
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
