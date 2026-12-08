#!/usr/bin/env bash
# Qwen4-35B-A3B + 316 KB refusal-projection control vector on 1x RTX 3090 (UD-IQ4_XS, 128K int8 KV)
# Reuses stock UD-IQ4_XS weights (zero extra disk space for weights).
set -euo pipefail

STRATA_ROOT="${STRATA_ROOT:-/opt/strata-qwen4-sm86}"
MODELS_DIR="${MODELS_DIR:-/models/Qwen4-35B-A3B}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18054}"
GPU_ID="${GPU_ID:-0}"
CFG="${CFG_PATH:-/tmp/strata-qwen4-cvec-1gpu.json}"

export LANG=C.UTF-8
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export STRATA_NO_ARENA_THP=1
export STRATA_GDN_SPLIT=16
export STRATA_MOE_SH9=0
export STRATA_ROOT MODELS_DIR CFG GPU_ID

"$PYTHON_BIN" - <<'PY'
import json, os

root = os.environ["STRATA_ROOT"]
models = os.environ["MODELS_DIR"]
cfg = {
    "exe": f"{root}/bin/strata",
    "cwd": f"{root}/terminal",
    "tokenizer": f"{models}/pack-UD-IQ4_XS-trunk40/tokenizer",
    "model_name": "qwen4-35b-a3b-cvec",
    "split_engine_note": "qwen4-dflash2",
    "gpu": [int(os.environ["GPU_ID"])],
    "layer_split": "off",
    "log": "/tmp/strata-qwen4-cvec-1gpu.engine.log",
    "vision": {
        "exe": f"{root}/bin/strata-vision",
        "mmproj": f"{models}/mmproj-BF16.gguf",
        "model": f"{models}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf",
        "gpu": False,
        "threads": 8,
    },
    "env": {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "STRATA_NO_ARENA_THP": "1",
        "STRATA_GDN_SPLIT": "16",
        "STRATA_MOE_SH9": "0",
    },
    "args": [
        "--pack", f"{models}/pack-UD-IQ4_XS-trunk40",
        "--native", f"{models}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf",
        "--native-dense-gguf", f"{models}/qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf",
        "--ple-gguf", f"{models}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "--ple-io", "ram",
        "--expert-profile", f"{models}/expert-profile.bin",
        "--expert-cache", "auto",
        "--prefill", "2048",
        "--max-context", "131072",
        "--kv", "int8",
        "--vram-reserve-mib", "512",
        "--vision",
        "--control-vector-scaled", f"{models}/qwen4-35b-a3b-cvec-nht.gguf:1.0",
        "--cvec-mode", "project",
        "--control-vector-layer-range", "1", "39",
        "--draft", "dflash2",
        "--draft-model", f"{models}/dflash2-q4_0-sel4.pack",
        "--draft-tap", "block-input",
        "--draft-fallback", "none",
        "--mtp-draft-vocab", f"{root}/terminal/data/draft_vocab.bin",
        "--spec", "8",
        "--draft-cap", "64",
        "--lookup-max-t", "64",
        "--lookup-sizes", "16,32,48,64",
        "--draft-conf", "0.35",
    ],
}
with open(os.environ["CFG"], "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY

exec "$PYTHON_BIN" "$STRATA_ROOT/terminal/serve/server.py" \
  --engine strata \
  --config "$CFG" \
  --tokenizer "$MODELS_DIR/pack-UD-IQ4_XS-trunk40/tokenizer" \
  --host "$HOST" \
  --port "$PORT" \
  --no-api-key
