# Qwen4-35B-A3B on Dual RTX 3090 (SM86)

**377 tok/s fresh coding & 9,538 tok/s 64K prefill in true 8-bit `Q8_0` (`256K` `int8` KV + Vision) on 2× used RTX 3090s over PCIe 3.0 (no NVLink) — and 319–699 tok/s on a single RTX 3090 (`UD-IQ4_XS`, `128K` `int8` KV + CPU Vision).**

This repository contains the patches, reproducible benchmark probes, JSON receipts, and turnkey `Strata` + `llama-swap` launchers behind our SM86 (Ampere / RTX 3090) tuning and empirical evaluation of **Qwen4-35B-A3B**.

<p align="center">
  <img src="assets/cost-vs-speed-3090-overlay.png" alt="Qwen4-35B-A3B Decode Speed vs Hardware Cost with 1x and 2x RTX 3090 Strata SM86 results overlaid on @vinrambone's chart" width="760">
</p>

> **Chart credit:** Base *"Qwen4-35B-A3B: Decode Speed vs Hardware Cost"* scatter plot by **[@vinrambone](https://x.com/vinrambone)** (`n = 50` priced setups, used-market GPU pricing). Overlaid green (`1× RTX 3090`, `$1.7k`) and red (`2× RTX 3090`, `$3.4k`) diamonds plot our verified **Strata SM86** results at exact log-log coordinates.

---

## Headline Results

All production profiles run **100% of MoE experts resident in VRAM**, **CPU-offloaded Vision (`0 MiB` VRAM)**, **`int8` KV cache**, and **greedy `T=0`** unless otherwise noted.

| Profile | GPUs | Quant | Context | Prose | Fresh Code | Code Edit / Think | 64K Prefill (Decode / Recall) | 256K Prefill (Decode / Recall) | Free VRAM |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen4-35b-a3b`** | **1× 3090** | `UD-IQ4_XS` (`19.0 GB`) | `128K` | **216 tok/s** | **319 tok/s** *(363 short)* | **699 tok/s** *(Wide-64 edit)* | **5,380 tok/s** (`274` / `3/3`) | — | `1,445 MiB` *(GPU 0 idle)* |
| **`qwen4-35b-a3b-q8-2gpu`** | **2× 3090** | **True `Q8_0`** (`36.2 GB`) | `256K` | **198.6 tok/s** | **377.4 tok/s** | **452.1 tok/s** *(think math)* | **9,538 tok/s** (`241.6` / `3/3`) | **8,799 tok/s** (`192.4` / `3/3`) | `1,542 / 2,055 MiB` |
| **`qwen4-35b-a3b-looped-q8-2gpu`** | **2× 3090** | **True `Q8_0` + Loop `T=2`** | `256K` | `168.9` (`T=1`) | `167.5` (`T=1`) | `249.6` edit / `99.0` (`T=2`) | **8,059 tok/s** (`+84%` vs `v0.2.26`, `3/3`) | — | `~1.5 GiB` / card |

### Hardware & Thermal Envelope

- **GPUs:** 2× NVIDIA GeForce RTX 3090 (SM86, 24 GiB GDDR6X each, **no NVLink**)
- **Interconnect:** PCIe 3.0 x16 + PCIe 3.0 x8 (no PCIe 4.0/5.0, no P2P NVLink bridge)
- **Power Caps:** `260 W` + `300 W` (quiet, sustained server envelope)
- **Host:** Intel Xeon E5-2690 v4 (14C/28T), 128 GiB DDR4-2133, NVMe storage
- **Thermal Guard:** Strict `< 83°C` abort threshold across all runs — standard production verification peaked at **`50.0°C / 53.6°C`**; sustained 80-minute back-to-back Looped `T=2` coding benchmark peaked at **`80.09°C`** (`0` aborts).

---

<p align="center">
  <img src="assets/qwen4-35b-3090-findings.png" alt="Three empirical findings: KL divergence vs Q8_0, 480-generation 4-way Looped T=2 coding A/B, and SM86 production throughput" width="900">
</p>

---

## Finding 1: Fixing Multi-GPU Deferred DFlash2 on `alesha-pro/Strata` (2-Line Patch)

On `alesha-pro/Strata` `main` (`6328e2f`), single-GPU `UD-IQ4_XS` worked out of the box with deferred DFlash2 + Wide-64 `SuffixDrafter v5`, but 2-GPU `--layer-split 20` (required for True 8-Bit `Q8_0` on dual 24 GiB cards) crashed immediately on decode with:

```text
dflash2: the taps buffer moved after capture
# or CUDA illegal memory access
```

### Root Cause & Fix

In `engine/src/program/generate.cpp` (`lines 24084–24088`), the deferred-draft path passed `ver.tap_dev()` directly into `df2.context(...)` and `df2.draft(...)`. On a single GPU that pointer is contiguous, but under 2-GPU `--layer-split`, the cross-device tap window must be gathered via `df2_win_taps(dfr_n, err)` — just like the non-deferred path already does:

```diff
--- a/engine/src/program/generate.cpp
+++ b/engine/src/program/generate.cpp
@@ -24079,13 +24079,15 @@ int main(int argc, char** argv) {
                     const int kd = sfx.propose(S_look - 1, sbuf.data());
                     const int md = sfx.last_match();
                     const strata::spec::DraftPolicy::Pick pk = kd > 0 ? policy.choose(S_mtp, kd, md) : strata::spec::DraftPolicy::Pick{};
+                    const float* tp_dfr = df2_win_taps(dfr_n, err);
+                    if (tp_dfr == nullptr) { std::printf("ERR %s\n", err.c_str()); return 1; }
                     if (kd > 0 && pk.lookup) {
                         dfr_lookup = true; dfr_T = pk.t; dfr_match = md;
-                        if (!df2.context(ver.tap_dev(), dfr_n, dfr_pos, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
+                        if (!df2.context(tp_dfr, dfr_n, dfr_pos, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                     } else {
                         int32_t dd[strata::core::Dflash2Drafter::kDrafts];
                         float pp[strata::core::Dflash2Drafter::kDrafts];
-                        if (!df2.draft(ver.tap_dev(), dfr_n, dfr_pos, dfr_anchor, dd, pp, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
+                        if (!df2.draft(tp_dfr, dfr_n, dfr_pos, dfr_anchor, dd, pp, err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                         for (size_t i = 0; i < drafts.size() && i < (size_t) strata::core::Dflash2Drafter::kDrafts; ++i) { drafts[i] = dd[i]; dprob[i] = pp[i]; }
                     }
                 }
```

Full patch: [`patches/strata-sm86-2gpu-df2-deferred-taps.patch`](patches/strata-sm86-2gpu-df2-deferred-taps.patch).

With that 2-line patch applied on `6328e2f` (compiled for CUDA SM86 with `STRATA_WINDOW_MAX_T=64` and `STRATA_WITH_LOOP`), True 8-Bit `Q8_0` (`--layer-split 20`) jumps **`+25%` prose** (`198.6 tok/s`) and **`+41%` fresh coding** (`377.4 tok/s`) over `v0.2.26`, passes 3-concurrent FIFO requests, `256K` needle recall (`3/3` at `8,799 tok/s` prefill), and CPU Vision (`0 MiB` VRAM).

---

## Finding 2: 4,995-Token KL Audit vs True 8-Bit `Q8_0` (and the Perplexity Trap)

Should you run `UD-IQ4_XS` (`19.0 GB`) or one of the ultra-compact ISTA-DASLab `GSQ-RCO` 3-bit quants (`IQ3_S` `15.1 GB`, `IQ3_XXS` `14.0 GB`) on a single 24 GiB RTX 3090?

We ran a **4,995-token teacher-forced top-64 KL divergence audit** across 5 distinct domains (`code`, `docs`, `english`, `multilingual`, `agent` — `999` positions each) on identical `Strata 6328e2f` + `Q8_0` PLE weights against **True 8-Bit `Q8_0`** (`benchmarks/results/kl_audit_4995_vs_q8.json`):

| Quant | Size | Top-1 Agree vs `Q8_0` | Mean KL vs `Q8_0` | `p99` KL | Code Top-1 / KL | 10-Prompt Greedy Sim (`Exact`) | 1× 3090 `int8` KV Fit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Q8_0` (Reference)** | `36.2 GB` | `100.00%` | `0.0000` | `0.00` | `100.0% / 0.0000` | `1.000` (`10/10`) | 2× 3090 (`256K`, `~1.8 GiB` free/card) |
| **`UD-IQ4_XS`** | `19.0 GB` | **`90.91%`** | **`0.0832`** (`1.0×`) | **`1.37`** | **`96.7% / 0.0206`** | **`0.890`** (`5/10`) | 1× 3090 (`128K`, `1.4 GiB` free) |
| **`GSQ-RCO-IQ3_S`** (`3.50 bpw`) | `15.1 GB` | `87.97%` | `0.1260` (`+51.6%`) | `1.94` | `94.2% / 0.0405` | `0.658` (`3/10`) | 1× 3090 (`256K`, `4.2 GiB` free, `184.8 tok/s` @ `238K`) |
| **`GSQ-RCO-IQ3_XXS`** (`3.25 bpw`) | `14.0 GB` | `86.91%` | `0.1567` (`+88.5%`) | `2.37` | `94.3% / 0.0525` (**`2.55×`**) | `0.728` (`3/10`) | 1× 3090 (`256K`, `5.2 GiB` free, `232.5 tok/s` @ `238K`) |
| **`GSQ-RCO-IQ3_XXS + cvec`** | `14.0 GB` | `84.92%` | `0.1998` (`+0.043` from `cvec`) | — | — | — | 1× 3090 (`256K`) |

> **Why aggregate perplexity misled (`6.246` vs `6.358`):** On out-of-distribution `agent.txt` logs, the sharper `Q8_0` reference assigns confident probabilities to its top tokens and gets penalized hard on rare OOD tokens (`36.43` PPL), whereas blurrier 3-bit `GSQ-RCO-IQ3_XXS` hedges probability mass across more tokens (`32.72` PPL). That single OOD segment pulled aggregate 5-segment PPL *below* `Q8_0` even though `GSQ-RCO-IQ3_XXS` has **`+88.5%` higher KL divergence overall and `2.55×` higher KL on code**.

**Takeaway:** Keep **`UD-IQ4_XS`** for 1× 3090 daily quality (`128K` `int8` KV), use **`Q8_0`** on 2× 3090 when accuracy matters (`256K` `int8` KV), and reserve **`GSQ-RCO-IQ3_*`** strictly for 1× 3090 `256K` edge cases or high-concurrency batching.

---

## Finding 3: 480-Generation Coding A/B — Looped `T=2` Helps Stock, Hurts Abliterated

Does `Qwen4-35B-A3B-Loop.safetensors` (`T=2` recurrent pass) actually pay for its `~2.7×` decode slowdown on hard coding — and does it compose with weight-baked abliterated checkpoints?

We ran **480 deterministic greedy (`T=0`) generations** across **120 problems** (`30` LiveCodeBench v6 Medium, `30` LiveCodeBench v6 Hard, `60` BigCodeBench-Hard) in **True 8-Bit `Q8_0`** with thinking enabled, graded inside isolated `--network none` containers (`benchmarks/results/coding_ab_120_summary.json`):

| Arm (`Q8_0`, 2× 3090) | Overall (`120`) | LCB v6 Med (`30`) | LCB v6 Hard (`30`) | BigCodeBench-Hard (`60`) | Mean Decode | Wall / Solved | Paired vs `T=1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stock `T=1` (DFlash2)** | `43/120` (`35.8%`) | `20/30` (`66.7%`) | `6/30` (`20.0%`) | `17/60` (`28.3%`) | `282.2 tok/s` | `37.1 s` | baseline |
| **Stock Looped `T=2`** | **`45/120` (`37.5%`)** | **`21/30` (`70.0%`)** | **`9/30` (`30.0%`, `+50%` rel)** | `15/60` (`25.0%`) | `101.6 tok/s` | `94.5 s` | `+10 / -8` (LCB-Hard `+4/-1`) |
| **Abliterated `T=1` (DFlash2)** | **`45/120` (`37.5%`)** | **`21/30` (`70.0%`)** | `8/30` (`26.7%`) | `16/60` (`26.7%`) | `279.9 tok/s` | `38.3 s` | zero `T=1` coding loss |
| **Abliterated Looped `T=2`** | **`37/120` (`30.8%`)** | `18/30` (`60.0%`) | `6/30` (`20.0%`) | `13/60` (`21.7%`) | `101.3 tok/s` | `117.9 s` | **`-8` (`+10/-18`, `p=0.185`)** |

**Takeaways:**
1. **Stock Looped `T=2`** delivers a genuine lift on the hardest algorithmic reasoning (`LCB-Hard 6 → 9/30`, `+50%` relative) while costing `~2.5×` wall-clock per solve. Use `loop_direct_t1=true` so non-thinking turns stay fast (`169 tok/s`) and `T=2` triggers only when thinking is enabled.
2. **Never pair `Loop.safetensors` with weight-baked abliterated checkpoints.** Abliteration shifts the residual stream across layers, putting the looped adapter out-of-distribution and causing a consistent regression across **all three buckets** (`-3` Med, `-2` Hard, `-3` BCB-Hard).
3. If you want uncensored + Looped `T=2`, keep **Stock `Q8_0` weights** and apply the lightweight **`316 KB` runtime refusal-projection control vector** (`--control-vector-scaled qwen4-35b-a3b-cvec-nht.gguf:1.0 --cvec-mode project --control-vector-layer-range 1 39`) — zero extra disk space and aligned base weights (see [`configs/strata-qwen4-cvec-looped-q8-2gpu.sh`](configs/strata-qwen4-cvec-looped-q8-2gpu.sh)).

---

## Finding 4: 5-Engine SM86 Shootout & the `DFlash2 attn_mix.cur` Discovery

Before standardizing on `alesha-pro/Strata`, we benchmarked and patched **five inference engines** on the exact same Dual RTX 3090 rig (`benchmarks/results/sm86_engine_shootout_summary.json`):

- **The `DFlash2 attn_mix.cur` breakthrough:** Early Qwen4-35B-A3B DFlash2 integrations tapped the post-block hidden state instead of the pre-residual `attn_mix.cur` block input. Fixing that single tap lifted **Strata by `+74–85%`** and **`llama.cpp` by `+43–53%`** (draft acceptance jumped from **`34.7% → 83.7%`**). Both patches are preserved in `patches/` (upstream Strata `main` has since integrated the tap fix; our 2-line multi-GPU deferred-taps patch completes it on `6328e2f`).
- **SGLang (`NVFP4 TP=2`):** Required SM86 fixes for PLE `e4m3fn` fallback and QSA Triton compatibility ([`patches/sglang-sm86-ple-e4m3fn-and-qsa-triton.patch`](patches/sglang-sm86-ple-e4m3fn-and-qsa-triton.patch)). Reached **`381–396 tok/s`** single-stream and `203 tok/s` at batch-4 on PCIe 3.0 TP=2, but lacked native GGUF `Q8_0` + CPU Vision + `llama-swap` fast swap ergonomics.
- **NInfer:** Fast `17.4 s` load and `146 tok/s` no-spec after fixing linear rows128 GGUF handling ([`patches/ninfer-qwen4-gguf-linear-rows128.patch`](patches/ninfer-qwen4-gguf-linear-rows128.patch)).
- **`ik_llama.cpp` & `llama.cpp`:** Solid reference baselines (used as our independent `Q8_0` greedy token-similarity oracle), outpaced on SM86 long-context prefill and speculative throughput by `Strata`.

### Included Patches (`patches/`)

| Patch | Upstream Target & Base Revision | Purpose |
| :--- | :--- | :--- |
| [`strata-sm86-2gpu-df2-deferred-taps.patch`](patches/strata-sm86-2gpu-df2-deferred-taps.patch) | `alesha-pro/Strata` `main` (`6328e2f`) | **Required for 2× 3090 `Q8_0`:** gathers cross-GPU tap window via `df2_win_taps()` in deferred DFlash2 path |
| [`strata-v0226-qwen4-dflash2-attn-mix.patch`](patches/strata-v0226-qwen4-dflash2-attn-mix.patch) | `alesha-pro/Strata` `v0.2.26` | Historical reference patch adding Qwen4 `attn_mix.cur` DFlash2 block-input taps (`+74–85%`) |
| [`llamacpp-qwen4exp-dflash2-attn-mix.patch`](patches/llamacpp-qwen4exp-dflash2-attn-mix.patch) | `llama.cpp` `qwen4exp` (`59b7165`) | Fixes Qwen4 DFlash2 block-input tap (`34.7% → 83.7%` acceptance, `+43–53%` decode) |
| [`sglang-sm86-ple-e4m3fn-and-qsa-triton.patch`](patches/sglang-sm86-ple-e4m3fn-and-qsa-triton.patch) | `sglang` PR `#55182` (`b69214f3`) | Enables SM86 (RTX 3090) `NVFP4` PLE `e4m3fn` & QSA Triton execution |
| [`ninfer-qwen4-gguf-linear-rows128.patch`](patches/ninfer-qwen4-gguf-linear-rows128.patch) | `iamwavecut/ninfer-all` PR `#400` (`799b3c7`) | Adds `rows % 128 == 0` guard in `gguf_linear.cpp` for Qwen4 router GEMMs on SM86 |

---

## Finding 5: 2-GPU Continuous Batching (`--replicas 2`) & `1M` Context Fit

For multi-agent workloads on dual RTX 3090s, Strata's `--replicas 2` runs an independent replica on each card with zero PCIe cross-talk (`benchmarks/results/batch_2gpu_and_1m_summary.json`):

### Continuous Batching (`--replicas 2`, `260W / 300W` caps)

| Quant | Concurrency | Context / Slot | KV Cache | Aggregate Decode | Per-Request Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`UD-IQ4_XS`** | `c = 48` | `4K` | `q4_0` | **`941.2 tok/s`** | `20.1 tok/s` |
| **`GSQ-RCO-IQ3_XXS`** | `c = 48` | `4K` | `q4_0` | `898.2 tok/s` | `18.7 tok/s` |
| **`GSQ-RCO-IQ3_XXS`** | `c = 32` | `8K` | `int8` | `818.4 tok/s` | `25.6 tok/s` |
| **`GSQ-RCO-IQ3_XXS`** | `c = 16` | `32K` | `int8` | **`768.8 tok/s`** | `48.9 tok/s` |
| **`GSQ-RCO-IQ3_XXS`** | `c = 8` | `32K` | `int8` | `630.0 tok/s` | `80.7 tok/s` |

### `1M` Context (`1,048,576` tokens) Fit on 2× RTX 3090

Beyond `262,144` native context, pass `--rope-scaling yarn --rope-scale 4`. All three configurations boot and decode cleanly on 48 GiB total VRAM:

| Quant | `1M` KV Cache | VRAM-Resident Experts | Free VRAM | Decode Speed |
| :--- | :---: | :---: | :---: | :---: |
| **`UD-IQ4_XS`** | `int8` | **`100%`** | `3.9 / 5.8 GiB` | **`223 tok/s`** |
| **`Q8_0`** | `q4_0` | `96%` | `~0.5 GiB` | `179 tok/s` |
| **`Q8_0`** | `int8` | `84%` | `~0.5 GiB` | `127 tok/s` |

---

## Quickstart: Build & Run on Your RTX 3090(s)

### 1. Build `alesha-pro/Strata` for SM86 with the 2-GPU Deferred-Taps Fix

```bash
git clone https://github.com/alesha-pro/Strata.git
cd Strata
git checkout 6328e2f
git apply /path/to/qwen4-35b-3090/patches/strata-sm86-2gpu-df2-deferred-taps.patch

cmake -S engine -B build-sm86 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_WINDOW_MAX_T=64 \
  -DSTRATA_WITH_LOOP=ON
cmake --build build-sm86 -j"$(nproc)"
```

*(Install the built `strata` and `strata-vision` binaries plus `terminal/` under `/opt/strata-qwen4-sm86`, or override `STRATA_ROOT` when launching.)*

### 2. Expected `MODELS_DIR` Layout

Place your downloaded GGUFs, drafter packs, and Strata-converted packs under `MODELS_DIR` (default `/models/Qwen4-35B-A3B`):

| Relative Path under `MODELS_DIR` | Used By | Source / How to Obtain |
| :--- | :--- | :--- |
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | `1gpu` profiles | Unsloth `Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` shard 2 provides PLE weights) |
| `qwen4-35b-a3b-UD-IQ4_XS-trunk40.gguf` & `pack-UD-IQ4_XS-trunk40/` | `1gpu` profiles | Built from the `UD-IQ4_XS` GGUF shards using Strata's pack converter (`pack-*/tokenizer/` holds HF tokenizer files) |
| `Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` | `2gpu` profiles | Unsloth `Qwen4-35B-A3B-GGUF` (`Q8_0` shard 2 provides PLE weights) |
| `qwen4-35b-a3b-Q8_0-trunk40.gguf` & `pack-Q8_0-trunk40/` | `2gpu` profiles | Built from the `Q8_0` GGUF shards using Strata's pack converter |
| `mmproj-BF16.gguf` | All profiles | Official / Unsloth Qwen4-35B-A3B vision projector GGUF (`--vision`, CPU-offloaded) |
| `expert-profile.bin` | All profiles | Strata MoE expert hotness profile (`--expert-profile`) |
| `dflash2-q4_0-sel4.pack` | `1gpu` profiles | Qwen4-35B-A3B DFlash2 `Q4_0` drafter pack for Strata (`STRATA_ROOT/terminal/data/draft_vocab.bin` ships with Strata) |
| `dflash2-qwen4-35b-a3b-q8.pack` & `dummy_vocab.bin` | `2gpu` `T=1` profiles | Qwen4-35B-A3B DFlash2 `Q8_0` full-vocab drafter pack (paired with `STRATA_DF2_HEAD=native`) |
| `Qwen4-35B-A3B-Loop.safetensors` | `looped` profiles | Official Qwen4-35B-A3B Looped `T=2` adapter |
| `qwen4-35b-a3b-cvec-nht.gguf` | `cvec` profiles | `alesha-pro` `316 KB` refusal-projection control vector GGUF |

### 3. Run a Launcher Directly or via `llama-swap`

Every script under [`configs/`](configs/) is parameterized via environment variables (`STRATA_ROOT`, `MODELS_DIR`, `PYTHON_BIN`, `HOST`, `PORT`, `GPU_ID` / `GPU_PAIR`) and serializes its Strata JSON config safely via Python `json.dump`:

```bash
# Single RTX 3090: UD-IQ4_XS, 128K int8 KV, DFlash2 + Wide-64 SuffixDrafter, CPU Vision
MODELS_DIR=/models/Qwen4-35B-A3B GPU_ID=0 ./configs/strata-qwen4-1gpu.sh

# Dual RTX 3090: True 8-Bit Q8_0, 256K int8 KV, DFlash2 Q8, CPU Vision
MODELS_DIR=/models/Qwen4-35B-A3B GPU_PAIR="0, 1" ./configs/strata-qwen4-q8-2gpu.sh

# Dual RTX 3090: Looped T=2 True Q8_0 (loop_direct_t1=true)
MODELS_DIR=/models/Qwen4-35B-A3B GPU_PAIR="0, 1" ./configs/strata-qwen4-looped-q8-2gpu.sh
```

For automatic VRAM swapping with an OpenAI-compatible router, adapt [`configs/llama-swap.example.yaml`](configs/llama-swap.example.yaml) — its 1-GPU entries explicitly set `GPU_ID=1` so GPU 0 stays free for a co-resident companion model, while 2-GPU entries are grouped as `exclusive: true`.

### 4. Reproduce Quality & Token-Similarity Probes

```bash
# 5-prompt deterministic functional sanity check (math, logic, LRU cache, strict JSON, bug fix)
python3 benchmarks/quality_probe.py \
  --url http://127.0.0.1:18047 \
  --model qwen4-35b-a3b-q8-2gpu \
  --arm strata-q8-2gpu \
  --out /tmp/quality_q8.json

# 48 teacher-forced checkpoints + 10 greedy rollouts vs reference arm
python3 benchmarks/token_similarity_probe.py run \
  --url http://127.0.0.1:18047 \
  --model qwen4-35b-a3b-q8-2gpu \
  --arm ref-q8 \
  --out /tmp/sim_q8.json

python3 benchmarks/token_similarity_probe.py compare \
  --ref /tmp/sim_q8.json \
  --cands /tmp/sim_iq4xs.json
```

---

## Repository Structure

```text
qwen4-35b-3090/
├── assets/
│   ├── cost-vs-speed-3090-overlay.png     # Our 1x/2x 3090 results plotted on @vinrambone's chart
│   └── qwen4-35b-3090-findings.png        # 3-panel summary (KL audit, Coding A/B, SM86 speeds)
├── benchmarks/
│   ├── quality_probe.py                   # 5-prompt deterministic coding/math/JSON verifier
│   ├── token_similarity_probe.py          # Teacher-forced top-20 KL/JS + greedy rollout probe
│   └── results/
│       ├── batch_2gpu_and_1m_summary.json
│       ├── coding_ab_120_summary.json
│       ├── kl_audit_4995_vs_q8.json
│       └── sm86_engine_shootout_summary.json
├── configs/
│   ├── llama-swap.example.yaml            # 6-profile llama-swap router config
│   ├── strata-qwen4-1gpu.sh               # 1x 3090 UD-IQ4_XS (128K, Wide-64 + DFlash2)
│   ├── strata-qwen4-cvec-1gpu.sh          # 1x 3090 UD-IQ4_XS + 316 KB refusal-projection cvec
│   ├── strata-qwen4-q8-2gpu.sh            # 2x 3090 True Q8_0 (256K, DFlash2 Q8)
│   ├── strata-qwen4-cvec-q8-2gpu.sh       # 2x 3090 True Q8_0 + cvec
│   ├── strata-qwen4-looped-q8-2gpu.sh     # 2x 3090 Looped T=2 True Q8_0 (loop_direct_t1=true)
│   └── strata-qwen4-cvec-looped-q8-2gpu.sh
├── patches/
│   ├── strata-sm86-2gpu-df2-deferred-taps.patch
│   ├── strata-v0226-qwen4-dflash2-attn-mix.patch
│   ├── llamacpp-qwen4exp-dflash2-attn-mix.patch
│   ├── sglang-sm86-ple-e4m3fn-and-qsa-triton.patch
│   └── ninfer-qwen4-gguf-linear-rows128.patch
├── LICENSE
└── README.md
```

---

## Credits & Acknowledgments

- **[@vinrambone](https://x.com/vinrambone)** — Creator of the base *"Qwen4-35B-A3B: Decode Speed vs Hardware Cost"* scatter plot reused with attribution in `assets/cost-vs-speed-3090-overlay.png`.
- **[alesha-pro/Strata](https://github.com/alesha-pro/Strata)** — High-throughput hybrid GDN + QSA inference engine, DFlash2 speculative decoding, Wide-64 `SuffixDrafter`, Looped `T=2` support, and the `316 KB` refusal-projection control vector.
- **Qwen Team** — Qwen4-35B-A3B architecture, weights, and `Loop.safetensors` adapter.
- **Unsloth** (`UD-IQ4_XS`), **ISTA-DASLab** (`GSQ-RCO`), **llama.cpp**, **SGLang**, **NInfer**, and **llama-swap** communities.

## License

MIT — see [`LICENSE`](LICENSE). The base scatter plot underneath `assets/cost-vs-speed-3090-overlay.png` remains credited to `@vinrambone`.
