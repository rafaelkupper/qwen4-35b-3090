#!/usr/bin/env python3
"""
Token-level similarity, KL-divergence, and greedy exact-match probe for Qwen4-35B-A3B.

Runs two complementary checks against any OpenAI-compatible server (llama.cpp, Strata, SGLang):
  Part A (Teacher-Forced Next-Token Distribution, 48 checkpoints across 4 domains):
    Calls /v1/completions with max_tokens=1, temperature=0.0, logprobs=20 on 48 fixed prefixes
    sliced from reference code, math, prose, and JSON passages. Avoids autoregressive drift and
    directly measures Top-1 agreement, Top-5 overlap, KL(P_ref || P_test), JS divergence, and
    ground-truth next-token NLL / perplexity.
  Part B (Autoregressive Greedy Rollouts, 10 diverse prompts):
    Calls /v1/chat/completions with temperature=0.0, top_p=1.0, seed=42, max_tokens=160 and
    records full outputs + completion tokens for exact-match, first-divergence, and token-ID
    SequenceMatcher comparison against baseline.
"""

import argparse
import difflib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

# 4 reference passages (used to create 48 teacher-forced prefix checkpoints)
PASSAGES = {
    "code": (
        "from collections import OrderedDict\n"
        "import threading\n"
        "import time\n\n"
        "class TTLCache:\n"
        "    def __init__(self, maxsize: int = 256, default_ttl: float = 60.0):\n"
        "        self._maxsize = maxsize\n"
        "        self._default_ttl = default_ttl\n"
        "        self._lock = threading.RLock()\n"
        "        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()\n\n"
        "    def get(self, key: str):\n"
        "        now = time.monotonic()\n"
        "        with self._lock:\n"
        "            item = self._store.get(key)\n"
        "            if item is None:\n"
        "                return None\n"
        "            value, expires_at = item\n"
        "            if now >= expires_at:\n"
        "                del self._store[key]\n"
        "                return None\n"
        "            self._store.move_to_end(key)\n"
        "            return value\n"
    ),
    "math": (
        "Problem: A dual-GPU workstation has two 24 GB graphics cards. "
        "GPU 0 has 1.5 GB occupied by background containers and GPU 1 has 0.8 GB occupied. "
        "A quantized mixture-of-experts model needs 21.4 GB of weights plus 12 KB per token of KV cache.\n"
        "Solution:\n"
        "1. Free VRAM on GPU 0 is 24.0 - 1.5 = 22.5 GB.\n"
        "2. Free VRAM on GPU 1 is 24.0 - 0.8 = 23.2 GB.\n"
        "3. Total available VRAM across both cards is 22.5 + 23.2 = 45.7 GB.\n"
        "4. After loading 21.4 GB of model weights, 45.7 - 21.4 = 24.3 GB remains for KV cache and activations.\n"
        "5. At 12 KB per token, 24.3 GB supports well over 262,144 context tokens without spilling to host RAM.\n"
    ),
    "prose": (
        "Hybrid sequence models combine linear recurrent layers such as Gated DeltaNet with periodic "
        "full or block-sparse attention layers to decouple memory bandwidth from context length. "
        "During autoregressive decoding, standard transformers must stream the entire key-value cache "
        "for every layer on every generated token, making memory bandwidth the primary bottleneck. "
        "By replacing three-quarters of attention layers with constant-state delta-rule recurrences "
        "and restricting the remaining attention layers to sparse top-k blocks, total KV traffic drops "
        "by more than an order of magnitude while preserving needle-in-a-haystack retrieval accuracy.\n"
    ),
    # Fixed synthetic JSON benchmark fixture (keep verbatim for cross-run comparability)
    "json": (
        '{\n'
        '  "cluster": "dual-3090-workstation",\n'
        '  "gpus": [\n'
        '    {"index": 0, "model": "RTX 3090 (GPU 0)", "vram_gb": 24, "power_limit_w": 300, "pcie": "3.0 x8"},\n'
        '    {"index": 1, "model": "RTX 3090 (GPU 1)", "vram_gb": 24, "power_limit_w": 260, "pcie": "3.0 x16"}\n'
        '  ],\n'
        '  "architecture": {\n'
        '    "model": "Qwen4-35B-A3B",\n'
        '    "layers": 40,\n'
        '    "gdn_layers": 30,\n'
        '    "qsa_layers": 10,\n'
        '    "experts_total": 256,\n'
        '    "experts_active": 8\n'
        '  }\n'
        '}\n'
    ),
}

GREEDY_PROMPTS = [
    ("code_bsearch", "Fix the bug in this Python binary search and return ONLY a Python code block:\n```python\ndef bsearch(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid\n        else: hi = mid\n    return -1\n```"),
    ("code_lru", "Write a concise Python class `TTLLRUCache(capacity=128)` with `get(key)` and `put(key, value, ttl=60.0)` using `OrderedDict` and `time.monotonic()`. Output ONLY a Python code block."),
    ("code_sql", "Write a single PostgreSQL query to find the top 3 customers by total order amount in the last 30 days from tables `customers(id, name)` and `orders(id, customer_id, amount, created_at)`. Output ONLY a SQL code block."),
    ("math_vram", "A cluster has 14 nodes: 3 nodes have 4 GPUs of 16 GB each, and the rest have 2 GPUs of 24 GB each. If 12% of total VRAM is reserved for KV cache, how many GB remain for weights? Show brief steps and end with `ANSWER: <number>`."),
    ("math_throughput", "An inference server processes 62,540 prompt tokens at 8,810 tok/s, then generates 256 tokens at 200 tok/s. What is the total request latency in seconds, rounded to 2 decimal places? Show steps and end with `ANSWER: <number>`."),
    ("logic_engines", "Alice, Bob, and Carol each use a different engine: Strata, SGLang, or llama.cpp. Alice does not use SGLang. Carol does not use Strata or llama.cpp. Bob does not use Strata. Reply with ONLY: `Alice=<engine>, Bob=<engine>, Carol=<engine>`."),
    ("json_schema", "Output ONLY valid minified JSON (no markdown) with keys: model='Qwen4-35B-A3B', layers=40, gdn_layers=30, qsa_layers=10, experts={total:256, active:8, shared:1}."),
    ("prose_hybrid", "In exactly 3 concise sentences, explain why hybrid Gated DeltaNet + sparse attention models achieve higher long-context throughput than pure dense transformers."),
    ("prose_spec", "In exactly 3 concise sentences, explain how speculative decoding preserves the target model's output distribution while reducing decode latency."),
    ("factual_cuda", "List the exact compute capability (SM version) of NVIDIA RTX 3090, RTX 4090, and H100 as three bullet points (`- GPU: SMxx`) with no extra text."),
]


def http_post(url: str, payload: dict, timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_checkpoints() -> list[dict]:
    """Create 48 deterministic prefix checkpoints (12 per passage) on clean word/punct boundaries."""
    cps = []
    for domain, text in PASSAGES.items():
        # Split into spans so every checkpoint lands cleanly after a space/newline/delimiter
        matches = list(re.finditer(r"\S+\s*", text))
        n = len(matches)
        # Pick 12 evenly spaced positions between 20% and 92% of the passage
        indices = sorted(set(int(round(0.20 * n + i * (0.72 * n) / 11.0)) for i in range(12)))
        for idx_i, tok_idx in enumerate(indices[:12]):
            cut = matches[tok_idx].start()
            prefix = text[:cut]
            next_span = text[cut:cut + 24]
            cps.append({
                "id": f"{domain}_{idx_i:02d}",
                "domain": domain,
                "prefix": prefix,
                "ground_truth_next": next_span,
            })
    return cps


def extract_top_logprobs(resp: dict) -> tuple[str | None, dict[str, float]]:
    """Normalize top_logprobs across OpenAI legacy /v1/completions, llama.cpp, Strata, and SGLang."""
    choices = resp.get("choices") or []
    if not choices:
        return None, {}
    c0 = choices[0]
    text = c0.get("text")
    if text is None and isinstance(c0.get("message"), dict):
        text = c0["message"].get("content", "")
    lp_obj = c0.get("logprobs")
    if not isinstance(lp_obj, dict):
        return text, {}

    # Format 1: OpenAI legacy completions: {"tokens": [...], "token_logprobs": [...], "top_logprobs": [{tok: lp}, ...]}
    tlp = lp_obj.get("top_logprobs")
    if isinstance(tlp, list) and tlp and isinstance(tlp[0], dict):
        first = tlp[0]
        # Could be {token_str: logprob_float}
        if first and all(isinstance(v, (int, float)) for v in first.values()):
            tok = (lp_obj.get("tokens") or [text])[0]
            return tok, {str(k): float(v) for k, v in first.items()}

    # Format 2: OpenAI chat / llama.cpp completions: {"content": [{"token": ..., "logprob": ..., "top_logprobs": [{"token": ..., "logprob": ...}]}]}
    content = lp_obj.get("content")
    if isinstance(content, list) and content and isinstance(content[0], dict):
        c_first = content[0]
        tok = c_first.get("token", text)
        out = {}
        if "token" in c_first and isinstance(c_first.get("logprob"), (int, float)):
            out[str(c_first["token"])] = float(c_first["logprob"])
        for entry in c_first.get("top_logprobs") or []:
            if isinstance(entry, dict) and "token" in entry and isinstance(entry.get("logprob"), (int, float)):
                out[str(entry["token"])] = float(entry["logprob"])
        return tok, out

    return text, {}


def probe_server(url: str, model: str, arm: str, reasoning_off: bool, out_path: str):
    base = url.rstrip("/")
    checkpoints = build_checkpoints()
    print(f"[{arm}] Running Part A: {len(checkpoints)} teacher-forced next-token checkpoints...", flush=True)

    tf_results = []
    comp_ok = 0
    lp_ok = 0
    t0 = time.time()
    for cp in checkpoints:
        payload = {
            "model": model,
            "prompt": cp["prefix"],
            "max_tokens": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "logprobs": 20,
        }
        try:
            resp = http_post(f"{base}/v1/completions", payload, timeout=60)
            tok, top_lp = extract_top_logprobs(resp)
            comp_ok += 1
            if top_lp:
                lp_ok += 1
            tf_results.append({
                "id": cp["id"],
                "domain": cp["domain"],
                "ground_truth_next": cp["ground_truth_next"],
                "top1_token": tok,
                "top_logprobs": top_lp,
            })
        except Exception as e:
            tf_results.append({
                "id": cp["id"],
                "domain": cp["domain"],
                "ground_truth_next": cp["ground_truth_next"],
                "error": str(e),
                "top1_token": None,
                "top_logprobs": {},
            })
    tf_s = round(time.time() - t0, 2)
    print(f"[{arm}] Part A done in {tf_s}s: completions_ok={comp_ok}/{len(checkpoints)}, logprobs_ok={lp_ok}/{len(checkpoints)}", flush=True)

    print(f"[{arm}] Running Part B: {len(GREEDY_PROMPTS)} greedy autoregressive rollouts...", flush=True)
    rollouts = []
    t1 = time.time()
    for pid, prompt in GREEDY_PROMPTS:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 160,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "logprobs": True,
            "top_logprobs": 5,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if reasoning_off:
            payload["reasoning_effort"] = "none"
        try:
            resp = http_post(f"{base}/v1/chat/completions", payload, timeout=120)
            c0 = (resp.get("choices") or [{}])[0]
            msg = c0.get("message") or {}
            content = msg.get("content") or ""
            # Also save token-level logprobs if returned
            lp_tokens = []
            lp_obj = c0.get("logprobs")
            if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list):
                for item in lp_obj["content"]:
                    if isinstance(item, dict):
                        lp_tokens.append({
                            "token": item.get("token"),
                            "logprob": item.get("logprob"),
                        })
            rollouts.append({
                "id": pid,
                "text": content,
                "usage": resp.get("usage"),
                "lp_tokens": lp_tokens,
            })
        except Exception as e:
            # Retry without logprobs in case an engine rejects chat logprobs
            payload.pop("logprobs", None)
            payload.pop("top_logprobs", None)
            try:
                resp = http_post(f"{base}/v1/chat/completions", payload, timeout=120)
                c0 = (resp.get("choices") or [{}])[0]
                msg = c0.get("message") or {}
                rollouts.append({
                    "id": pid,
                    "text": msg.get("content") or "",
                    "usage": resp.get("usage"),
                    "lp_tokens": [],
                    "note": f"retried without logprobs ({e})",
                })
            except Exception as e2:
                rollouts.append({"id": pid, "text": "", "error": str(e2), "lp_tokens": []})
    ro_s = round(time.time() - t1, 2)
    print(f"[{arm}] Part B done in {ro_s}s: {sum(1 for r in rollouts if r.get('text'))}/{len(GREEDY_PROMPTS)} non-empty", flush=True)

    result = {
        "arm": arm,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "teacher_forced_s": tf_s,
        "rollouts_s": ro_s,
        "completions_ok": comp_ok,
        "logprobs_ok": lp_ok,
        "teacher_forced": tf_results,
        "rollouts": rollouts,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[{arm}] Saved {out_path}", flush=True)


def norm_probs(top_lp: dict[str, float]) -> dict[str, float]:
    if not top_lp:
        return {}
    m = max(top_lp.values())
    exps = {k: math.exp(v - m) for k, v in top_lp.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()} if s > 0 else {}


def kl_and_js(p_lp: dict[str, float], q_lp: dict[str, float], eps: float = 1e-6) -> tuple[float, float]:
    """Compute truncated-support KL(P || Q) and JS(P || Q) on the union of top-20 tokens."""
    if not p_lp or not q_lp:
        return float("nan"), float("nan")
    p = norm_probs(p_lp)
    q = norm_probs(q_lp)
    vocab = set(p.keys()) | set(q.keys())
    # Smooth missing tail tokens conservatively
    p_s = {k: p.get(k, eps) for k in vocab}
    q_s = {k: q.get(k, eps) for k in vocab}
    sp, sq = sum(p_s.values()), sum(q_s.values())
    p_s = {k: v / sp for k, v in p_s.items()}
    q_s = {k: v / sq for k, v in q_s.items()}
    kl = sum(p_s[k] * math.log(p_s[k] / q_s[k]) for k in vocab)
    m = {k: 0.5 * (p_s[k] + q_s[k]) for k in vocab}
    js = 0.5 * sum(p_s[k] * math.log(p_s[k] / m[k]) for k in vocab) + \
         0.5 * sum(q_s[k] * math.log(q_s[k] / m[k]) for k in vocab)
    return kl, js


def tokenize_text(text: str, tok_obj=None) -> list:
    if tok_obj is not None:
        return tok_obj.encode(text).ids
    # Clean fallback word+punct tokenizer
    return re.findall(r"\w+|[^\w\s]|\n", text)


def compare_pair(ref: dict, cand: dict, tok_obj=None) -> dict:
    # Part A: Teacher-forced comparison
    ref_tf = {x["id"]: x for x in ref.get("teacher_forced", [])}
    cand_tf = {x["id"]: x for x in cand.get("teacher_forced", [])}
    tf_n = 0
    top1_hits = 0
    top1_in_top5 = 0
    top5_jacc = []
    kls = []
    jss = []
    gt_nll_ref = []
    gt_nll_cand = []

    for cid, r in ref_tf.items():
        c = cand_tf.get(cid)
        if not c or r.get("top1_token") is None or c.get("top1_token") is None:
            continue
        tf_n += 1
        rt = r["top1_token"]
        ct = c["top1_token"]
        if rt == ct:
            top1_hits += 1
        rlp = r.get("top_logprobs") or {}
        clp = c.get("top_logprobs") or {}
        if rlp and clp:
            r_top5 = [k for k, _ in sorted(rlp.items(), key=lambda kv: -kv[1])[:5]]
            c_top5 = [k for k, _ in sorted(clp.items(), key=lambda kv: -kv[1])[:5]]
            if rt in c_top5:
                top1_in_top5 += 1
            inter = len(set(r_top5) & set(c_top5))
            union = len(set(r_top5) | set(c_top5))
            top5_jacc.append(inter / union if union else 0.0)
            kl, js = kl_and_js(rlp, clp)
            if not math.isnan(kl):
                kls.append(kl)
                jss.append(js)
            # Ground-truth token logprob if the prefix ground-truth starts with a token in top-20
            gt = r["ground_truth_next"]
            best_r = [v for k, v in rlp.items() if k and gt.startswith(k)]
            best_c = [v for k, v in clp.items() if k and gt.startswith(k)]
            if best_r and best_c:
                gt_nll_ref.append(-max(best_r))
                gt_nll_cand.append(-max(best_c))

    # Part B: Greedy rollout comparison
    ref_ro = {x["id"]: x for x in ref.get("rollouts", [])}
    cand_ro = {x["id"]: x for x in cand.get("rollouts", [])}
    ro_n = 0
    exact_ro = 0
    seq_sims = []
    prefix_ratios = []
    first_divs = []
    per_prompt = {}

    for pid, r in ref_ro.items():
        c = cand_ro.get(pid)
        if not c:
            continue
        rt = (r.get("text") or "").strip()
        ct = (c.get("text") or "").strip()
        if not rt or not ct:
            continue
        ro_n += 1
        rtoks = tokenize_text(rt, tok_obj)
        ctoks = tokenize_text(ct, tok_obj)
        is_exact = (rt == ct)
        if is_exact:
            exact_ro += 1
        sim = difflib.SequenceMatcher(None, rtoks, ctoks).ratio()
        seq_sims.append(sim)
        # First divergence index
        lcp = 0
        for a, b in zip(rtoks, ctoks):
            if a == b:
                lcp += 1
            else:
                break
        denom = max(len(rtoks), len(ctoks), 1)
        prefix_ratios.append(lcp / denom)
        first_divs.append(lcp)
        per_prompt[pid] = {
            "exact": is_exact,
            "tok_sim": round(sim, 4),
            "lcp_toks": lcp,
            "ref_toks": len(rtoks),
            "cand_toks": len(ctoks),
        }

    return {
        "ref_arm": ref["arm"],
        "cand_arm": cand["arm"],
        "tf_count": tf_n,
        "tf_top1_agree_pct": round(100.0 * top1_hits / tf_n, 2) if tf_n else None,
        "tf_ref_top1_in_cand_top5_pct": round(100.0 * top1_in_top5 / len(top5_jacc), 2) if top5_jacc else None,
        "tf_top5_jaccard": round(sum(top5_jacc) / len(top5_jacc), 4) if top5_jacc else None,
        "tf_mean_kl": round(sum(kls) / len(kls), 5) if kls else None,
        "tf_median_kl": round(sorted(kls)[len(kls) // 2], 5) if kls else None,
        "tf_mean_js": round(sum(jss) / len(jss), 5) if jss else None,
        "tf_gt_nll_ref": round(sum(gt_nll_ref) / len(gt_nll_ref), 4) if gt_nll_ref else None,
        "tf_gt_nll_cand": round(sum(gt_nll_cand) / len(gt_nll_cand), 4) if gt_nll_cand else None,
        "ro_count": ro_n,
        "ro_exact_match": f"{exact_ro}/{ro_n}",
        "ro_mean_tok_sim": round(sum(seq_sims) / len(seq_sims), 4) if seq_sims else None,
        "ro_mean_prefix_pct": round(100.0 * sum(prefix_ratios) / len(prefix_ratios), 1) if prefix_ratios else None,
        "ro_mean_lcp_toks": round(sum(first_divs) / len(first_divs), 1) if first_divs else None,
        "per_prompt": per_prompt,
    }


def run_compare(ref_path: str, cand_paths: list[str], tokenizer_json: str | None, out_path: str | None):
    tok_obj = None
    if tokenizer_json and os.path.exists(tokenizer_json):
        try:
            from tokenizers import Tokenizer
            tok_obj = Tokenizer.from_file(tokenizer_json)
            print(f"Loaded exact HF tokenizer from {tokenizer_json}")
        except Exception as e:
            print(f"Tokenizer fallback (tokenizers lib unavailable: {e})")

    ref = json.load(open(ref_path))
    rows = []
    for cp in cand_paths:
        cand = json.load(open(cp))
        rows.append(compare_pair(ref, cand, tok_obj))

    print(f"\n=== TOKEN SIMILARITY SUMMARY (Reference: {ref['arm']}) ===")
    hdr = f"{'Candidate Arm':30s} | {'TF Top-1':>8s} | {'In Top-5':>8s} | {'Top5 Jacc':>9s} | {'Mean KL':>8s} | {'Mean JS':>8s} | {'Greedy Exact':>12s} | {'Tok Sim':>7s} | {'LCP Toks':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        def f(v, fmt="{:.4f}", suffix=""):
            return "-" if v is None else fmt.format(v) + suffix
        print(
            f"{r['cand_arm']:30s} | {f(r['tf_top1_agree_pct'], '{:.1f}', '%'):>8s} | "
            f"{f(r['tf_ref_top1_in_cand_top5_pct'], '{:.1f}', '%'):>8s} | "
            f"{f(r['tf_top5_jaccard'], '{:.3f}'):>9s} | {f(r['tf_mean_kl'], '{:.4f}'):>8s} | "
            f"{f(r['tf_mean_js'], '{:.4f}'):>8s} | {r['ro_exact_match']:>12s} | "
            f"{f(r['ro_mean_tok_sim'], '{:.3f}'):>7s} | {f(r['ro_mean_lcp_toks'], '{:.1f}'):>8s}"
        )

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"reference": ref["arm"], "comparisons": rows}, f, indent=2)
        print(f"\nWrote comparison JSON: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--url", required=True)
    p_run.add_argument("--model", default="qwen4")
    p_run.add_argument("--arm", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--reasoning-off", action="store_true")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--cands", nargs="+", required=True)
    p_cmp.add_argument("--tokenizer", default=None)
    p_cmp.add_argument("--out", default=None)

    args = ap.parse_args()
    if args.cmd == "run":
        probe_server(args.url, args.model, args.arm, args.reasoning_off, args.out)
    else:
        run_compare(args.ref, args.cands, args.tokenizer, args.out)


if __name__ == "__main__":
    main()
