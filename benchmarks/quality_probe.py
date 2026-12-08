#!/usr/bin/env python3
"""5-prompt deterministic greedy quality & accuracy probe for Qwen4-35B-A3B quants/engines.

Coding answers are AST-validated (import allowlist + no dunder/file/network calls) and graded
inside an isolated `python3 -I` subprocess with an empty environment, temp working directory,
and a strict wall-clock timeout so untrusted model output never runs in the caller's process.
"""
import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
import textwrap
import urllib.request

ALLOWED_IMPORTS = frozenset({"collections", "time", "typing", "bisect", "math"})
FORBIDDEN_NAMES = frozenset({
    "open", "__import__", "eval", "exec", "compile", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
})

PROMPTS = [
    (
        "math_gsm",
        "A server cluster has 14 nodes. Each node holds 2 GPUs with 24 GB VRAM each, "
        "except 3 nodes that hold 4 GPUs with 16 GB VRAM each. If 12% of total VRAM is reserved "
        "for KV cache, how many GB of VRAM remain for model weights? Give the exact final number "
        "as `ANSWER: <number>`.",
    ),
    (
        "logic_deduction",
        "Three engineers (Alice, Bob, Carol) each use a different inference engine "
        "(Strata, SGLang, llama.cpp). Alice uses Strata. Bob does not use SGLang. "
        "Reply with ONLY one line in this exact format: `Alice=<E>, Bob=<E>, Carol=<E>`.",
    ),
    (
        "code_lru_full",
        "Write a self-contained Python class `TTLLRUCache` supporting `get(key)` and "
        "`put(key, value, ttl=60.0)` using `collections.OrderedDict` and `time.monotonic()`. "
        "Return `None` on miss or expiry. Keep it concise (no docstrings or comments). "
        "Output Python code only in a ```python fence.",
    ),
    (
        "json_strict",
        'Return ONLY a valid JSON object (no markdown fences, no prose) with keys '
        '"model" ("Qwen4-35B-A3B"), "layers" (40), "gdn_layers" (30), "qsa_layers" (10), '
        'and "experts" ({"total": 256, "active": 8, "shared": 1}).',
    ),
    (
        "bug_fix",
        "Find the infinite-loop bug in this Python binary search and output only the fixed "
        "function `bsearch(arr, target)` in a ```python fence:\n```python\n"
        "def bsearch(arr, target):\n"
        "    lo, hi = 0, len(arr)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target: return mid\n"
        "        elif arr[mid] < target: lo = mid\n"
        "        else: hi = mid\n"
        "    return -1\n```",
    ),
]


def ask(url: str, model: str, prompt: str, reasoning_off: bool = False) -> str:
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    if reasoning_off:
        payload["reasoning_effort"] = "none"
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        obj = json.loads(r.read())
    msg = obj["choices"][0]["message"]
    return (msg.get("content") or "").strip()


def extract_py(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    return m[-1].strip() if m else text.strip()


def is_safe_python_snippet(code: str) -> bool:
    """Reject any generated snippet that imports outside ALLOWED_IMPORTS or accesses dunders/IO."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if not node.module or node.module.split(".")[0] not in ALLOWED_IMPORTS:
                return False
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            return False
    return True


def run_isolated_test(code: str, harness: str, timeout_s: float = 5.0) -> bool:
    """Execute AST-vetted snippet + unit harness in an isolated `python3 -I` subprocess."""
    if not is_safe_python_snippet(code):
        return False
    runner = textwrap.dedent(
        """\
        import resource, sys
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
        except Exception:
            pass
        """
    ) + "\n" + code + "\n\n" + harness + "\n"
    with tempfile.TemporaryDirectory(prefix="q4_grade_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", runner],
                cwd=tmpdir,
                env={},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s,
                check=False,
            )
            return proc.returncode == 0
        except Exception:
            return False


def grade(name: str, text: str) -> bool:
    if name == "math_gsm":
        # 11*2*24 + 3*4*16 = 528 + 192 = 720 GB; 88% of 720 = 633.6
        return "633.6" in text
    if name == "logic_deduction":
        t = text.lower().replace(" ", "")
        return "alice=strata" in t and "bob=llama.cpp" in t and "carol=sglang" in t
    if name == "code_lru_full":
        harness = textwrap.dedent(
            """\
            import time as _time
            _cls = [v for k, v in list(globals().items()) if isinstance(v, type) and "lru" in k.lower()][0]
            try:
                _c = _cls(2)
            except TypeError:
                _c = _cls(capacity=2)
            _c.put("a", 1, ttl=60)
            _c.put("b", 2, ttl=60)
            assert _c.get("a") == 1
            _c.put("c", 3, ttl=60)
            assert _c.get("b") is None
            _c.put("d", 4, ttl=0.04)
            _time.sleep(0.06)
            assert _c.get("d") is None
            """
        )
        return run_isolated_test(extract_py(text), harness)
    if name == "json_strict":
        try:
            o = json.loads(text)
            return o == {
                "model": "Qwen4-35B-A3B",
                "layers": 40,
                "gdn_layers": 30,
                "qsa_layers": 10,
                "experts": {"total": 256, "active": 8, "shared": 1},
            }
        except Exception:
            return False
    if name == "bug_fix":
        harness = textwrap.dedent(
            """\
            assert bsearch([1, 3, 5, 7], 5) == 2
            assert bsearch([1, 3, 5, 7], 4) == -1
            assert bsearch([], 1) == -1
            assert bsearch([1], 1) == 0
            assert bsearch([1, 2], 2) == 1
            assert bsearch([1, 2], 3) == -1
            """
        )
        return run_isolated_test(extract_py(text), harness)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reasoning-off", action="store_true")
    args = ap.parse_args()
    res = {"arm": args.arm, "scores": {}, "outputs": {}}
    passed = 0
    for name, prompt in PROMPTS:
        txt = ask(args.url, args.model, prompt, args.reasoning_off)
        ok = grade(name, txt)
        passed += int(ok)
        res["scores"][name] = ok
        res["outputs"][name] = txt
        print(f"[{args.arm}] quality {name}: pass={ok}", flush=True)
    res["total_pass"] = passed
    res["total_tests"] = len(PROMPTS)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[{args.arm}] QUALITY TOTAL: {passed}/{len(PROMPTS)}", flush=True)


if __name__ == "__main__":
    main()
