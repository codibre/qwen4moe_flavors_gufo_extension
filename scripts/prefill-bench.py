#!/usr/bin/env python3
"""Prefill benchmark for the qwen4moe_flavors control slot THROUGH llama-swap.

Owner rules honored:
  - every request goes through the router (:8642); no direct engine, no
    parallel GPU races; passes run strictly sequentially in this one process
  - eviction-robust: each pass retries on transport failure (an interleaved
    model call from elsewhere evicts the test slot by design) and validates
    cache_reuse=none + sane prompt_tokens before accepting a measurement
  - ends with a self-heal request to the session slot so the chat recovers

Usage: python3 scripts/prefill-bench.py [depth1,depth2,...]
Default depths: 8192,16384,32768,65536,131072
Results: /tmp/qwen4moe-prefill-bench.jsonl (one JSON record per accepted pass)
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

ROUTER = "http://127.0.0.1:8642"
SLOT = "qwen4moe_test"
SESSION_SLOT = "intermediate3"
YAML = os.path.expanduser("~/.hermes/llama-swap.yaml")
OUT = "/tmp/qwen4moe-prefill-bench.jsonl"
MIN_CONTEXT = 135168

# Base prose paragraph; repeated to size the prompt. ~135 chars.
BASE = ("The quick brown fox jumps over the lazy dog while the sun sets "
        "behind the distant hills and the river flows steadily toward the "
        "sea. ")

# chars-per-token estimate, calibrated from measured prompt_tokens (any
# response with a token count updates it, including size-rejected ones)
CPT = {"value": 4.0}


def chat(model, content, max_tokens=4, timeout=1200):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        ROUTER + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def preflight():
    with urllib.request.urlopen(ROUTER + "/v1/models", timeout=10) as resp:
        ids = [m["id"] for m in json.loads(resp.read())["data"]]
    if SLOT not in ids:
        sys.exit(f"preflight: slot {SLOT} not registered; models={ids}")
    text = open(YAML).read()
    m = re.search(rf"^  {SLOT}:\n(.*?)(?=^  \S|\Z)", text, re.S | re.M)
    block = m.group(1) if m else ""
    if f"--context {MIN_CONTEXT}" not in block:
        sys.exit(f"preflight: {SLOT} slot does not carry --context "
                 f"{MIN_CONTEXT}; 64k/128k passes would overflow")
    print(f"preflight OK: router alive, {SLOT} registered, context "
          f"{MIN_CONTEXT}", flush=True)


def build_prompt(target, chars_per_token, tag):
    header = f"BENCH PASS {tag}: "
    body_chars = max(0, int(target * chars_per_token) - len(header) - 96)
    reps = max(1, body_chars // len(BASE))
    return header + BASE * reps


def validate(rec, sent_chars, target):
    """Accept only a clean full-prefill measurement."""
    pt = rec.get("prompt_tokens") or 0
    if pt <= 0:
        return "no prompt_tokens"
    if rec.get("cache_reuse") not in (None, "none"):
        return f"cache reuse {rec.get('cache_reuse')} would invalidate"
    if not (0.85 * target <= pt <= 1.20 * target):
        return f"prompt_tokens {pt} far from target {target}"
    return None


def run_pass(depth, cpt, attempt_budget=3):
    last = None
    for attempt in range(attempt_budget):
        prompt = build_prompt(depth, cpt, depth)
        t0 = time.time()
        try:
            resp = chat(SLOT, prompt, max_tokens=4)
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode(errors="replace")
            print(f"  attempt {attempt}: HTTP {e.code}: {detail}", flush=True)
            if 400 <= e.code < 500:
                return None  # request-shape/context error: retrying is futile
            last = f"HTTP {e.code}"
        except Exception as e:  # transport: slot was evicted mid-request
            print(f"  attempt {attempt}: {type(e).__name__}: {e}", flush=True)
            last = str(e)
        else:
            u = resp.get("usage") or {}
            gufo = (u.get("gufo") or {})
            cache = gufo.get("component_cache") or {}
            rec = {
                "depth_target": depth,
                "attempt": attempt,
                "sent_chars": len(prompt),
                "prompt_tokens": u.get("prompt_tokens"),
                "prefill_tps": u.get("prompt_tokens_per_second"),
                "decode_tps": u.get("completion_tokens_per_second"),
                "completion_tokens": u.get("completion_tokens"),
                "finish_reason": (resp.get("choices") or [{}])[0]
                                 .get("finish_reason"),
                "cache_reuse": cache.get("reuse"),
                "draft_tokens": u.get("draft_tokens"),
                "draft_tokens_accepted": u.get("draft_tokens_accepted"),
                "wall_s": round(time.time() - t0, 1),
            }
            if rec["prompt_tokens"]:
                # Calibrate from EVERY measurement, even size-rejected ones.
                CPT["value"] = len(prompt) / rec["prompt_tokens"]
            bad = validate(rec, len(prompt), depth)
            if bad is None:
                return rec
            print(f"  attempt {attempt}: rejected ({bad})", flush=True)
            last = bad
        time.sleep(15)
    print(f"  depth {depth}: FAILED after {attempt_budget} attempts "
          f"(last: {last})", flush=True)
    return None


def main():
    depths = ([int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1
              else [8192, 16384, 32768, 65536, 131072])
    preflight()
    open(OUT, "w").close()  # fresh run

    # Warm-up: loads the slot (evicts the session slot by design) and faults
    # the lazily-mmap'd weights in so the measured passes start warm.
    print("warmup...", flush=True)
    for attempt in range(3):
        try:
            chat(SLOT, "hi", max_tokens=2, timeout=300)
            break
        except Exception as e:
            print(f"  warmup attempt {attempt}: {e}", flush=True)
            time.sleep(15)

    # Explicit calibration: one small request to learn the real
    # chars-per-token of the base text before sizing any pass.
    print("calibrating...", flush=True)
    cal_prompt = build_prompt(1024, CPT["value"], "CAL")
    try:
        r = chat(SLOT, cal_prompt, max_tokens=2, timeout=300)
        pt = (r.get("usage") or {}).get("prompt_tokens")
        if pt:
            CPT["value"] = len(cal_prompt) / pt
    except Exception as e:
        print(f"  calibration request failed ({e}); seeding from failures",
              flush=True)
    print(f"  cpt={CPT['value']:.3f}", flush=True)

    results = []
    for depth in depths:
        print(f"=== depth {depth} (cpt={CPT['value']:.3f})", flush=True)
        rec = run_pass(depth, CPT["value"])
        if rec is None:
            continue
        results.append(rec)
        with open(OUT, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"    prompt_tokens={rec['prompt_tokens']} "
              f"prefill={rec['prefill_tps']:.1f} t/s "
              f"decode={rec['decode_tps']} t/s wall={rec['wall_s']}s "
              f"draft={rec['draft_tokens_accepted']}/{rec['draft_tokens']}",
              flush=True)

    # Self-heal: hand the GPU back to the session slot.
    try:
        r = chat(SESSION_SLOT, "hi", max_tokens=2, timeout=180)
        print(f"selfheal ok ({r.get('model')})", flush=True)
    except Exception as e:
        print(f"selfheal FAILED: {e}", flush=True)

    print("\n== SUMMARY ==", flush=True)
    print(f"{'target':>8} {'prompt_tok':>10} {'prefill t/s':>11} "
          f"{'decode t/s':>10} {'wall s':>7} {'draft acc/tok':>14}",
          flush=True)
    for rec in results:
        print(f"{rec['depth_target']:>8} {rec['prompt_tokens']:>10} "
              f"{rec['prefill_tps']:>11.1f} {str(rec['decode_tps']):>10} "
              f"{rec['wall_s']:>7} "
              f"{str(rec['draft_tokens_accepted']) + '/' + str(rec['draft_tokens']):>14}",
              flush=True)
    failed = [d for d in depths if d not in
              {r['depth_target'] for r in results}]
    if failed:
        print(f"FAILED depths: {failed}", flush=True)


if __name__ == "__main__":
    main()