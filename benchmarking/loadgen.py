"""Open-loop load generator for an OpenAI-compatible streaming endpoint (stdlib only)."""
import argparse, json, math, random, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

def percentile(xs, p):
    xs = sorted(xs)
    if not xs: return float("nan")
    k = (len(xs) - 1) * p / 100; f = math.floor(k); c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue").split()

def make_prompt(rng, n_words, shared_prefix):
    """Random words, so prompts differ; optionally behind a fixed system prefix that every user shares."""
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return (shared_prefix + "\n\n" + body) if shared_prefix else body

def one_request(url, model, prompt, max_tokens, intended_t0, results, timeout=120):
    # ignore_eos makes every answer exactly max_tokens long, so runs are comparable (vLLM and SGLang accept it)
    body = json.dumps({"model": model, "stream": True, "max_tokens": max_tokens, "ignore_eos": True,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    first = None; n = 0; err = None; last = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]": continue
                now = time.perf_counter()
                if first is None: first = now
                last = now; n += 1
    except Exception as e:
        err = str(e)
    end = time.perf_counter()
    results.append({"ttft": (first - intended_t0) if first else None, "e2e": end - intended_t0, "t0": intended_t0, "t_end": end,
                    "tokens": n, "tpot": ((last - first) / max(n - 1, 1)) if first and n > 1 else None, "err": err})

def run(url, model, rate, duration, warmup, prompt_lens, out_lens, seed=0, workers=256, prefix_share=0.0, prefix_words=600):
    rng = random.Random(seed); results = []; t_start = time.perf_counter(); t = 0.0
    shared = " ".join(random.Random(12345).choice(WORDS) for _ in range(prefix_words)) if prefix_share else ""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while t < duration:
            t += rng.expovariate(rate)
            delay = t_start + t - time.perf_counter()
            if delay > 0: time.sleep(delay)
            intended = t_start + t                       # measure latency from the scheduled arrival time
            prompt = make_prompt(rng, rng.choice(prompt_lens), shared if rng.random() < prefix_share else "")
            pool.submit(one_request, url, model, prompt, rng.choice(out_lens), intended, results)
    return [r for r in results]

def summarise(results, slo_ttft, slo_tpot, duration, warmup):
    ok = [r for r in results if r["err"] is None and r["ttft"] is not None]
    ttft = [r["ttft"] for r in ok]; tpot = [r["tpot"] for r in ok if r["tpot"] is not None]
    good = [r for r in ok if r["ttft"] <= slo_ttft and (r["tpot"] is None or r["tpot"] <= slo_tpot)]
    span = max(duration - warmup, 1e-9)
    # tokens per second over the time the GPU actually took (first arrival to last finish), not the planned duration:
    # when the server falls behind, requests finish long after the arrivals stop, and dividing by duration would hide it
    busy = max((max(r["t_end"] for r in ok) - min(r["t0"] for r in ok)) if ok else 0, 1e-9)
    return {"requests": len(results), "errors": len(results) - len(ok),
            "ttft_p50": percentile(ttft, 50), "ttft_p95": percentile(ttft, 95), "ttft_p99": percentile(ttft, 99),
            "tpot_p95": percentile(tpot, 95), "tok_per_s": sum(r["tokens"] for r in ok) / busy,
            "goodput_req_per_s": len(good) / span}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    ap.add_argument("--model", default="model")
    ap.add_argument("--rates", default="2,4,8")
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--slo-ttft", type=float, default=1.0)
    ap.add_argument("--slo-tpot", type=float, default=0.06)
    ap.add_argument("--prefix-share", type=float, default=0.7, help="share of requests behind a common system prefix")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for rate in [float(x) for x in a.rates.split(",")]:
        res = run(a.url, a.model, rate, a.duration, 0, [200, 800, 2000], [64, 200, 400], seed=a.seed, prefix_share=a.prefix_share)
        print(rate, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summarise(res, a.slo_ttft, a.slo_tpot, a.duration, 0).items()}))
