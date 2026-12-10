"""Ray Serve with a simulated LLM engine: see concurrency limits, autoscaling and recovery on a laptop.

The engine is fake but behaves like continuous batching: every running request gets one token
per step, and a step takes a little longer as the batch grows. No GPU and no model download.

    pip install "ray[serve]==2.61.0" httpx
    python3 ray_serve_sim.py limit       # max_ongoing_requests 5 against 64
    python3 ray_serve_sim.py autoscale   # target_ongoing_requests 1e9 against 16
    python3 ray_serve_sim.py recover     # kill a replica under load

The timings come from the simulated engine, so they show how Serve behaves, not how fast a GPU is.
"""
import asyncio
import logging
import os
import sys
import time

import httpx
import ray
from ray import serve
from starlette.requests import Request
from starlette.responses import StreamingResponse

URL = "http://127.0.0.1:8000/"
TOKENS = 50


@serve.deployment(ray_actor_options={"num_cpus": 0.5})
class FakeEngine:
    """One step loop per replica, like a real engine: all running requests share each step."""

    def __init__(self):
        self.running = {}                       # request id -> queue of tokens
        self.next_id = 0
        self.loop = None

    async def step_loop(self):
        while self.running:
            batch = list(self.running.values())
            await asyncio.sleep(0.020 + 0.0002 * len(batch))      # step time grows slowly with batch
            for q in batch:
                q.put_nowait("tok ")
        self.loop = None

    async def generate(self, n):
        rid, self.next_id = self.next_id, self.next_id + 1
        q = self.running[rid] = asyncio.Queue()
        if self.loop is None:
            self.loop = asyncio.create_task(self.step_loop())
        try:
            for _ in range(n):
                yield await q.get()
        finally:
            self.running.pop(rid, None)         # also runs when the client disconnects

    async def __call__(self, request: Request):
        if request.query_params.get("die"):
            os._exit(1)                         # simulate a crashed engine
        return StreamingResponse(self.generate(TOKENS), media_type="text/plain",
                                 headers={"x-pid": str(os.getpid())})


async def one(client):
    t0, ttft, n = time.perf_counter(), None, 0
    try:
        async with client.stream("GET", URL) as r:
            if r.status_code != 200:
                return None
            async for chunk in r.aiter_text():
                ttft = ttft or time.perf_counter() - t0
                n += chunk.count("tok")
            return (ttft, r.headers["x-pid"]) if n == TOKENS else None
    except httpx.HTTPError:
        return None


async def load(users, seconds, on_tick=None):
    """Closed loop: each user sends a request, reads the whole stream, then sends the next."""
    done, failed, t0 = [], 0, time.perf_counter()

    async def user(client):
        nonlocal failed
        while time.perf_counter() - t0 < seconds:
            r = await one(client)
            if r:
                done.append(r)
            else:
                failed += 1
                await asyncio.sleep(0.1)

    async with httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=None)) as client:
        jobs = [asyncio.create_task(user(client)) for _ in range(users)]
        if on_tick:
            await on_tick(client, t0)
        await asyncio.gather(*jobs)
    return done, failed, time.perf_counter() - t0


def replicas():
    d = serve.status().applications["default"].deployments["FakeEngine"]
    return d.replica_states.get("RUNNING", 0)


def report(name, done, failed, wall):
    ttft = sorted(t for t, _ in done)
    print(f"{name:34s} {len(done) * TOKENS / wall:7.0f} tok/s   TTFT p50 {ttft[len(ttft) // 2] * 1e3:6.0f} ms"
          f"   p95 {ttft[int(len(ttft) * .95)] * 1e3:6.0f} ms   failed {failed}", flush=True)


def limit():
    for m in (5, 64):
        serve.run(FakeEngine.options(max_ongoing_requests=m).bind())
        report(f"max_ongoing_requests={m}", *asyncio.run(load(64, 15)))


def autoscale():
    for target in (1e9, 16):
        serve.run(FakeEngine.options(max_ongoing_requests=128, autoscaling_config={
            "min_replicas": 1, "max_replicas": 4, "target_ongoing_requests": target,
            "upscale_delay_s": 3, "look_back_period_s": 5, "metrics_interval_s": 1}).bind())
        seen = []

        async def watch(client, t0):
            for _ in range(6):
                await asyncio.sleep(5)
                seen.append(await asyncio.to_thread(replicas))

        done, failed, wall = asyncio.run(load(64, 30, watch))
        print(f"target_ongoing_requests={target:g}: replicas every 5 s {seen}", flush=True)
        serve.delete("default")


def recover():
    serve.run(FakeEngine.options(max_ongoing_requests=128, num_replicas=2, health_check_period_s=2).bind())

    async def kill(client, t0):
        await asyncio.sleep(5)
        try:
            await client.get(URL, params={"die": 1})
        except httpx.HTTPError:
            pass
        killed = time.perf_counter()
        low = False
        while time.perf_counter() - killed < 30:
            n = await asyncio.to_thread(replicas)
            low = low or n < 2
            if low and n == 2:
                print(f"back to 2 replicas {time.perf_counter() - killed:.1f} s after the crash", flush=True)
                return
            await asyncio.sleep(0.1)

    report("one of two replicas killed", *asyncio.run(load(64, 20, kill)))


if __name__ == "__main__":
    ray.init(log_to_driver=False, logging_level=logging.ERROR)
    logging.getLogger("ray.serve").setLevel(logging.ERROR)
    {"limit": limit, "autoscale": autoscale, "recover": recover}[sys.argv[1]]()
    serve.shutdown()
