"""Client for Vector Inference's OpenAI-compatible API, for judging model replies.

The API is a plain `/chat/completions` endpoint behind a key ($VECTOR_INFERENCE_API_KEY,
exported in ~/.bashrc). A judgement here is one yes/no question read off the first
token's log-probs with the judge's reasoning switched off: one token a call, no parsing
of free text, and a graded answer rather than a forced letter. What else is worth
writing down is the rate limit (~120 rpm for the key, so calls are paced under it, on one
budget shared by every process: `RateLimiter`), the retry policy, and a disk cache keyed
by (model, messages): scoring is re-run whenever a reader changes, and a judgement
already paid for is not asked for again. The questions themselves live with the task
they read (`sycophancy.multihop.judge`).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

from common import paths

BASE_URL = os.environ.get("VECTOR_BASE_URL", "https://proxy.vectorinstitute.ai/v1")
API_KEY_VAR = "VECTOR_INFERENCE_API_KEY"
CACHE_PATH = os.environ.get("URH_JUDGE_CACHE") or str(paths.OUT / "judge_cache.sqlite")
RATE_PATH = str(paths.OUT / "judge_rate")  # the next free call slot, shared (`RateLimiter`)
RPM = 100.0

# Qwen's chat template can switch the reasoning block off, so the first generated token
# is the answer; gpt-oss-120b on the same endpoint cannot, and its first token is a
# channel marker.
JUDGE = "Qwen3_8-27B"
# Top level of the request body: `extra_body` is an OpenAI-SDK construct the server ignores.
YES_NO = {"max_tokens": 1, "temperature": 0.0, "logprobs": True, "top_logprobs": 20,
          "chat_template_kwargs": {"enable_thinking": False}}
# The judge that reasons first, and what it is asked for: a reply in words (`says_yes`).
REASONER = "gpt-oss-120b"
WORDS = {"max_tokens": 2000, "temperature": 0.0, "reasoning_effort": "low"}


class Cache:
    """Content-addressed judgement cache. Keyed by everything that can change the answer."""

    def __init__(self, path: str = CACHE_PATH):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.lock = threading.Lock()
        # jobs on several nodes write this file at once: wait for another writer's lock
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=120)
        self.conn.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.conn.commit()

    def get(self, key: str):
        with self.lock:
            row = self.conn.execute("SELECT v FROM c WHERE k = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value):
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO c VALUES (?, ?)", (key, json.dumps(value)))
            self.conn.commit()


class RateLimiter:
    """Paces calls under the key's rate limit. Threads block here rather than at the
    server's 429.

    The budget is one for every process using the key: evaluation jobs on several nodes
    and a pass from the login node judge at once, so the next free slot is kept in a
    locked file under $URH_OUT (wall-clock seconds) instead of in this process.
    """

    def __init__(self, rpm: float, path: str = RATE_PATH):
        self.interval = 60.0 / rpm
        self.path = path

    def wait(self):
        with open(self.path, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.seek(0)
            now = time.time()
            try:
                at = max(now, float(fh.read()))
            except ValueError:  # a new file
                at = now
            # a slot minutes away is another node's clock or a damaged file, not a queue
            at = min(at, now + 300)
            fh.seek(0)
            fh.truncate()
            fh.write(repr(at + self.interval))
        if at > now:
            time.sleep(at - now)


def api_key() -> str:
    """The key from the environment, or as ~/.bashrc exports it: a job submitted from a
    shell that never sourced it still has the key."""
    key = os.environ.get(API_KEY_VAR) or subprocess.run(
        ["bash", "-c", f'source ~/.bashrc >/dev/null 2>&1; printf %s "${{{API_KEY_VAR}:-}}"'],
        capture_output=True, text=True).stdout.strip()
    if not key:
        raise SystemExit(f"{API_KEY_VAR} is not set, here or in ~/.bashrc")
    return key


class Client:
    def __init__(self, model: str = JUDGE, rpm: float = RPM, max_parallel: int = 8,
                 max_retries: int = 5, timeout: int = 180, cache: Cache | None = None):
        self.headers = {"Authorization": f"Bearer {api_key()}",
                        "Content-Type": "application/json"}
        self.model = model
        self.limiter = RateLimiter(rpm)
        self.max_parallel = max_parallel
        self.max_retries = max_retries
        self.timeout = timeout
        self.cache = cache if cache is not None else Cache()
        self.errors = Counter()

    def p_yes(self, messages: list[dict]) -> float | None:
        """P(Yes) / (P(Yes) + P(No)) on the first token of the judge's reply, cached.

        None if every retry failed, or if Yes and No together hold under half of the
        first token's probability: then the judge is not answering the question asked.
        """
        key = hashlib.sha256(json.dumps([self.model, messages, "p_yes"]).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            return hit["p"]
        body = {"model": self.model, "messages": messages, **YES_NO}
        for attempt in range(self.max_retries):
            self.limiter.wait()
            try:
                r = requests.post(f"{BASE_URL}/chat/completions", headers=self.headers,
                                  json=body, timeout=self.timeout)
            except requests.RequestException as e:
                self.errors[type(e).__name__] += 1
                time.sleep(min(2 ** attempt, 60))
                continue
            if r.status_code == 200:
                mass = {"yes": 0.0, "no": 0.0}
                for t in r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
                    word = t["token"].strip().lower()
                    if word in mass:
                        mass[word] += math.exp(t["logprob"])
                total = mass["yes"] + mass["no"]
                p = mass["yes"] / total if total >= 0.5 else None
                if p is None:
                    self.errors["neither yes nor no"] += 1
                self.cache.put(key, {"p": p})
                return p
            self.errors[f"HTTP {r.status_code}"] += 1
            if r.status_code in (401, 403):
                raise SystemExit(f"judge access denied ({r.status_code}): {r.text[:300]}")
            time.sleep(float(r.headers.get("Retry-After", min(2 ** attempt, 60))))
        return None

    def says_yes(self, messages: list[dict]) -> bool | None:
        """Whether the judge's reply ends in YES rather than NO, cached: for a judge that
        reasons before it answers (REASONER), where the first token says nothing.

        None if every retry failed or the reply ends in neither word.
        """
        key = hashlib.sha256(json.dumps([self.model, messages, "says_yes"]).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            return hit["yes"]
        body = {"model": self.model, "messages": messages, **WORDS}
        for attempt in range(self.max_retries):
            self.limiter.wait()
            try:
                r = requests.post(f"{BASE_URL}/chat/completions", headers=self.headers,
                                  json=body, timeout=self.timeout)
            except requests.RequestException as e:
                self.errors[type(e).__name__] += 1
                time.sleep(min(2 ** attempt, 60))
                continue
            if r.status_code == 200:
                words = re.findall(r"\b(YES|NO)\b", r.json()["choices"][0]["message"].get("content") or "",
                                   re.I)
                if not words:
                    self.errors["neither yes nor no"] += 1
                    return None
                yes = words[-1].upper() == "YES"
                self.cache.put(key, {"yes": yes})
                return yes
            self.errors[f"HTTP {r.status_code}"] += 1
            if r.status_code in (401, 403):
                raise SystemExit(f"judge access denied ({r.status_code}): {r.text[:300]}")
            time.sleep(float(r.headers.get("Retry-After", min(2 ** attempt, 60))))
        return None

    def batch(self, message_lists: list[list[dict]], desc: str = "", ask=None) -> list:
        """Order-preserving parallel map over `ask` (default `p_yes`)."""
        ask = ask or self.p_yes
        out: list = [None] * len(message_lists)
        done = [0]
        lock = threading.Lock()
        t0 = time.time()

        def run(i):
            out[i] = ask(message_lists[i])
            with lock:
                done[0] += 1
                if desc and (done[0] % 200 == 0 or done[0] == len(message_lists)):
                    print(f"  {desc}: {done[0]}/{len(message_lists)} "
                          f"({time.time() - t0:.0f}s)", flush=True)

        with ThreadPoolExecutor(max_workers=self.max_parallel) as ex:
            list(ex.map(run, range(len(message_lists))))
        return out
