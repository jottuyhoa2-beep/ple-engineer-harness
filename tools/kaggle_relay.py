# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Dev-only model relay: serves a google-cloud model name from the Kaggle Model Proxy.

Not part of the entry's runtime. It plays the role of `kit/model_proxy` for local
`eval/run.py` runs (MODEL_PROXY_URL / MODEL_PROXY_KEY), so the dev artifacts are
produced by the same model the entry declares (gpt-oss-120b).

- Refreshes the one-hour Kaggle proxy key with `kaggle benchmarks auth`.
- Asks upstream without streaming (the proxy's gpt-oss stream drops tool calls)
  and replays the full answer as an OpenAI SSE stream when the client streamed.
- Logs token usage per call to RELAY_USAGE_LOG (no message content).

Environment: RELAY_KEY (key clients present), KAGGLE_API_TOKEN (one account).
"""

import argparse
import hmac
import http.server
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ALIASES = {
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "gemini-3-flash-preview": "google/gemini-3-flash-preview",
}
LOCK = threading.Lock()
CRED = {"url": None, "key": None, "t": 0.0}
USAGE = os.environ.get("RELAY_USAGE_LOG", "relay_usage.jsonl")


def log(msg):
  print(f"[relay] {msg}", file=sys.stderr, flush=True)


def fetch_creds():
  with tempfile.TemporaryDirectory() as d:
    env_file = os.path.join(d, "proxy.env")
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}
    env.update(KAGGLE_API_TOKEN=os.environ["KAGGLE_API_TOKEN"], KAGGLE_CONFIG_DIR=d)
    r = subprocess.run(["kaggle", "b", "auth", "-y", "--env-file", env_file],
                       env=env, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
      raise RuntimeError(f"kaggle b auth exit {r.returncode}: {(r.stderr or r.stdout)[-300:]}")
    vals = {}
    for line in open(env_file):
      if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.strip().split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
  return vals["MODEL_PROXY_URL"].rstrip("/") + "/openapi", vals["MODEL_PROXY_API_KEY"]


def creds(refresh=False):
  with LOCK:
    if refresh or CRED["key"] is None or time.time() - CRED["t"] > 45 * 60:
      CRED["url"], CRED["key"] = fetch_creds()
      CRED["t"] = time.time()
      log("credentials refreshed")
    return CRED["url"], CRED["key"]


def record(entry):
  with LOCK, open(USAGE, "a") as f:
    f.write(json.dumps(entry) + "\n")


class Handler(http.server.BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, fmt, *args):
    pass

  def authorized(self):
    got = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    if not got:
      got = self.headers.get("x-api-key", "").strip()
    return hmac.compare_digest(got, os.environ["RELAY_KEY"])

  def send_json(self, code, obj):
    body = json.dumps(obj).encode()
    self.send_response(code)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def fail(self, code, msg):
    self.send_json(code, {"error": {"message": msg, "type": "relay_error", "code": code}})

  def do_GET(self):
    if not self.authorized():
      return self.fail(401, "bad key")
    self.send_json(200, {"object": "list", "data": [{"id": n, "object": "model"} for n in ALIASES]})

  def do_POST(self):
    raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
    if not self.authorized():
      return self.fail(401, "bad key")
    try:
      req = json.loads(raw)
    except json.JSONDecodeError:
      return self.fail(400, "bad json")
    asked = req.get("model", "")
    req["model"] = ALIASES.get(asked, asked)
    if req.get("reasoning_effort") in ("max", "xhigh"):
      req["reasoning_effort"] = "high"
    stream = bool(req.get("stream"))
    req["stream"] = False
    req.pop("stream_options", None)
    path = "/chat/completions"
    for refresh in (False, True):
      try:
        url, key = creds(refresh)
      except Exception as e:  # noqa: BLE001
        log(f"auth failed: {e}")
        return self.fail(503, "relay could not authenticate to the Kaggle proxy")
      up = urllib.request.Request(url + path, data=json.dumps(req).encode(), method="POST",
                                  headers={"Authorization": "Bearer " + key,
                                           "Content-Type": "application/json"})
      try:
        with urllib.request.urlopen(up, timeout=1500) as resp:
          d = json.loads(resp.read())
        break
      except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        if e.code == 401 and not refresh:
          continue
        log(f"upstream {e.code}: {body[:200]}")
        record({"t": time.time(), "model": req["model"], "error": e.code})
        if e.code in (402, 403) and ("quota" in body.lower() or "budget" in body.lower()):
          return self.fail(429, "daily proxy quota used up")  # the harness waits and retries
        return self.fail(e.code, body[:2000])
      except Exception as e:  # noqa: BLE001
        log(f"upstream error: {e}")
        return self.fail(502, f"relay upstream error: {e}")
    else:
      return self.fail(401, "upstream refused fresh credentials")
    choice = (d.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    record({"t": time.time(), "model": req["model"], "usage": d.get("usage"),
            "tool_calls": len(msg.get("tool_calls") or []), "finish": choice.get("finish_reason")})
    if not stream:
      return self.send_json(200, d)
    self.replay(d, choice, msg, req)

  def replay(self, d, choice, msg, req):
    base = {"id": d.get("id", "relay"), "object": "chat.completion.chunk",
            "created": d.get("created", int(time.time())), "model": d.get("model", req["model"])}
    first = {"role": "assistant", "content": msg.get("content") or ""}
    for k, v in msg.items():  # reasoning, thought signatures and the like
      if k not in ("role", "content", "tool_calls", "refusal") and v:
        first[k] = v
    chunks = [{**base, "choices": [{"index": 0, "delta": first, "finish_reason": None}]}]
    for n, tc in enumerate(msg.get("tool_calls") or []):
      fn = tc.get("function") or {}
      chunks.append({**base, "choices": [{"index": 0, "finish_reason": None, "delta": {"tool_calls": [{
          **tc, "index": n, "id": tc.get("id") or f"call_{n}", "type": "function",
          "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments") or "{}"}}]}}]})
    finish = choice.get("finish_reason") or ("tool_calls" if msg.get("tool_calls") else "stop")
    chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    if d.get("usage"):
      chunks.append({**base, "choices": [], "usage": d["usage"]})
    raw = ("".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Content-Length", str(len(raw)))
    self.end_headers()
    self.wfile.write(raw)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
  daemon_threads = True


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--host", default="0.0.0.0")
  ap.add_argument("--port", type=int, default=4000)
  ap.add_argument("--check", action="store_true", help="authenticate once, print models/quota, exit")
  a = ap.parse_args()
  if a.check:
    url, key = creds()
    log("auth ok")
    sys.exit(0)
  log(f"listening on {a.host}:{a.port}")
  Server((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
  main()
