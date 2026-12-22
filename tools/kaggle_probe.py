# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Dev-only: measures how often the Kaggle proxy returns a usable gpt-oss turn, per request variant.

Uses a synthetic conversation only (no task content).
"""
import collections, concurrent.futures as cf, copy, json, sys, urllib.error, urllib.request
import os
sys.path.insert(0, os.path.dirname(__file__))
import kaggle_relay as kr

URL, KEY = kr.creds()


def fn(name, desc, **props):
  return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
      "type": "object", "properties": props, "required": [k for k in props if k != "timeout_sec"]}}}


S = {"type": "string"}
BASH = fn("bash", "Run a bash command in the task container.", command=S, timeout_sec={"type": "integer"})
FILES = [fn("read_file", "Read a text file.", path=S), fn("write_file", "Create or overwrite a file.", path=S, content=S)]


def convo(tool, sys_extra="", key="command", ids="call_1"):
  def call(i, cmd):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {
        "name": tool, "arguments": json.dumps({key: cmd})}}]}
  return [
      {"role": "system", "content": "You are an engineer working in a Linux container through tools. Inspect the files, then write the deliverable." + sys_extra},
      {"role": "user", "content": "Read the beam notes in /work and write /work/memo.md with the maximum bending moment of the simply supported beam, showing the calculation."},
      call(1, "ls -l /work"),
      {"role": "tool", "tool_call_id": "call_1", "content": "exit_code=0\ntotal 8\n-rw-r--r-- 1 root root 210 notes.txt\n-rw-r--r-- 1 root root 5120 loads.xlsx\n"},
      call(2, "cat /work/notes.txt"),
      {"role": "tool", "tool_call_id": "call_2", "content": "exit_code=0\nBeam B1, span 6.4 m, simply supported. Uniform load is on sheet Loads of loads.xlsx, cell B4 (kN/m).\n[200 minutes left]"},
  ]


HINT = " Only the listed functions exist. There is no container.exec, python or browser tool: call functions.bash for every command."
B = {"model": "openai/gpt-oss-120b", "stream": False, "max_tokens": 16000}
V = {
    "base_high": {**B, "messages": convo("bash"), "tools": [BASH] + FILES, "reasoning_effort": "high"},
    "medium": {**B, "messages": convo("bash"), "tools": [BASH] + FILES, "reasoning_effort": "medium"},
    "low": {**B, "messages": convo("bash"), "tools": [BASH] + FILES, "reasoning_effort": "low"},
    "hint_high": {**B, "messages": convo("bash", HINT), "tools": [BASH] + FILES, "reasoning_effort": "high"},
    "required": {**B, "messages": convo("bash"), "tools": [BASH] + FILES, "reasoning_effort": "high", "tool_choice": "required"},
    "bash_only": {**B, "messages": convo("bash"), "tools": [BASH], "reasoning_effort": "high"},
    "exec_name": {**B, "messages": convo("exec"), "tools": [fn("exec", "Run a bash command in the task container.", command=S)] + FILES, "reasoning_effort": "high"},
    "no_max": {**{k: v for k, v in B.items() if k != "max_tokens"}, "messages": convo("bash"), "tools": [BASH] + FILES, "reasoning_effort": "high"},
}


def ask(body):
  r = urllib.request.Request(URL + "/chat/completions", data=json.dumps(body).encode(),
                             headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
  try:
    d = json.loads(urllib.request.urlopen(r, timeout=120).read())
  except urllib.error.HTTPError as e:
    return f"http{e.code}", e.read()[:300].decode("utf-8", "replace")
  except Exception as e:  # noqa: BLE001
    return "err", str(e)[:100]
  m = (d.get("choices") or [{}])[0].get("message") or {}
  kind = "call" if m.get("tool_calls") else "harmony" if "<|" in (m.get("content") or "") else "text" if (m.get("content") or "").strip() else "BLANK"
  return kind, json.dumps(d)[:1100]


N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
with cf.ThreadPoolExecutor(8) as ex:
  futs = {(v, i): ex.submit(ask, copy.deepcopy(b)) for v, b in V.items() for i in range(N)}
shown = collections.Counter()
for v in V:
  got = [futs[v, i].result() for i in range(N)]
  print(f"RESULT {v:10s}", dict(collections.Counter(k for k, _ in got)))
  for k, raw in got:
    if k != "call" and shown[k] < 3:
      shown[k] += 1
      print("   sample", k, raw)
