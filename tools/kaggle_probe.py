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
TEXT_SYS = (
    "You are an engineer working in a Linux container. To act, reply with exactly one fenced block:\n"
    "```bash\n<commands>\n```\nIts output comes back in the next message. To create a file use a heredoc in the block."
    " When all work is finished, reply with a line DONE followed by a short summary and no fenced block.")


def as_text(messages):
  out = [{"role": "system", "content": TEXT_SYS}]
  for m in messages[1:]:
    if m["role"] == "tool":
      out.append({"role": "user", "content": "Output:\n" + m["content"]})
    elif m.get("tool_calls"):
      cmd = list(json.loads(m["tool_calls"][0]["function"]["arguments"]).values())[0]
      out.append({"role": "assistant", "content": f"```bash\n{cmd}\n```"})
    else:
      out.append(m)
  return out


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("MODEL_BASE_URL", "http://unused/v1")
os.environ.setdefault("MODEL_API_KEY", "unused")
import harness  # noqa: E402

SYS = harness.SYSTEM.format(workdir="/work", mcp="", minutes=200)
REM = "\n[Next: one function call, functions.bash with a command. No other tool exists.]"


def real(tool="bash", rem="", key="command"):
  m = convo(tool, key=key)
  m[0]["content"] = SYS
  m[-1]["content"] += rem
  return m


FENCE = """

How to act: you have no function tools in this session. Every reply is a final answer in this exact form:
```bash
<shell commands; use heredocs to write files or run python3>
```
END OF ACTION
The commands are run and their output comes back as the next message. Do not describe what you will do: put it in the block. When all work is finished, reply with the line TASK COMPLETE and a short summary instead."""
JS = """

How to act: you have no function tools in this session. Every reply is a final answer that is one JSON object:
{"action": "bash", "command": "<shell commands; use heredocs to write files or run python3>", "end": "end of action"}
The command is run and its output comes back as the next message. When all work is finished, reply with {"action": "finish", "command": "<short summary>", "end": "end of action"} instead."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["action", "command", "end"], "properties": {
    "action": {"type": "string", "enum": ["bash", "finish"]}, "command": S, "end": S}}


def proto(how, js):
  out = [{"role": "system", "content": SYS + how}]
  for m in convo("bash")[1:]:
    if m["role"] == "tool":
      out.append({"role": "user", "content": "Output of the command:\n" + m["content"]})
    elif m.get("tool_calls"):
      cmd = json.loads(m["tool_calls"][0]["function"]["arguments"])["command"]
      out.append({"role": "assistant", "content": json.dumps({"action": "bash", "command": cmd, "end": "end of action"}) if js
                  else f"```bash\n{cmd}\n```\nEND OF ACTION"})
    else:
      out.append(m)
  return out


H = {**B, "reasoning_effort": "high"}
V = {
    "fence_high": {**H, "messages": proto(FENCE, False)},
    "fence_med": {**H, "messages": proto(FENCE, False), "reasoning_effort": "medium"},
    "json_high": {**H, "messages": proto(JS, True)},
    "json_obj": {**H, "messages": proto(JS, True), "response_format": {"type": "json_object"}},
    "json_schema": {**H, "messages": proto(JS, True), "response_format": {
        "type": "json_schema", "json_schema": {"name": "action", "strict": True, "schema": SCHEMA}}},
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
  if kind == "text" and "```" in m["content"]:
    kind = "block"
  try:
    if kind == "text" and json.loads(m["content"])["command"]:
      kind = "json-ok"
  except (ValueError, KeyError, TypeError):
    pass
  if kind == "text" and "6.4" in m["content"]:
    kind = "text-6.4"
  return kind, json.dumps(m)[:1500]


N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
with cf.ThreadPoolExecutor(16) as ex:
  futs = {(v, i): ex.submit(ask, copy.deepcopy(b)) for v, b in V.items() for i in range(N)}
shown = collections.Counter()
for v in V:
  got = [futs[v, i].result() for i in range(N)]
  print(f"RESULT {v:10s}", dict(collections.Counter(k for k, _ in got)))
  for k, raw in got:
    if shown[v, k] < 2 and k != "call":
      shown[v, k] += 1
      print("   sample", k, raw)
