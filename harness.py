# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tool-calling harness for any OpenAI-compatible model endpoint.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. The model
works in the task container through four built-in tools (`bash`, `read_file`,
`write_file`, `edit_file`) plus the task's own MCP tools, and finishes when it
provides a complete answer without calling a tool. That answer becomes the final
message. Calls go to the Chat Completions API, or to the Responses API for
OpenAI's GPT-6 models (`RESPONSES_MODELS`).

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `150000`), and `REASONING_EFFORT` (default `max`
for Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models).
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import random
import shlex
import time
import re
import sys
import types
from typing import Any

import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
TOOL_RESULT_CHARS = 30_000
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
# tool calls between checks that a deliverable draft exists
DRAFT_CHECK_EVERY = int(os.environ.get("DRAFT_CHECK_EVERY", "20"))
# ... or this many seconds, whichever comes first
DRAFT_CHECK_SEC = int(os.environ.get("DRAFT_CHECK_SEC", "1500"))
# Free API endpoints throttle requests per minute per key, shared by every
# task running at once: pace our own calls, and on a 429 retry soon with jitter
# instead of backing off for minutes (long backoffs let busier jobs starve us).
MIN_CALL_SEC = float(os.environ.get("MIN_CALL_SEC", "0"))
RATE_WAIT_MAX = int(os.environ.get("RATE_WAIT_MAX", "60"))
_last_call = [0.0]

RETRY_WAITS = tuple(
    int(x) for x in os.environ.get("RETRY_WAITS", "5,15,30,60,120,180,300,300,300,300,300,300").split(",")
)
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=900,
)

SYSTEM = """You are a senior licensed engineer (structural, civil, electrical and mechanical) doing a real project \
deliverable in a Linux container. Your tools act inside it: bash (it starts in {workdir}), read_file, write_file and \
edit_file. The container has no internet access: every code clause, table, price and project fact you need is in the \
project files or in your own knowledge.{mcp}

Your work is graded by automated checks on the deliverable files and by a reviewing engineer who reads your files and \
your final answer against a rubric. Points are lost for: a missing or misnamed deliverable, a requirement of the task \
left unaddressed, a misread drawing callout or document value, the wrong code clause or edition, unit errors, \
unstated assumptions, internal inconsistencies between files, and stopping before the work is complete. Any design \
that breaks a hard safety or feasibility constraint gets little credit, however cheap it is. Graders often score \
roughly 0.4 x (share of checks passed) + 0.6 x (1 only if EVERY hard check passes) x (objective quality): a single \
failing hard requirement forfeits most of the score, so keep a margin on every hard limit rather than sitting on it.

How to work:
1. Read the whole task. Then inventory the project files (find {workdir} -type f | head -300, with sizes) and read \
every file that could matter: specifications, emails, revision notes, drawings, spreadsheets. Extract text from PDF, \
DOCX, XLSX, DWG/DXF and IFC files with code (python3 libraries in the container, pdftotext, unzip, ...); check what \
is installed before relying on it. Later revisions and emails often override earlier documents: note which governs.
   Work in few, large steps: extract all documents to text in one script, then read several related files per \
bash call (cat, head, grep -n across the extracted text) instead of one small file per call.
2. Write a checklist to /tmp/agent/checklist.md: every deliverable (exact path, name, format, required sections, \
columns or fields), every explicit requirement and constraint, the governing codes and design values with their \
source file, and open questions. Keep it updated as you work.
3. Do the engineering. Compute every number with a script (keep scripts in /tmp/agent/), carry units explicitly, \
and cross-check key results a second way (hand estimate, alternative method, or bounds). Cite the source of each \
input (file and page, sheet, or clause) and state each assumption with its justification.
4. Write each deliverable exactly where, under the name and in the format the task asks for. Write a first complete \
version early, then improve it. When the task supplies a document to edit or complete (guide or master \
specification, template, model, drawing, workbook, previous revision), copy that file and edit it in place: keep all \
of its original text, structure and content except what must change, and only add, delete or modify what the task \
requires. A rewritten, summarised or shortened version is not recognised as the deliverable: check with difflib \
that your edited file still contains most of the original text (similar length, typically over 80 percent of the \
original lines unchanged) before you finish. Produce office and binary formats (docx, xlsx, pdf, ifc, ...) with code so they are \
real files of that format; for xlsx keep inputs, formulas or clear calculation steps, and results. Never leave \
placeholders, TODOs or empty sections.
   For design and optimisation work (layouts, routing, sizing, cost minimisation): first write a checker script \
that tests your design against every hard constraint (safety, code clearances, capacities, geometry clashes, \
connectivity, feasibility) and every soft one you found, then make a simple compliant design that passes it, and \
only then optimise the objective (cost, length, material), re-running the checker after every change. A cheap design \
that breaks one hard constraint scores far less than a compliant one. Where the task asks you to list the \
requirements you applied, give each with its clause or section and value from the governing document.
   Requirement / constraint registers are graded strictly: recall of the governing requirements (a governing \
requirement missing from the register can void the credit of everything it governs), and precision of every number \
in each row (a value that differs from the clause counts against you; too many wrong rows void the register). So \
build the register systematically: scan every document by script for clauses with limits (shall, must, maximum, \
minimum, not less than, not exceed, numbers with units), keep each one that governs something you designed or \
checked, copy document id, revision, clause and value exactly as written in the governing (latest) revision, use the \
exact columns the task names, and list only requirements you actually applied (record superseded or rejected ones \
where the task says, not in the register). Then check each row's value against the source text with a script.
5. Verify: open every deliverable again, check it against each checklist item, re-check the numbers, and make sure \
the files agree with each other and with your final answer. Validate every machine-read file with a real parser: \
re-open docx/xlsx/pdf/json/csv with code; if a deliverable is a script or program the grader will run, run it \
yourself end to end in a fresh process exactly as specified (same entry point, working directory and arguments) and \
check what it produces, since the installed library versions decide which API calls work; for IFC run the schema and EXPRESS-rule validator and fix every error (python3 -c "import \
ifcopenshell,ifcopenshell.validate as v; f=ifcopenshell.open('PATH'); l=v.json_logger(); \
v.validate(f,l,express_rules=True); print(len(l.statements), l.statements[:5])"), and check that every element \
you created has a Body representation that ifcopenshell.geom can tessellate. An invalid file scores zero: when editing a given model keep its IfcProject, units and contexts, change it \
with ifcopenshell.api rather than raw text, and never write an IFC from scratch when one was supplied.
6. You have about {minutes} minutes in total and the time left is shown after tool results. Use the time: depth and \
verification win points, but always keep a complete deliverable on disk.

When the work is done, answer without calling a tool: a concise engineering summary that lists each deliverable path, \
the key results with units, the governing criteria and code clauses, the main assumptions, and how each task \
requirement was met. That answer is graded together with your files."""

REVIEW_PROMPT = """If any deliverable is not yet written in full, keep working with your tools until it is. \
Once every deliverable is complete, do an independent review as the checking engineer who must sign this work. \
Re-read the task statement word by word and your checklist, then open every deliverable file from disk (do not rely \
on memory). For each requirement, deliverable, field and constraint, decide: met, partly met, or missing. Re-run or \
spot-check the key calculations (inputs from the source documents, units, code clause and edition, arithmetic, \
safety factors and limits), check that the files are consistent with one another, and look for anything a licensed \
reviewer would mark up. Then fix every problem you find in the files. When the review is done and the files are \
fixed, answer again without calling a tool with your final summary.{extra}"""

CONFLICT_PROMPT = """Before the final review, read the record as an adversary would. Project files often disagree \
with each other, and requests often rest on a premise that the primary documents do not support. Do this with your \
tools, on the extracted text of ALL supplied documents, and keep the result in /tmp/agent/conflicts.md:
1. Reconcile: for every value, date, revision, elevation, load, dimension, limit, name and status that appears in \
more than one place (text, tables, notes, details, spreadsheets, emails), list each source with its exact value. \
Mark every disagreement, however small, and decide which source governs and why.
2. Challenge premises: list each claim made by the request, emails, notes and earlier memos (such as already \
checked, complies, can be carried forward, no change, conservative). Take none as true: verify each against the \
primary source or your own calculation, and write supported, contradicted or not verifiable.
3. Look for what is absent: a calculation, approval, permit, agreement, right, test, sheet, revision or input that \
the conclusion needs and the record does not contain. Say plainly that it is missing.
4. Check scope and routing: who must decide, be told or sign, what must be held until an open item is closed, and \
what the deliverable must not claim.
Then correct the deliverables. State each finding that matters where the reader will see it, with both values and \
their sources, its effect on the conclusion, and the action needed; reverse any conclusion that relied on a claim \
you could not support. Do not invent conflicts, and do not pad the deliverable with trivial ones. When the files \
are corrected, answer again without calling a tool with your summary."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def visible(text: str) -> str:
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


HARMONY = re.compile(r"<\|(?:start|end|channel|message|call|constrain|return)\|>")
# times a text-only turn is sent back while no deliverable is on disk
MAX_NO_FILE_PUSHES = int(os.environ.get("MAX_NO_FILE_PUSHES", "12"))
# times an answer to a review prompt that ran no tool is sent back, per review
MAX_IDLE_REVIEW_PUSHES = 2
# consecutive blank or garbled turns that end the run; every fourth one adds a
# reminder, the others sample the same context again
MAX_BLANK_TURNS = int(os.environ.get("MAX_BLANK_TURNS", "24"))


def leaked_call(text: str, names: set[str]) -> tuple[str, str] | None:
  """Recovers a tool call an endpoint returned as plain text.

  gpt-oss models write calls in the harmony format, and some servers pass a
  malformed one through as the reply's text, which would otherwise read as the
  final answer. Only a reply that is nothing but such a call counts.

  Args:
    text: The reply's text.
    names: The names of the tools offered.

  Returns:
    The tool name and its JSON arguments, or None.
  """
  tagged = bool(HARMONY.search(text))
  target = re.search(r"to=(?:functions\.)?([\w.-]+)", text) if tagged else None
  body = HARMONY.split(text)[-1].strip() if tagged else text.strip()
  if tagged and not body:  # a trailing <|call|>
    parts = [p.strip() for p in HARMONY.split(text) if p.strip()]
    body = parts[-1] if parts else ""
  if tagged and "{" in body:
    body = body[body.index("{"):]
  try:
    # a tagged call may have stray text after its JSON object
    args, end = json.JSONDecoder(strict=False).raw_decode(body)
  except ValueError:
    return None
  if not tagged and body[end:].strip():
    return None
  if not isinstance(args, dict):
    return None
  name = target.group(1) if target else ""
  if name not in names:
    command = args.get("command", args.get("cmd"))
    if isinstance(command, list) and command:
      # container.exec style: ["bash", "-lc", "..."]
      command = (
          command[-1]
          if len(command) == 3 and str(command[1]).startswith("-")
          else shlex.join(map(str, command))
      )
    if isinstance(command, str):
      name, args = "bash", {
          "command": command,
          **{k: v for k, v in args.items() if k == "timeout_sec"},
      }
    elif {"path", "old_text", "new_text"} <= set(args):
      name = "edit_file"
    elif {"path", "content"} <= set(args):
      name = "write_file"
    elif set(args) == {"path"}:
      name = "read_file"
  return (name, json.dumps(args)) if name in names else None


# Models whose tool calls some servers lose (gpt-oss through a harmony parser:
# almost every call vanished with this system prompt) act through one
# schema-constrained JSON object per turn instead of the `tools` parameter.
JSON_ACTIONS = os.environ.get("JSON_ACTIONS", "auto")
JSON_MODELS = ("gpt-oss",)
ACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "target", "text", "end"],
    "properties": {
        "action": {
            "type": "string",
            "enum": ["bash", "write_file", "read_file", "tool", "finish"],
        },
        "target": {"type": "string"},
        "text": {"type": "string"},
        "end": {"type": "string"},
    },
}
ACTION_DOC = """

How to act in this session: every reply is one JSON object and nothing else:
{"action": "...", "target": "...", "text": "...", "end": "end of action"}
- "bash": run the shell commands in "text" (each call starts a new shell in the working directory; python3 heredocs are fine). "target" is empty, or a time limit in seconds (default 120).
- "write_file": write "text" as the whole content of the file at path "target".
- "read_file": read the text file at path "target"; "text" is empty.
- "finish": all work is done; "text" is your final answer. This is what "answer without calling a tool" means.
One action per reply; its result comes back in the next message. Act, do not announce: the next step goes into the action itself. Wherever a tool such as edit_file is mentioned, use a short python3 script through "bash"."""


def action_doc(tools: list[dict[str, Any]]) -> str:
  """Describes the JSON action format, with the task's own tools if any."""
  own = [
      t["function"]
      for t in tools
      if t["function"]["name"]
      not in ("bash", "read_file", "write_file", "edit_file")
  ]
  if not own:
    return ACTION_DOC + '\nThere are no other tools; never use "tool".'
  return (
      ACTION_DOC
      + '\n- "tool": run one of the tools below; "target" is its name and'
      ' "text" its arguments as a JSON object.\n'
      + "\n".join(
          json.dumps({
              "name": f["name"],
              "description": f.get("description", ""),
              "parameters": f.get("parameters", {}),
          })
          for f in own
      )
  )


def action_json(name: str, arguments: str) -> str:
  """Writes a tool call of the history as the JSON action it came from."""
  try:
    args = json.loads(arguments)
  except ValueError:
    args = {}
  if not isinstance(args, dict):
    args = {}
  if name == "bash":
    out = ("bash", str(args.get("timeout_sec") or ""), args.get("command", ""))
  elif name in ("write_file", "read_file"):
    out = (name, args.get("path", ""), args.get("content", ""))
  else:
    out = ("tool", name, json.dumps(args))
  return json.dumps(
      dict(zip(("action", "target", "text", "end"), (*out, "end of action"))),
      ensure_ascii=False,
  )


def action_messages(
    messages: list[dict[str, Any]], doc: str
) -> list[dict[str, Any]]:
  """Converts the conversation to plain messages with JSON actions."""
  out = []
  for m in messages:
    if m["role"] == "system":
      out.append({"role": "system", "content": m["content"] + doc})
    elif m["role"] == "tool":
      out.append({"role": "user", "content": "Result:\n" + m["content"]})
    elif m["role"] == "assistant":
      calls = [
          action_json(c["function"]["name"], c["function"]["arguments"])
          for c in m.get("tool_calls") or []
      ]
      text = "\n".join(calls) or action_answer(m.get("content") or "")
      out.append({"role": "assistant", "content": text})
    else:
      out.append({"role": m["role"], "content": m["content"]})
  return out


def action_answer(text: str) -> str:
  return json.dumps(
      {"action": "finish", "target": "", "text": text, "end": "end of action"},
      ensure_ascii=False,
  )


# other names models give the actions
ACTION_NAMES = {
    "final": "finish",
    "final_answer": "finish",
    "answer": "finish",
    "done": "finish",
    "complete": "finish",
    "shell": "bash",
    "exec": "bash",
    "run": "bash",
    "container.exec": "bash",
    "write": "write_file",
    "read": "read_file",
}


def loads_cut(text: str) -> dict[str, Any] | None:
  """Parses the JSON object `text` starts with, repairing a lost tail.

  The repair only closes an object after its last complete member, so a command
  or file content that was itself cut short is never accepted.
  """
  decoder = json.JSONDecoder(strict=False)
  try:
    obj, _ = decoder.raw_decode(text)
    return obj if isinstance(obj, dict) else None
  except ValueError:
    pass
  body = text.rstrip()
  # a tail cut inside the closing "end" member, or right before it
  cut = re.search(r',\s*(?:"(?:e(?:nd?)?"?(?:\s*:\s*"?[^"{}]*)?)?)?$', body)
  for candidate in [body] + ([body[: cut.start()]] if cut else []):
    for closer in ("}", "]}"):
      try:
        obj, _ = decoder.raw_decode(candidate + closer)
      except ValueError:
        continue
      if isinstance(obj, dict):
        return obj
  return None


def read_action(text: str) -> tuple[str, str, str] | None:
  """Reads one JSON action from a reply: (action, target, text) or None.

  Accepts what servers and models get slightly wrong: harmony tokens around the
  object, a lost tail, other action names, `cmd` lists, and a final answer in
  plain prose.
  """
  tagged = bool(HARMONY.search(text))
  parts = [p for p in HARMONY.split(text) if p.strip()] if tagged else [text]
  for part in parts:
    start = part.find("{")
    if start < 0:
      continue
    obj = loads_cut(part[start:])
    if obj is None:
      continue
    action = str(obj.get("action", "")).strip()
    action = ACTION_NAMES.get(action.lower(), action)
    target, value = obj.get("target") or "", obj.get("text")
    if action in ACTION_SCHEMA["properties"]["action"]["enum"]:
      if action == "read_file" or isinstance(value, str):
        return action, str(target).strip(), value if isinstance(value, str) else ""
      continue
    leak = leaked_call("<|message|>" + json.dumps(obj), {"bash", "write_file", "read_file"})
    if leak:
      args = json.loads(leak[1])
      if leak[0] == "bash":
        return "bash", str(args.get("timeout_sec") or ""), args["command"]
      if all(isinstance(v, str) for v in args.values()):
        return leak[0], args["path"], args.get("content", "")
  prose = text.strip()
  if (
      not tagged
      and len(prose) > 80
      and prose[0] not in "{["
      and sum(c.isalpha() for c in prose) > 0.5 * len(prose)
  ):
    return "finish", "", prose
  return None


# Lists what the task container offers, so the model does not have to find out.
ENV_PROBE = r"""
python3 - <<'PY'
import importlib.util as u, shutil
mods = "docx openpyxl pptx pandas numpy scipy matplotlib reportlab fitz pypdf pdfplumber PIL ezdxf ifcopenshell yaml lxml".split()
cmds = "pdftotext pdftoppm libreoffice soffice pandoc zip unzip jq tesseract node".split()
print("python modules:", ", ".join(m for m in mods if u.find_spec(m)) or "none of the usual ones")
print("not installed:", ", ".join(m for m in mods if not u.find_spec(m)) or "-")
print("commands:", ", ".join(c for c in cmds if shutil.which(c)) or "none of the usual ones")
PY
"""

# Opens every file written during the task and prints one line per broken file.
FILE_CHECK = r"""
find %s -type f -newer /tmp/.harness_start -not -path '*/.*' -not -path '*/__pycache__/*' 2>/dev/null | sort -u | head -200 > /tmp/.harness_new
python3 - <<'PY'
import json, os, re, zipfile
import xml.etree.ElementTree as ET
def check(p):
    ext = p.rsplit(".", 1)[-1].lower()
    if os.path.getsize(p) == 0:
        return "is empty (0 bytes)"
    if ext in ("docx", "xlsx", "pptx", "zip"):
        if not zipfile.is_zipfile(p):
            return "is not a real ." + ext + " file (it must be a zip container; text was written into it)"
        z = zipfile.ZipFile(p)
        if z.testzip():
            return "has a corrupt member " + z.testzip()
        if ext == "zip":
            return None if z.namelist() else "contains no files"
        for n in z.namelist():
            if n.endswith((".xml", ".rels")):
                try:
                    ET.fromstring(z.read(n))
                except ET.ParseError as e:
                    return "has malformed XML in " + n + " (" + str(e) + "), so it does not open"
        if ext == "docx":
            try:
                import docx
            except ImportError:
                docx = None
            if docx:
                docx.Document(p)
            text = re.sub(r"<[^>]+>", "", z.read("word/document.xml").decode("utf-8", "replace"))
            if len(text.strip()) < 200:
                return "holds almost no text"
        if ext == "xlsx":
            try:
                import openpyxl
            except ImportError:
                return None
            wb = openpyxl.load_workbook(p)
            if not any(c.value is not None for ws in wb.worksheets for r in ws.iter_rows() for c in r):
                return "has no filled cell"
    elif ext == "pdf":
        with open(p, "rb") as f:
            if not f.read(1024).lstrip().startswith(b"%%PDF"):
                return "is not a real PDF file"
    elif ext in ("json", "geojson"):
        json.load(open(p, encoding="utf-8"))
    elif ext == "py":
        compile(open(p, encoding="utf-8").read(), p, "exec")
for p in open("/tmp/.harness_new").read().splitlines():
    try:
        bad = check(p)
    except Exception as e:
        bad = "does not open (" + type(e).__name__ + ": " + str(e)[:160] + ")"
    if bad:
        print("- " + p + " " + bad)
PY
"""
MAX_BROKEN_PUSHES = 5


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


class Agent:
  """Manages the conversation, tool execution, and context compaction loop."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.tools = list(TOOLS)
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC
    self.reviews = 0
    self.tool_calls = 0
    self.next_draft_check = DRAFT_CHECK_EVERY
    self.next_draft_time = float("inf")
    self.draft_seen = False
    self.start_left = None
    self.json_actions = JSON_ACTIONS == "1" or (
        JSON_ACTIONS == "auto" and any(m in MODEL.lower() for m in JSON_MODELS)
    )
    self.json_schema = True  # until the endpoint refuses response_format
    self.no_file_pushes = 0
    self.broken_pushes = 0
    self.moved = False  # told once that files are in the wrong folder
    self.review_calls = None  # tool_calls when the last review was asked for
    self.idle_reviews = 0
    self.path_pushes = 0
    self.required: list[str] = []
    self.max_reviews = int(os.environ.get("REVIEW_PASSES", "3"))
    self.review_min_sec = int(os.environ.get("REVIEW_MIN_SEC", "900"))

  async def draft_note(self) -> str:
    """Returns a reminder when no deliverable has been written outside /tmp."""
    try:
      result = await self.session.exec(
          # only the task's own folders: system paths (apt, pip, logs) change
          # too and would hide a missing deliverable
          f"find {shlex.quote(self.session.workdir or '/filesystem')} /output"
          " /outputs /app /filesystem /submission /deliverables -type f -newer"
          " /tmp/.harness_start -not -path '*/.*' -not -path '*/__pycache__/*'"
          " 2>/dev/null | head -5",
          60,
      )
    except taskbridge.TaskError:
      return ""
    if (result.get("output") or "").strip():
      self.draft_seen = True
      return ""
    left = self.session.time_left()
    late = left is not None and self.start_left and left < 0.6 * self.start_left
    if late:
      return (
          "\n[URGENT: a large part of the time is gone and no deliverable file"
          " exists yet. Stop analysing. Write every required deliverable now,"
          " complete and in its required format and path, with the results you"
          " already have; refine it afterwards.]"
      )
    return (
        "\n[Reminder: no deliverable file has been written yet. Write a"
        " complete first draft of every deliverable at its required path now,"
        " then keep improving it.]"
    )

  async def required_paths(self) -> list[str]:
    """Output paths the task names (with a folder) that do not exist yet."""
    text = self.session.instruction or ""
    found = []
    for m in re.finditer(r"`([^`\s]+/[^`\s/]+\.[A-Za-z0-9]{1,5})`", text):
      path = m.group(1)
      if path not in found and "*" not in path and "<" not in path:
        found.append(path)
    if not found:
      return []
    cmd = "; ".join(
        f"[ -e {shlex.quote(p if p.startswith("/") else posixpath.join(self.session.workdir or "/", p))} ] || echo {shlex.quote(p)}"
        for p in found[:40]
    )
    try:
      result = await self.session.exec(cmd, 30)
    except taskbridge.TaskError:
      return []
    missing = set((result.get("output") or "").split())
    # files already present at the start are inputs, not deliverables
    return [p for p in found[:40] if p in missing]

  async def broken_files(self) -> str:
    """Lists files written during the task that do not open, one per line."""
    folders = (
        f"{shlex.quote(self.session.workdir or '/filesystem')} /output /outputs"
        " /app /filesystem /submission /deliverables"
    )
    try:
      result = await self.session.exec(FILE_CHECK % folders, 120)
    except taskbridge.TaskError:
      return ""
    lines = [
        x
        for x in (result.get("output") or "").splitlines()
        if x.startswith("- ")
    ]
    return "\n".join(lines)[:3000]

  async def misplaced_files(self) -> str:
    """Finds files in /output(s) when the task means a folder of its own.

    A task that says `output/` without a leading slash means the folder in the
    working directory; files at the root of the container are not collected.
    """
    task, workdir = self.session.instruction, self.session.workdir or ""
    if workdir in ("", "/"):
      return ""
    for name in ("output", "outputs"):
      if re.search(rf"(?<![\w./-])/{name}\b", task) or not re.search(
          rf"(?<![\w/-])(?:\./)?{name}/", task
      ):
        continue
      try:
        result = await self.session.exec(
            f"find /{name} -type f -newer /tmp/.harness_start 2>/dev/null"
            " | head -20",
            30,
        )
      except taskbridge.TaskError:
        return ""
      found = (result.get("output") or "").strip()
      if found:
        return (
            f"The task's {name}/ folder is {posixpath.join(workdir, name)}, but"
            f" you wrote to /{name}, which is not collected:\n{found}\nCopy"
            " these files there (keep the names), check with ls, and use only"
            " that folder from now on."
        )
    return ""

  async def missing_outputs(self) -> list[str]:
    """Required output paths still absent from disk."""
    if not self.required:
      return []
    cmd = "; ".join(
        f"[ -e {shlex.quote(p if p.startswith("/") else posixpath.join(self.session.workdir or "/", p))} ] || echo {shlex.quote(p)}"
        for p in self.required
    )
    try:
      result = await self.session.exec(cmd, 30)
    except taskbridge.TaskError:
      return []
    gone = set((result.get("output") or "").split())
    return [p for p in self.required if p in gone]

  def wants_review(self) -> bool:
    """Whether to send the model back for a review pass before finishing."""
    if self.reviews >= self.max_reviews:
      return False
    left = self.session.time_left()
    if left is None:
      return self.reviews < 2
    if left <= self.review_min_sec + self.finish_margin:
      return False
    # passes beyond the second only while more than half the time is left
    # (fast models otherwise stop after a few minutes with time unused)
    return self.reviews < 2 or (
        bool(self.start_left) and left > 0.5 * self.start_left
    )

  async def run(self) -> str:
    """Runs the agent tool-calling loop until the task is complete.

    Returns:
      The final summary message produced by the agent.
    """
    mcp = await self.connect_mcp()
    try:
      await self.session.exec("mkdir -p /tmp/agent && touch /tmp/.harness_start", 30)
    except taskbridge.TaskError:
      pass
    env = ""
    try:
      found = (await self.session.exec(ENV_PROBE, 60)).get("output") or ""
      if "python modules:" in found:
        env = "\n\n[Task container: " + "; ".join(
            x for x in found.strip().splitlines()[:3]
        ) + ". No network access.]"
    except taskbridge.TaskError:
      pass
    self.required = await self.required_paths()
    if self.required:
      await self.session.log(f"required outputs: {len(self.required)} path(s)")
    left = self.session.time_left()
    self.start_left = left
    self.next_draft_time = (
        asyncio.get_running_loop().time() + DRAFT_CHECK_SEC
    )
    # time kept for the final summary: FINISH_MARGIN_SEC, or a quarter of a
    # short task's time
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )
    self.messages = [
        {
            "role": "system",
            "content": SYSTEM.format(
                workdir=self.session.workdir,
                mcp=mcp,
                minutes=int(left / 60) if left else "unlimited",
            ),
        },
        {"role": "user", "content": self.session.instruction + env},
    ]
    # head: the text of an answer cut off at the output limit
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.")
      try:
        reply = await self.complete(head=head)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering."
        )
      # what it streamed is the answer if the summary call fails too
      except CutOff:
        return await self.finish("Time is almost up.")
      if not reply.calls and not head and reply.text:
        leak = leaked_call(reply.text, {t["function"]["name"] for t in self.tools})
        if leak:
          await self.session.log(f"recovered a {leak[0]} call returned as text")
          reply.text, reply.finish = "", "tool_calls"
          reply.calls[0] = {
              "id": f"recovered_{self.tool_calls}",
              "name": leak[0],
              "arguments": leak[1],
              "extra": {},
              "function_extra": {},
          }
        elif HARMONY.search(reply.text):
          # a broken call or stray control tokens: never an answer
          await self.session.log(
              f"dropped a garbled reply: {reply.text[:300]!r}"
          )
          reply.text = ""
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        # A turn with neither (its output went to hidden reasoning, or a content
        # filter stopped it) is not sent back: endpoints refuse an assistant
        # message with null content and no tool calls.
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if text:
        self.session.final_message = text
      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          # cut off at the output limit: ask for the rest, and reset the
          # empty-turn count
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue
        if (
            visible(reply.text)
            and not self.draft_seen
            and self.no_file_pushes < MAX_NO_FILE_PUSHES
            and (left is None or left > self.finish_margin + 300)
        ):
          note = await self.draft_note()
          if not self.draft_seen:
            # wanting to stop with no deliverable on disk: the final answer
            # alone is rarely what is graded
            self.no_file_pushes += 1
            self.messages.append({
                "role": "user",
                "content": (
                    "No deliverable file has been written in the task folders"
                    " yet, and the reply alone is not the deliverable. Write"
                    " every deliverable the task asks for now, at its exact"
                    " path (for example under output/ if the task names it)"
                    " and in its required format, then finish. If work is"
                    " still open, go on with it: call a tool in this reply"
                    " instead of describing the next step."
                ),
            })
            await self.session.log("finish refused: no deliverable on disk")
            continue
        if visible(reply.text) and self.path_pushes < 3 and (
            left is None or left > self.finish_margin + 120
        ):
          missing = await self.missing_outputs()
          if missing:
            self.path_pushes += 1
            self.messages.append({
                "role": "user",
                "content": (
                    "These output paths named in the task do not exist on disk"
                    " (relative to " + str(self.session.workdir) + "): "
                    + ", ".join(missing)
                    + ". A file at any other path is not graded. Create each"
                    " one at exactly that path (check with ls), then finish."
                ),
            })
            await self.session.log(f"finish refused: {len(missing)} required path(s) missing")
            continue
        if (
            visible(reply.text)
            and self.broken_pushes < MAX_BROKEN_PUSHES
            and (left is None or left > self.finish_margin + 120)
        ):
          misplaced = await self.misplaced_files()
          if misplaced and not self.moved:
            self.moved = True
            self.messages.append({"role": "user", "content": misplaced})
            await self.session.log("finish refused: files in the wrong folder")
            continue
          broken = await self.broken_files()
          if broken:
            self.broken_pushes += 1
            self.messages.append({
                "role": "user",
                "content": (
                    "These files you wrote do not open, so they would be graded"
                    " as empty:\n" + broken + "\nWrite each one again with a"
                    " library that produces the format (python-docx, openpyxl,"
                    " reportlab, json), re-open it to check, then finish."
                ),
            })
            await self.session.log(
                f"finish refused: {broken.count(chr(10)) + 1} broken file(s)"
            )
            continue
        if (
            visible(reply.text)
            and self.review_calls == self.tool_calls
            and self.idle_reviews < MAX_IDLE_REVIEW_PUSHES
            and (left is None or left > self.finish_margin + 300)
        ):
          self.idle_reviews += 1
          self.messages.append({
              "role": "user",
              "content": (
                  "You answered the review without opening a file or running a"
                  " check. Do the review with tool calls: re-open each"
                  " deliverable, run the checks, fix what fails, then finish."
              ),
          })
          await self.session.log("review sent back: no tool was called")
          continue
        if visible(reply.text) and self.wants_review():
          self.reviews += 1
          self.review_calls, self.idle_reviews = self.tool_calls, 0
          if self.reviews == 1 and self.max_reviews > 1:
            self.messages.append({"role": "user", "content": CONFLICT_PROMPT})
            await self.session.log("review pass 1 (conflicts and premises)")
            continue
          extra = ""
          if self.reviews > 2:
            extra = (
                " This is review pass " + str(self.reviews) + ": focus on what"
                " the previous pass did not check, and on what is graded"
                " hardest: (1) re-run your checker on the final files and"
                " confirm every hard requirement passes with margin; (2) if"
                " there is a requirement/constraint register, re-scan the"
                " documents for governing requirements missing from it and"
                " verify each row's document, clause and value against the"
                " source text; (3) exact deliverable names, paths, formats,"
                " sheets and columns."
            )
          self.messages.append(
              {"role": "user", "content": REVIEW_PROMPT.format(extra=extra)}
          )
          await self.session.log(f"review pass {self.reviews}")
          continue
        if visible(reply.text) or nudges >= MAX_BLANK_TURNS:
          return text or self.session.final_message
        nudges += 1  # only consecutive empty turns end the run
        await self.session.log(
            f"blank turn {nudges} (finish={reply.finish}, reasoning"
            f" {len(reply.reasoning)} chars: {reply.reasoning[-200:]!r})"
        )
        if nudges % 4 == 0:
          self.messages.append({
              "role": "user",
              "content": (
                  "Your last replies were empty. Continue the task with one"
                  " function call to bash, read_file, write_file or edit_file;"
                  " when everything is done, answer with your summary of the"
                  " deliverables."
              ),
          })
        continue
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      self.tool_calls += len(reply.calls)
      now = asyncio.get_running_loop().time()
      if not self.draft_seen and (
          self.tool_calls >= self.next_draft_check
          or now >= self.next_draft_time
      ):
        self.next_draft_check = self.tool_calls + DRAFT_CHECK_EVERY
        self.next_draft_time = now + DRAFT_CHECK_SEC
        note = await self.draft_note()
        if note:
          self.messages[-1]["content"] += note
          await self.session.log(f"draft check: nudge sent ({note.strip()[:40]})")
        elif self.draft_seen:
          await self.session.log("draft check: deliverable file found")
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if self.prompt_tokens > self.compact_at():
        await self.compact()

  async def finish(self, why: str) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.

    Returns:
      The final summary text, falling back to `self.session.final_message`.
    """
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop working now and answer with your final "
            "summary: what you delivered, where, and the key results."
        ),
    })
    left = self.session.time_left()
    # the summary call gets taskbridge.time_share(left, 30) seconds, and at
    # least 5
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    return text or self.session.final_message

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools.

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.finish_margin if reserve is None else reserve
    waits = iter(RETRY_WAITS)
    plain = re.compile(r"response_format|json_schema|structured output", re.I)
    while True:
      try:
        gap = _last_call[0] + MIN_CALL_SEC - time.monotonic()
        if gap > 0:
          await asyncio.sleep(gap)
        _last_call[0] = time.monotonic()
        reply = await self.stream(self.messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.record(reply)
        return reply
      except openai.APIStatusError as exc:
        degraded = exc.status_code == 400 and "DEGRADED" in str(exc)
        if (
            exc.status_code == 400
            and self.json_actions
            and self.json_schema
            and plain.search(str(exc))
        ):
          # the format is still described in the prompt
          self.json_schema = False
          await self.session.log("endpoint refuses response_format; going on without")
          continue
        if (
            exc.status_code == 400
            and not degraded
            and await self.remedy(str(exc))
        ):
          continue
        if not (
            degraded
            or exc.status_code in (404, 408, 409, 429)
            or exc.status_code >= 500
        ):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      if isinstance(failure, openai.APIStatusError) and failure.status_code == 429:
        wait = random.randint(max(5, RATE_WAIT_MAX // 6), RATE_WAIT_MAX)
      else:
        wait = next(waits, None)
      if wait is None:
        # an overloaded or unreachable endpoint: keep waiting while time is left
        # rather than abandoning the task's work
        wait = RETRY_WAITS[-1]
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      # The conversation does not fit. Try in this order:
      # 1. fewer output tokens, when the error shows that alone makes room
      #    (restored as the prompt shrinks);
      # 2. compact() what the model has already read;
      # 3. fewer output tokens anyway, when the error did not give the
      #    prompt's size;
      # 4. cut_unread(), the tool results the model has not read yet.
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if calls now go to the Responses API.
    """
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if the token limit parameter was switched to `max_tokens`.
    """
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it.

    A model without reasoning, or a server that does not know the parameter,
    answers `400` naming it (`reasoning.effort` on the Responses API).

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `reasoning_effort` was being sent and is now dropped.
    """
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `output_ceiling` was reduced, else `False`.
    """
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`.

    Args:
      error: Error message string from a context-length `APIStatusError`.

    Returns:
      `True` if both `context_window` and `prompt_tokens` are now known.
    """
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window.

    Returns:
      Available tokens beside the prompt, or `None` if the window size is
      unknown.
    """
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call.

    Returns:
      `output_ceiling`, clamped down to `room()` when known (never below
      `MIN_OUTPUT`).
    """
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction.

    Returns:
      `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
      requires more room for output.
    """
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token.

    Skips `output_items`, which repeat a Responses API turn's text and calls
    plus encrypted reasoning whose length does not track its token count.

    Returns:
      Estimated number of tokens in `self.messages`.
    """
    return (
        sum(
            len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
            for m in self.messages
        )
        // 4
    )

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end.

    If `head` is provided and the stream is cut off or cancelled, updates
    `self.session.final_message` with `visible(head + reply.text)`.

    Args:
      messages: Conversation message list to send.
      tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
      reserve: Seconds to hold back before the session deadline.
      head: Prefix text from an earlier truncated response, or `None`.

    Returns:
      The accumulated `Reply` instance.

    Raises:
      CutOff: If the stream times out at `left - reserve`.
      asyncio.CancelledError: If the task is cancelled during streaming.
    """
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      act = self.json_actions and tool_choice != "none"
      if not self.json_actions:
        how = {"tools": self.tools, "tool_choice": tool_choice}
      elif act and self.json_schema:
        how = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "action",
                    "strict": True,
                    "schema": ACTION_SCHEMA,
                },
            }
        }
      else:
        how = {}
      stream = await client.chat.completions.create(
          model=MODEL,
          messages=(
              action_messages(messages, action_doc(self.tools) if act else "")
              if self.json_actions
              else marked(messages)
          ),
          **how,
          stream=True,
          stream_options={"include_usage": True},
          **self.effort,
          **{self.token_limit: self.max_output},
      )
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    if self.json_actions and tool_choice != "none" and reply.text:
      await self.unpack_action(reply)
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def unpack_action(self, reply: Reply) -> None:
    """Turns a JSON action in `reply.text` into a tool call or the answer."""
    raw, reply.text = reply.text, ""
    parsed = read_action(raw)
    if parsed is None:
      if reply.finish == "length":
        # reported back as a cut-off call, with advice to write in parts
        name, arguments = "write_file", raw
      else:
        await self.session.log(f"unreadable action: {raw[:200]!r}")
        return
    else:
      action, target, text = parsed
      if action == "finish":
        reply.text = text
        return
      name = action
      if action == "bash":
        args = {"command": text}
        if target.isdigit() and int(target) > 0:
          args["timeout_sec"] = int(target)
      elif action == "write_file":
        args = {"path": target, "content": text}
      elif action == "read_file":
        args = {"path": target}
      else:
        name = target or "tool"
        try:
          args = json.loads(text or "{}")
        except ValueError:
          args = text
      arguments = args if isinstance(args, str) else json.dumps(args)
    reply.calls = {
        0: {
            "id": f"call_{self.tool_calls}",
            "name": name,
            "arguments": arguments,
            "extra": {},
            "function_extra": {},
        }
    }
    if reply.finish == "stop":
      reply.finish = "tool_calls"

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`.

    Keeps the conversation in Chat Completions format and converts it on each
    call via `response_input`. Because `store=False`, each response's output
    items (including encrypted reasoning) are saved and echoed back on
    subsequent turns. If the stream ends before `response.completed` or
    `response.incomplete`, `reply.finish` remains `None` so the call is retried.

    Args:
      reply: The `Reply` to populate as events arrive.
      messages: Conversation message list to send.
      tool_choice: `"auto"` or `"none"`.

    Raises:
      StreamCut: If the stream reports a transient error.
      StreamBadRequest: If the stream reports a non-retryable bad request.
    """
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in self.tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage.

    Args:
      reply: Completed `Reply` from `stream()`.
    """
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present.

    Args:
      reply: Completed `Reply` whose `usage` should be reported.
    """
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output.

    Args:
      name: Tool function name (`bash`, `read_file`, `write_file`, `edit_file`,
        `mcp_find`, `mcp_call`, or a direct MCP tool name).
      args: Parsed tool arguments dictionary.

    Returns:
      The tool output or error string.
    """
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      return (
          clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute.

    Args:
      path: Absolute or workdir-relative file path.

    Returns:
      The resolved container path string.
    """
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container.

    Args:
      command: Shell command string to run.
      timeout_sec: Timeout in seconds, cut to end before the time kept for the
        final summary.

    Returns:
      Formatted exit code and command output string.
    """
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary or empty.
    """
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container.

    Args:
      path: Destination file path inside the task container.
      content: Text content to write.
      append: Whether to append to the file instead of overwriting.

    Returns:
      Confirmation string with the resulting file size in bytes.
    """
    size = await self.session.write_file(
        self.path(path), content, append=bool(append)
    )
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container.

    Args:
      path: Target file path inside the task container.
      old_text: Substring to search for.
      new_text: Replacement string.
      replace_all: Whether to replace all occurrences instead of requiring one.

    Returns:
      Confirmation string or an error message if `old_text` is missing or
      ambiguous.
    """
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn.

    Returns:
      List of unread `"tool"` role message dictionaries.
    """
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history without modifying unread tool results.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call. Claude's thinking blocks stay on the kept turns: a block's
    signature does not depend on the turns before it, and Claude refuses a tool
    loop whose newest turn lost its block.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      `True` if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    # with `force`, the endpoint's own count of the prompt wins when it is
    # larger: the estimate can run low
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m["content"]) > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... removed to save context; run the tool again if needed"
            " ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if (
          not force
          or not self.context_window
          or self.prompt_tokens <= self.compact_at()
      ):
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)
    try:
      notes = await self.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          "none",
          self.finish_margin,
      )
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )
      return bool(cuts)
    await self.report(notes)
    if notes.finish is None:
      await self.session.log(
          "context: the notes were cut short, so the turns are kept"
      )
      return bool(cuts)
    text = visible(notes.text)
    if not text:
      await self.session.log(
          "context: the notes came back empty, so the turns are kept"
      )
      return bool(cuts)
    if notes.finish == "length":
      text += "\n[the notes were cut off at the output limit]"
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your notes on the work so far (earlier "
                "turns were removed to save context):\n"
                + text
            ),
        }]
        + self.messages[cut:]
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full.

    Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal share
    of the remaining context window (or halves it when the window size is
    unknown).

    Returns:
      `True` if at least one unread tool result was shortened, else `False`.
    """
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      # a share within 100 characters of the size would barely shrink it
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True


async def solve(session: taskbridge.Session) -> str:
  """Runs `Agent` on `session` and returns the final answer.

  Args:
    session: Active task session.

  Returns:
    The final summary string returned by the agent.
  """
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  budget = float(os.environ.get("TIME_BUDGET_SEC") or 0)
  if budget > 0:
    # the harness's own time budget: finish well before the task's limit
    import time  # pylint: disable=g-import-not-at-top
    own = time.monotonic() + budget
    session.deadline = own if session.deadline is None else min(
        session.deadline, own
    )
  return await Agent(session).run()


