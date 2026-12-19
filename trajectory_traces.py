"""Send what a Harbor agent did in each trial to Belvedir as traces.

The Belvedir agent traces its own model call through the SDK. Harbor's
built-in agents (terminus-2, openclaw, ...) call the model themselves, so a
run with one of them used to leave a score and nothing to open. Those agents
do write what happened: `<trial>/agent/trajectory.json`, in Harbor's ATIF
format (a list of steps: the task, then one step per model reply with its
tool calls, the tool output and token counts). This module turns each
trajectory into OTLP JSON spans the platform already reads (the OpenLLMetry
`gen_ai.prompt.{i}.*` / `gen_ai.completion.0.*` keys, one LLM span per
model reply and one tool span per tool call) and POSTs them to
`/api/v1/traces` with the run's own key, one session per trial, named like
the Belvedir agent names its sessions so both kinds of run read alike.

Standard library only. Nothing here may fail a run: a trial with no
trajectory, an unreadable file or a refused upload is logged and skipped.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

# The ingest route caps a request at 1000 spans / 5 MB; stay well under both.
BATCH_SPANS = 100
MAX_BODY_BYTES = 3_000_000
# One message's text, and how much history one LLM span carries. A terminal
# agent's history grows with every step, and each span repeats it: without
# these a 200-step trial would upload megabytes per span.
MAX_MESSAGE_CHARS = 8_000
MAX_HISTORY_MESSAGES = 12
MAX_STEPS_PER_TRIAL = 400
MAX_TOOL_IO_CHARS = 16_000


def _attr(key: str, value) -> dict:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, (int, float)):
        return {"key": key, "value": {"doubleValue": float(value)}}
    return {"key": key, "value": {"stringValue": str(value)}}


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    # Keep both ends: a terminal dump's last lines matter as much as its first.
    half = limit // 2
    return text[:half] + f"\n… [{len(text) - limit} characters left out] …\n" + text[-half:]


def _text(content) -> str:
    """A step message or tool output as text. ATIF allows a string or a list
    of content parts; anything that is not text is named, not embedded."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                else:
                    parts.append(f"[{part.get('type') or 'attachment'}]")
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False, default=str)


def _nanos(stamp) -> int:
    try:
        dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return 0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1_000_000_000)


def _hex(seed: str, length: int = 32) -> str:
    return uuid.uuid5(uuid.NAMESPACE_OID, seed).hex[:length]


def _tool_calls_text(calls: list) -> str:
    lines = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        args = json.dumps(call.get("arguments") or {}, ensure_ascii=False, default=str)
        lines.append(f"{call.get('function_name') or 'tool'}({args})")
    return "\n".join(lines)


def _observation_by_call(step: dict) -> tuple[dict, str]:
    """Tool output keyed by the call it answers, plus everything joined (what
    the agent reads next, and the fallback when outputs carry no call id)."""
    by_call: dict = {}
    every = []
    results = ((step.get("observation") or {}).get("results")) or []
    for result in results:
        if not isinstance(result, dict):
            continue
        text = _text(result.get("content"))
        if not text:
            continue
        every.append(text)
        if result.get("source_call_id"):
            by_call[result["source_call_id"]] = text
    return by_call, "\n".join(every)


def trial_spans(trial_dir: Path, session_id: str, meta: dict | None = None) -> list[dict]:
    """The spans of one trial, or [] when it left no readable trajectory."""
    path = trial_dir / "agent" / "trajectory.json"
    try:
        trajectory = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    steps = trajectory.get("steps")
    if not isinstance(steps, list) or not steps:
        return []
    agent = trajectory.get("agent") if isinstance(trajectory.get("agent"), dict) else {}
    trace_id = _hex(f"trace:{session_id}")
    common = [
        _attr("traceloop.association.properties.session_id", session_id),
        _attr("harbor.agent", agent.get("name") or "agent"),
    ]
    for key, value in (meta or {}).items():
        if value is not None and value != "":
            common.append(_attr(f"harbor.{key}", value))

    spans: list[dict] = []
    history: list[dict] = []
    last_ns = 0
    for step in steps[:MAX_STEPS_PER_TRIAL]:
        if not isinstance(step, dict):
            continue
        source = step.get("source")
        message = _clip(_text(step.get("message")), MAX_MESSAGE_CHARS)
        at_ns = _nanos(step.get("timestamp")) or last_ns or int(time.time() * 1e9)
        if source != "agent":
            history.append({"role": "system" if source == "system" else "user", "content": message})
            last_ns = at_ns
            continue

        calls = [c for c in (step.get("tool_calls") or []) if isinstance(c, dict)]
        calls_text = _tool_calls_text(calls)
        reply = message if not calls_text else (message + "\n\n" + calls_text if message else calls_text)
        step_id = step.get("step_id")
        llm_id = _hex(f"{session_id}:{step_id}:llm", 16)
        # The first message is the task; keep it, then the most recent ones.
        shown = history if len(history) <= MAX_HISTORY_MESSAGES else (
            history[:1] + history[-(MAX_HISTORY_MESSAGES - 1):]
        )
        attributes = list(common)
        attributes.append(_attr("llm.request.type", "chat"))
        model = step.get("model_name") or agent.get("model_name")
        if model:
            attributes.append(_attr("gen_ai.request.model", model))
            attributes.append(_attr("gen_ai.response.model", model))
        for i, m in enumerate(shown):
            attributes.append(_attr(f"gen_ai.prompt.{i}.role", m["role"]))
            attributes.append(_attr(f"gen_ai.prompt.{i}.content", m["content"]))
        attributes.append(_attr("gen_ai.completion.0.role", "assistant"))
        attributes.append(_attr("gen_ai.completion.0.content", reply))
        metrics = step.get("metrics") if isinstance(step.get("metrics"), dict) else {}
        for key, value in (
            ("gen_ai.usage.input_tokens", metrics.get("prompt_tokens")),
            ("gen_ai.usage.output_tokens", metrics.get("completion_tokens")),
        ):
            if isinstance(value, (int, float)) and value >= 0:
                attributes.append(_attr(key, int(value)))
        # ATIF stamps a step when the reply arrived; the call began when the
        # step before it ended.
        start_ns = last_ns if 0 < last_ns <= at_ns else at_ns
        spans.append(
            {
                "traceId": trace_id,
                "spanId": llm_id,
                "name": "chat completion",
                "kind": 1,
                "startTimeUnixNano": str(start_ns),
                "endTimeUnixNano": str(at_ns),
                "attributes": attributes,
                "status": {"code": 1},
            }
        )

        by_call, observed = _observation_by_call(step)
        for n, call in enumerate(calls):
            name = str(call.get("function_name") or "tool")
            output = by_call.get(call.get("tool_call_id"))
            if output is None and len(calls) == 1:
                output = observed
            tool_attrs = list(common)
            tool_attrs.append(_attr("traceloop.span.kind", "tool"))
            tool_attrs.append(_attr("traceloop.entity.name", name))
            tool_attrs.append(
                _attr(
                    "traceloop.entity.input",
                    _clip(json.dumps(call.get("arguments") or {}, ensure_ascii=False, default=str), MAX_TOOL_IO_CHARS),
                )
            )
            if output:
                tool_attrs.append(_attr("traceloop.entity.output", _clip(output, MAX_TOOL_IO_CHARS)))
            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": _hex(f"{session_id}:{step_id}:tool:{n}", 16),
                    "parentSpanId": llm_id,
                    "name": f"{name}.tool",
                    "kind": 1,
                    "startTimeUnixNano": str(at_ns + n + 1),
                    "endTimeUnixNano": str(at_ns + n + 1),
                    "attributes": tool_attrs,
                    "status": {"code": 1},
                }
            )

        history.append({"role": "assistant", "content": _clip(reply, MAX_MESSAGE_CHARS)})
        if observed:
            history.append({"role": "user", "content": _clip(observed, MAX_MESSAGE_CHARS)})
        last_ns = at_ns
    return spans


def _body(spans: list[dict]) -> bytes:
    return json.dumps(
        {
            "resourceSpans": [
                {
                    "resource": {"attributes": [_attr("service.name", "belvedir-harbor")]},
                    "scopeSpans": [{"spans": spans}],
                }
            ]
        }
    ).encode()


def _batches(spans: list[dict]):
    for i in range(0, len(spans), BATCH_SPANS):
        chunk = spans[i : i + BATCH_SPANS]
        pending = [chunk]
        while pending:
            part = pending.pop(0)
            if len(_body(part)) <= MAX_BODY_BYTES or len(part) == 1:
                yield part
            else:
                half = len(part) // 2
                pending = [part[:half], part[half:]] + pending


def _post(url: str, api_key: str, spans: list[dict]) -> None:
    request = urllib.request.Request(
        url,
        data=_body(spans),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()


def upload_job_traces(job_dir: Path, *, base_url: str, api_key: str, run_id: str, log=print) -> dict:
    """Upload every trial's trajectory under `job_dir`. Returns
    {"sessions": n, "spans": n} for what was sent. Never raises."""
    sent = {"sessions": 0, "spans": 0}
    if not base_url or not api_key:
        return sent
    url = base_url.rstrip("/")
    if not url.endswith("/api/v1/traces"):
        url += "/api/v1/traces"
    for result_path in sorted(job_dir.glob("*/result.json")):
        trial_dir = result_path.parent
        try:
            result = json.loads(result_path.read_text())
        except (OSError, ValueError):
            result = {}
        trial = result.get("trial_name") or trial_dir.name
        rewards = ((result.get("verifier_result") or {}).get("rewards")) or {}
        try:
            spans = trial_spans(
                trial_dir,
                f"harbor-{run_id or 'local'}-{trial}",
                {"trial": trial, "task": result.get("task_name"), "reward": rewards.get("reward")},
            )
        except Exception as error:  # a malformed trajectory must not fail the run
            log(f"traces: {trial}: could not read the trajectory ({error})")
            continue
        if not spans:
            continue
        try:
            for batch in _batches(spans):
                _post(url, api_key, batch)
        except (urllib.error.URLError, OSError, ValueError) as error:
            log(f"traces: {trial}: upload failed ({error})")
            continue
        sent["sessions"] += 1
        sent["spans"] += len(spans)
    return sent
