"""Pure-function tests for the driver. Run: python3 test/run-tests.py"""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("run", Path(__file__).resolve().parents[1] / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)

failures = 0


def check(name, cond, detail=""):
    global failures
    print(("ok   " if cond else "FAIL ") + name + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


# model mapping
m, e = run.model_args("openai/gpt-4.1-mini", "https://openrouter.ai/api/v1", "sk-or-x")
check("openrouter base → openrouter/ id", m == "openrouter/openai/gpt-4.1-mini" and e == {"OPENROUTER_API_KEY": "sk-or-x"})
m, e = run.model_args("gpt-4.1-mini", "", "sk-or-x")
check("sk-or key, no base → openrouter with inferred vendor", m == "openrouter/openai/gpt-4.1-mini")
m, e = run.model_args("openrouter/anthropic/claude-haiku-4-5", "https://openrouter.ai/api/v1", "k")
check("openrouter/ prefix not doubled", m == "openrouter/anthropic/claude-haiku-4-5")
m, e = run.model_args("my-ft-model", "https://api.together.xyz/v1", "tk")
check("explicit base → openai/ compatible", m == "openai/my-ft-model" and e == {"OPENAI_API_KEY": "tk", "OPENAI_API_BASE": "https://api.together.xyz/v1", "OPENAI_BASE_URL": "https://api.together.xyz/v1"})
m, e = run.model_args("openai/gpt-4.1-mini", "https://openrouter.ai/api/v1", "sk-or-x", agent="openclaw")
check("openclaw reaches OpenRouter as the openai provider", m == "openai/openai/gpt-4.1-mini" and e["OPENAI_BASE_URL"] == "https://openrouter.ai/api/v1" and e["OPENAI_API_KEY"] == "sk-or-x")
for a in ("codex", "goose", "aider", "qwen-coder"):
    m, e = run.model_args("openai/gpt-5-mini", "https://openrouter.ai/api/v1", "sk-or-x", agent=a)
    check(f"{a} reaches OpenRouter as the openai provider", m == "openai/openai/gpt-5-mini" and e["OPENAI_BASE_URL"] == "https://openrouter.ai/api/v1")
m, e = run.model_args("anthropic/claude-haiku-4-5", "https://openrouter.ai/api/v1", "sk-or-x", agent="claude-code")
check("claude-code reaches OpenRouter over Anthropic's API", m == "anthropic/anthropic/claude-haiku-4-5" and e["ANTHROPIC_BASE_URL"] == "https://openrouter.ai/api" and e["ANTHROPIC_AUTH_TOKEN"] == "sk-or-x")
e = run.suite_model_env("sierra-research/tau3-bench@1", "https://openrouter.ai/api/v1", "sk-or-x")
check("tau3-bench gets a model for its customer", e["OPENAI_API_KEY"] == "sk-or-x" and e["TAU2_USER_MODEL"] == "openai/openai/gpt-5.2")
check("no other suite gets one", run.suite_model_env("gaia/gaia", "https://openrouter.ai/api/v1", "sk-or-x") == {})
check("our own scaffolds are found by name", run.agent_arg("mastra") == "scaffolds:MastraAgent" and run.agent_arg("hermes") == "scaffolds:HermesAgent" and run.agent_arg("codex") == "codex")
import tempfile as _tmp
from pathlib import Path as _P
with _tmp.TemporaryDirectory() as _d:
    for _sub in ("environment", "environment/runtime-server"):
        (_P(_d) / _sub).mkdir(parents=True, exist_ok=True)
        (_P(_d) / _sub / "Dockerfile").write_text(f"FROM x\nRUN apt-get install git \\\n    && {run.TAU2_CLONE} \\\n    && pip install y\n")
    check("tau2-bench is pinned in every image of a task", run.pin_tau2(_P(_d)) == 2 and all(
        f"checkout -q {run.TAU2_COMMIT}" in f.read_text() and "--depth=1" not in f.read_text() for f in _P(_d).rglob("Dockerfile")))
    check("a task with nothing to pin says so", run.pin_tau2(_P(_d)) == 0)
m, e = run.model_args("claude-sonnet-4-5", "", "ak")
check("no base, claude → anthropic", m == "anthropic/claude-sonnet-4-5" and e == {"ANTHROPIC_API_KEY": "ak"})
m, e = run.model_args("gpt-5", "", "ok")
check("no base, gpt → openai", m == "openai/gpt-5" and e == {"OPENAI_API_KEY": "ok"})
try:
    run.model_args("mistral-large", "", "k")
    check("unknown vendor refuses", False)
except ValueError as ex:
    check("unknown vendor refuses", "MODEL_API_BASE" in str(ex))
m, e = run.model_args("", "", "k", raw_override="gemini/gemini-2.5-pro")
check("HARBOR_MODEL override passes through", m == "gemini/gemini-2.5-pro" and "OPENAI_API_KEY" in e)

# command
cmd = run.build_command({"dataset": "terminal-bench/terminal-bench-2-1", "env": "modal", "agent": "terminus-2",
                         "model": "openrouter/openai/gpt-5", "concurrency": 4, "jobs_dir": Path("jobs"),
                         "n_tasks": 10, "task_names": ["hello*", "fix-git"], "attempts": 3})
check("command shape", cmd == ["harbor", "run", "-d", "terminal-bench/terminal-bench-2-1", "-e", "modal", "-a", "terminus-2",
                                "-m", "openrouter/openai/gpt-5", "-n", "4", "-o", "jobs", "-y", "-q", "-l", "10",
                                "-i", "hello*", "-i", "fix-git", "-k", "3"], str(cmd))
cmd = run.build_command({"dataset": "d", "env": "docker", "agent": "oracle", "model": "m", "concurrency": 1, "jobs_dir": Path("j"), "n_tasks": None, "task_names": [], "attempts": 1})
check("no optional flags when unset", "-l" not in cmd and "-i" not in cmd and "-k" not in cmd)

# Sail backend
base_cfg = {"dataset": "d", "env": "sail", "agent": "terminus-2", "model": "m", "concurrency": 16, "jobs_dir": Path("j"), "n_tasks": 5, "task_names": [], "attempts": 1, "sandbox_lifetime_sec": 3600.0}
cmd = run.build_command(base_cfg)
check("sail runs through Sail's Harbor integration", cmd[cmd.index("-e") + 1] == run.SAIL_ENV_IMPORT, str(cmd))
check("sail sandboxes get an app and a lifetime", "app_name=" + run.SAIL_APP in cmd and "max_lifetime_seconds=3600" in cmd, str(cmd))
check("sail retries service failures only", cmd[cmd.index("-r") + 1] == str(run.SAIL_MAX_RETRIES) and [cmd[i + 1] for i, a in enumerate(cmd) if a == "--retry-include"] == list(run.SAIL_RETRY_EXCEPTIONS) and "AgentTimeoutError" not in cmd, str(cmd))
cmd = run.build_command({**base_cfg, "sail_app": "evals"})
check("SAIL_APP names the app", "app_name=evals" in cmd)
cmd = run.build_command({**base_cfg, "env": "modal"})
check("modal runs are unchanged", cmd[cmd.index("-e") + 1] == "modal" and "--ek" not in cmd and "-r" not in cmd, str(cmd))

# aggregation
with tempfile.TemporaryDirectory() as d:
    job = Path(d)
    def trial(name, reward=None, exc=None, rewards=None):
        (job / name).mkdir()
        r = {"task_name": name.split("__")[0], "trial_name": name, "verifier_result": {"rewards": rewards if rewards is not None else ({"reward": reward} if reward is not None else {})},
             "exception_info": exc, "agent_info": {"name": "terminus-2"}, "agent_result": {"n_input_tokens": 10, "n_output_tokens": 5}}
        (job / name / "result.json").write_text(json.dumps(r))
    trial("a__1", reward=1.0)
    trial("b__2", reward=0.0)
    trial("c__3", rewards={"reward": 0.5})
    trial("d__4", exc={"exception_type": "RuntimeError", "exception_message": "boom"})
    trial("e__5", rewards={"accuracy": 1.0, "speed": 0.0})
    trial("f__6", exc={"exception_type": "AgentTimeoutError", "exception_message": "agent exceeded 1800s"})
    agg = run.aggregate(job)
    check("counts", agg["total"] == 6 and agg["passed"] == 3 and agg["errored"] == 1 and agg["timed_out"] == 1, str({k: agg[k] for k in ("total","passed","errored","timed_out")}))
    check("score averages with errored and timed-out as 0", abs(agg["score"] - (1 + 0 + 0.5 + 0 + 0.5 + 0) / 6) < 1e-9, str(agg["score"]))
    check("timeout is not an error", agg["tasks"][5]["error"] is None and agg["tasks"][5]["timed_out"] is True)
    check("error recorded", agg["tasks"][3]["error"] == "RuntimeError: boom")
    check("multi-metric mean", agg["tasks"][4]["score"] == 0.5)
    check("error rate excludes timeouts", abs(agg["error_rate"] - 1 / 6) < 1e-9)

# bundle materialization + agent mapping
check("belvedir agent maps to import path", run.agent_arg("belvedir") == run.BELVEDIR_AGENT_IMPORT and run.agent_arg("terminus-2") == "terminus-2")
cmd = run.build_command({"dataset": "belvedir:x", "dataset_path": Path("dataset"), "env": "modal", "agent": "belvedir", "model": "openai/gpt-4.1-mini", "concurrency": 2, "jobs_dir": Path("jobs"), "n_tasks": None, "task_names": [], "attempts": 1})
check("bundle run uses -p and the agent import path", cmd[2:4] == ["-p", "dataset"] and "-d" not in cmd and run.BELVEDIR_AGENT_IMPORT in cmd, str(cmd))
with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "ds"
    n = run.materialize_bundle({"files": {"README.md": "r", "task-001/task.toml": "t", "task-001/solution/solve.sh": "#!/bin/bash\n"},
                                "shared": {"tests/test.sh": "#!/bin/bash\n", "tests/verify.py": "print(1)\n"},
                                "taskDirs": ["task-001"], "executable": ["tests/test.sh", "solution/solve.sh"]}, out)
    check("bundle file count", n == 5, str(n))
    check("shared files land in the task dir", (out / "task-001/tests/verify.py").read_text() == "print(1)\n")
    check("scripts executable", os.access(out / "task-001/tests/test.sh", os.X_OK) and os.access(out / "task-001/solution/solve.sh", os.X_OK) and not os.access(out / "task-001/task.toml", os.X_OK))
    try:
        run.materialize_bundle({"files": {"../escape": "x"}}, out)
        check("path escape refused", False)
    except RuntimeError:
        check("path escape refused", True)
# trials that were never really attempted
with tempfile.TemporaryDirectory() as d:
    job = Path(d)
    def trial2(name, reward=None, exc=None):
        (job / name).mkdir()
        (job / name / "result.json").write_text(json.dumps({"task_name": name, "trial_name": name,
            "verifier_result": {"rewards": {"reward": reward} if reward is not None else {}}, "exception_info": exc}))
    trial2("a__1", reward=1.0)
    trial2("b__2", reward=0.0)
    trial2("c__3", exc={"exception_type": "CancelledError", "exception_message": ""})
    trial2("d__4", exc={"exception_type": "APIError", "exception_message": "OpenrouterException - Key limit exceeded"})
    trial2("e__5", exc={"exception_type": "BadRequestError", "exception_message": "This request requires more credits, or fewer max_tokens"})
    agg = run.aggregate(job)
    check("interrupted and out-of-budget trials are not scored", agg["total"] == 2 and agg["score"] == 0.5 and agg["errored"] == 0, str({k: agg[k] for k in ("total", "score", "errored")}))
    check("they are counted as not run", agg["not_run"] == 3 and agg["out_of_budget"] == 2, str((agg["not_run"], agg["out_of_budget"])))

# trajectories → traces
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trajectory_traces as tt
with tempfile.TemporaryDirectory() as d:
    trial_dir = Path(d) / "task-001__abc"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "agent" / "trajectory.json").write_text(json.dumps({
        "schema_version": "ATIF-v1.7",
        "agent": {"name": "terminus-2", "version": "2.0.0", "model_name": "openrouter/x/y"},
        "steps": [
            {"step_id": 1, "source": "user", "timestamp": "2026-12-19T02:43:43+00:00", "message": "Do the task."},
            {"step_id": 2, "source": "agent", "timestamp": "2026-12-19T02:43:45+00:00", "model_name": "x/y", "message": "Plan: write it.",
             "tool_calls": [{"tool_call_id": "c1", "function_name": "bash_command", "arguments": {"keystrokes": "echo hi\n"}},
                            {"tool_call_id": "c2", "function_name": "mark_task_complete", "arguments": {}}],
             "observation": {"results": [{"source_call_id": "c1", "content": "hi"}]},
             "metrics": {"prompt_tokens": 800, "completion_tokens": 100}},
            {"step_id": 3, "source": "agent", "timestamp": "2026-12-19T02:43:47+00:00", "message": [{"type": "text", "text": "Done."}]},
        ],
    }))
    spans = tt.trial_spans(trial_dir, "harbor-run-task-001__abc", {"trial": "task-001__abc", "reward": 1.0})
    def attrs(span):
        return {a["key"]: list(a["value"].values())[0] for a in span["attributes"]}
    llm = [s for s in spans if s["name"] == "chat completion"]
    tools = [s for s in spans if s["name"].endswith(".tool")]
    check("one LLM span per model reply, one tool span per tool call", len(llm) == 2 and len(tools) == 2, str([s["name"] for s in spans]))
    a = attrs(llm[0])
    check("first reply sees the task and carries its tool calls", a["gen_ai.prompt.0.content"] == "Do the task." and "bash_command(" in a["gen_ai.completion.0.content"] and a["gen_ai.usage.input_tokens"] == 800.0)
    check("session and model", a["traceloop.association.properties.session_id"] == "harbor-run-task-001__abc" and a["gen_ai.request.model"] == "x/y")
    b = attrs(llm[1])
    check("later reply sees the earlier reply and the tool output", b["gen_ai.prompt.1.role"] == "assistant" and b["gen_ai.prompt.2.content"] == "hi" and b["gen_ai.completion.0.content"] == "Done.")
    t = attrs(tools[0])
    check("tool span carries input and output under its LLM span", t["traceloop.span.kind"] == "tool" and t["traceloop.entity.name"] == "bash_command" and t["traceloop.entity.output"] == "hi" and tools[0]["parentSpanId"] == llm[0]["spanId"])
    check("call spans one trace", len({s["traceId"] for s in spans}) == 1 and len({s["spanId"] for s in spans}) == len(spans))
    check("no trajectory → no spans", tt.trial_spans(Path(d) / "missing", "s") == [])
    big = "x" * 50_000
    check("long text is clipped", len(tt._clip(big, tt.MAX_MESSAGE_CHARS)) < 9_000)
    many = [{"traceId": "t", "spanId": str(i), "attributes": [tt._attr("k", "y" * 200_000)]} for i in range(40)]
    check("batches stay under the byte cap", all(len(tt._body(b)) <= tt.MAX_BODY_BYTES for b in tt._batches(many)) and sum(len(b) for b in tt._batches(many)) == 40)
    sent = tt.upload_job_traces(Path(d), base_url="", api_key="", run_id="r")
    check("no endpoint → nothing sent, no error", sent == {"sessions": 0, "spans": 0})

check("elapsed parsing", run._elapsed_sec("2026-09-02T20:05:58.100000+00:00", "2026-09-02T20:07:03.600000+00:00") == 65.5 and run._elapsed_sec(None, "x") is None)

if failures:
    sys.exit(f"{failures} failing")
print("all tests passed")
