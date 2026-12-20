# harness-harbor

Belvedir's driver for **Harbor-format benchmark suites**: Terminal-Bench,
SWE-bench Verified, τ³-bench, GAIA, Aider polyglot and any other dataset on
[hub.harborframework.com](https://hub.harborframework.com/datasets). The suite
brings its own tasks and grading; this driver picks the agent scaffold, wires
the model under test, runs `harbor run`, and writes Belvedir's `results.json`.

It is the catalog driver behind the complete-suite entries on Belvedir's Public
Benchmarks page. It also runs anywhere with Docker (`HARBOR_ENV=docker`).

## Contract

| Env | Meaning |
|---|---|
| `MODEL`, `MODEL_API_BASE`, `MODEL_API_KEY` | the model under test (Belvedir's standard harness contract; OpenRouter base by default) |
| `HARBOR_DATASET` | hub dataset `org/name[@version]` — the catalog preset fills it. Alternatively the platform sets `BELVEDIR_HARBOR_BUNDLE_URL`, an exported Belvedir environment the driver materializes and runs with `harbor run -p` |
| `HARBOR_AGENT` | Harbor agent scaffold, default `terminus-2` (`claude-code`, `codex`, `openhands`, … also work); `belvedir` = the Belvedir external agent (one model call per task via the `MODEL_*` contract, traced into the project) |
| `HARBOR_ENV` | Harbor backend, default `modal`; `sail` for Sail sandboxes; `docker` for local runs |
| `HARBOR_N_TASKS` | task cap. A hub suite defaults to 5 (`0` = the whole suite); an exported Belvedir environment runs whole unless a number is given. The Belvedir sandbox caps a run at 1h; Terminal-Bench 2.1 with terminus-2 ran ~8 min/task at concurrency 4 on Modal |
| `HARBOR_TASK_NAMES` | comma-separated task names or globs to include |
| `HARBOR_CONCURRENCY` | concurrent trials, default 4 (16 on Sail) |
| `HARBOR_MODEL` | raw Harbor/LiteLLM model id, bypassing the `MODEL_*` mapping |
| `BELVEDIR_TASK_ATTEMPTS` | attempts per task |
| `BELVEDIR_RUN_DEADLINE_SEC` | seconds the driver may run before it stops Harbor and reports the tasks that finished, default 3000. The Belvedir sandbox is killed at 1h, and a killed run reports nothing |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | with `HARBOR_ENV=modal`: the Modal account hosting the per-task containers. Bring your own — Belvedir never puts platform credentials in a sandbox |
| `SAIL_API_KEY` | with `HARBOR_ENV=sail`: the Sail account hosting the per-task sandboxes. `SAIL_APP` names the Sail app they are created in (default `belvedir-harbor`) |

Output: `results.json` with `score` (mean reward over trials, errored trials
count as 0; an `AgentTimeoutError` is a failed attempt, scored 0 and counted in `timed_out`, not an error), `total`, `passed`, `errored`, `container_sec` (summed per-task
container wall time — what the platform meters for managed Modal), per-task
rewards and errors, the dataset/agent/model, and Harbor's version. When more than 30% of trials error
the driver exits scoreless rather than report a number that measures the
infrastructure.

A run that is cut short still reports. When the time limit is reached the
driver stops Harbor and scores the tasks that finished (`stopped_early:
"time"`). A trial that dies because the model key has no budget left is left
out of the score instead of counted as 0 (`stopped_early: "budget"`). Both
count such trials in `not_run`; a run with no finished task fails with the
reason.

## Agents and suites on OpenRouter

Each agent is handed the key the way it reads one: `openrouter/...` where
Harbor supports it, the OpenAI-compatible API for OpenClaw, Codex, Goose, Aider
and Qwen Code, and the Anthropic API for Claude Code. All of those passed
Harbor's hello-world task. τ³-bench plays its customer, and grades some
answers, with a model of its own (`gpt-5.2`): on OpenRouter it uses the run's
key, so that usage counts toward the run.

The suite's task images clone the newest tau2-bench, whose 2.0.0 (Oct 2026)
changed the call the suite's April grader makes; every task then scored 0 with
no error. The driver downloads the tasks it will run and pins that clone to
the code of the week the suite was published (`PINNED_SUITES` in `run.py`).
Its tools are an MCP server, so run it with an agent that speaks MCP, such as
`codex`.

`scaffolds.py` adds agents Harbor has no support for: Prime Agent, a minimal
Mastra agent (one model with a shell), and Hermes with its install check
repaired. They run on OpenRouter models only.

## Sail

With `HARBOR_ENV=sail` each trial runs in its own Sailbox through Sail's
Harbor integration (`sail.harbor:SailboxEnvironment`, from the `sail`
package). A task's Dockerfile is built once per Sail organization and cached,
so later runs start a sandbox in about a second. Each Sailbox is given a
maximum lifetime a little past the driver's own stop time, so nothing is left
running if the run dies. Failures of the sandbox service itself (a refused
upload or create, a lost connection or host) are retried up to twice; a task
failing is not. Sail has no GPUs, and task images must be Debian or Ubuntu
based.

## Traces

The Belvedir agent traces its own model call. Harbor's built-in agents call
the model themselves, so after the run the driver reads each trial's
`agent/trajectory.json` (Harbor's ATIF format) and sends it to Belvedir as one
session per trial: an LLM span per model reply and a tool span per tool call
(`trajectory_traces.py`). It needs `BELVEDIR_API_KEY` and `BELVEDIR_BASE_URL`,
which the platform sets; without them nothing is sent. `traced_sessions` in
the results says how many trials were sent.

## Model mapping

Harbor's agents resolve models through LiteLLM-style ids and provider env
vars. `MODEL_*` maps onto that: an OpenRouter base (or an `sk-or-` key) becomes
`openrouter/<vendor/model>` + `OPENROUTER_API_KEY`; any other explicit base
becomes `openai/<model>` + `OPENAI_API_BASE` (any OpenAI-compatible endpoint,
including a Belvedir router key); no base infers the vendor from the id.

## Local run

```bash
pip install -r requirements.txt            # in the Belvedir sandbox: pip install --break-system-packages -r requirements.txt (Debian, PEP 668)
export HARBOR_DATASET=harbor/hello-world HARBOR_ENV=docker HARBOR_AGENT=oracle MODEL=openai/gpt-4.1-mini MODEL_API_KEY=$OPENROUTER_API_KEY
python run.py && cat results.json
```

`belvedir_harbor/` is a vendored mirror of the platform repo's `harbor/belvedir_harbor`
(synced there by `scripts/sync-harness-harbor.sh`); edit it upstream, not here.

Tests: `python3 test/run-tests.py`.
