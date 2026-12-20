"""Agents Harbor has no built-in support for, installed in the task's container
the way Harbor installs its own. Each runs on OpenRouter only: run.py passes
the model as `openrouter/<vendor>/<model>` with OPENROUTER_API_KEY.
"""

from __future__ import annotations

import shlex
from typing import override

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.installed.hermes import Hermes
from harbor.agents.installed.node_install import nvm_node_install_snippet
from harbor.agents.model_connection import ModelConnectionSpec
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class _OpenRouterAgent(BaseInstalledAgent):
    MODEL_CONNECTION = ModelConnectionSpec(passthrough=True)

    def _model(self) -> str:
        """The OpenRouter id: `vendor/model`."""
        name = self.model_name or ""
        if not name.startswith("openrouter/"):
            raise ValueError(f"{self.name()} runs on OpenRouter models only, not {name!r}")
        return name.removeprefix("openrouter/")

    def _key(self) -> dict[str, str]:
        key = self._get_env("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("OPENROUTER_API_KEY is not set")
        return {"OPENROUTER_API_KEY": key}

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        pass


class PrimeAgent(_OpenRouterAgent):
    """Prime Intellect's Prime Agent, one prompt and out (`--print`)."""

    @staticmethod
    @override
    def name() -> str:
        return "prime-agent"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "git", "xz"))
        await self.exec_as_agent(
            environment,
            command=(
                "set -eu; curl -fsSL https://app.primeintellect.ai/prime-agent/install.sh | sh; "
                'export PATH="$HOME/.local/bin:$PATH"; prime-agent --version'
            ),
        )

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await self.exec_as_agent(
            environment,
            command=(
                'export PATH="$HOME/.local/bin:$PATH"; set -o pipefail; '
                f"prime-agent --print --no-session --provider openrouter --model {shlex.quote(self._model())} "
                f"{shlex.quote(instruction)} 2>&1 </dev/null | tee /logs/agent/prime-agent.txt"
            ),
            env=self._key(),
        )


# Mastra is a framework, not an agent, so this is the smallest agent you can
# build with it: one Agent, one shell tool, and Mastra's own loop.
MASTRA_VERSION = "1.91.0"
MASTRA_AGENT = r"""
import { execFile } from "node:child_process";
import { Agent } from "@mastra/core/agent";
import { createTool } from "@mastra/core/tools";
import { z } from "zod";

const clip = (s) => (s.length > 20000 ? s.slice(0, 10000) + "\n[cut]\n" + s.slice(-10000) : s);
const shell = createTool({
  id: "shell",
  description: "Run a bash command in the task's working directory and read what it prints.",
  inputSchema: z.object({ command: z.string() }),
  execute: async (input) => {
    const { command } = input.context ?? input;
    return await new Promise((resolve) =>
      execFile("bash", ["-lc", command], { cwd: process.env.TASK_DIR, timeout: 300000, maxBuffer: 5e7 },
        (error, stdout, stderr) =>
          resolve({ exitCode: error ? (typeof error.code === "number" ? error.code : 1) : 0, output: clip(stdout + stderr) })));
  },
});
const agent = new Agent({
  id: "worker",
  name: "worker",
  instructions:
    "Complete the task by running shell commands. Look at the files first, make the changes the task asks for, " +
    "check your work, and stop when it is done. Nobody can answer questions.",
  model: "openrouter/" + process.env.TASK_MODEL,
  tools: { shell },
});
const result = await agent.generate(process.env.TASK, { maxSteps: 100 });
if (result.error) throw result.error;
console.log(result.text);
console.log(JSON.stringify({ steps: result.steps?.length, usage: result.totalUsage ?? result.usage }));
"""


class MastraAgent(_OpenRouterAgent):
    @staticmethod
    @override
    def name() -> str:
        return "mastra"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl",))
        await self.exec_as_agent(
            environment,
            command=(
                "set -eu; "
                f"{nvm_node_install_snippet()} && "
                "mkdir -p ~/mastra && cd ~/mastra && npm init -y >/dev/null && "
                f"npm install --no-audit --no-fund @mastra/core@{MASTRA_VERSION} zod && "
                f"cat > agent.mjs <<'MASTRA_EOF'\n{MASTRA_AGENT}\nMASTRA_EOF\n"
            ),
        )

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await self.exec_as_agent(
            environment,
            command=(
                ". ~/.nvm/nvm.sh; set -o pipefail; "
                'TASK_DIR="$(pwd)" node ~/mastra/agent.mjs 2>&1 </dev/null | tee /logs/agent/mastra.txt'
            ),
            env={**self._key(), "TASK": instruction, "TASK_MODEL": self._model()},
        )


class HermesAgent(Hermes):
    """Harbor's own Hermes agent, installed. Harbor 0.22 ends the install with
    `hermes version`, which Hermes renamed to `hermes --version`, so every
    install looked failed. It also runs Hermes from /tmp/hermes but installs it
    elsewhere, and Hermes keeps its dependencies in that folder. Drop this
    class when Harbor's works again."""

    @override
    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; hermes --version'

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(environment, ("curl", "git", "ripgrep", "xz"))
        await self.exec_as_agent(
            environment,
            command=(
                'set -euo pipefail; export PATH="$HOME/.local/bin:$PATH" HERMES_HOME=/tmp/hermes; '
                "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh "
                "| bash -s -- --skip-setup; "
                'mkdir -p "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories"; '
                "hermes --version"
            ),
        )

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        # Hermes sends the name on as it is, and OpenRouter knows it without
        # the prefix. With only an OpenRouter key set, that is where it goes.
        self.model_name = (self.model_name or "").removeprefix("openrouter/")
        await super().run(instruction, environment, context)
