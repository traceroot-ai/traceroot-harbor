# traceroot-harbor

Import a finished [Harbor](https://github.com/harbor-framework/harbor) job into
[TraceRoot](https://traceroot.ai) from the terminal. In **Evaluations**, you can review
the imported trial results, verifier scores, and traces without rerunning the agent.

## Quick start

Use Python 3.12 or later. Clone this repository, then install from its root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Copy the destination project's key from **Settings → API Keys**. This Bash or zsh
example reads the key without echoing it. For staging or self-hosted TraceRoot,
use that deployment's URL.

```bash
printf 'TraceRoot project API key: ' >&2
IFS= read -rs TRACEROOT_API_KEY
printf '\n' >&2
export TRACEROOT_API_KEY
export TRACEROOT_HOST_URL="https://app.traceroot.ai"
```

Replace `jobs/my-job` with the saved job directory that contains Harbor's job-level
`result.json`.

```bash
traceroot-harbor plan jobs/my-job
traceroot-harbor import jobs/my-job
```

Open **Evaluations** in the destination project to see the imported run.

## Commands

| Command | What it does |
| --- | --- |
| `traceroot-harbor plan <job-dir>` | Preview IDs and expected counts offline. |
| `traceroot-harbor import <job-dir>` | Upload and verify results and traces. |
| `traceroot-harbor verify <job-dir>` | Check an existing import against the saved job without writing to TraceRoot. |

## Documentation

- [CLI options and exit codes](doc/cli-reference.md)
- [Import behavior, limits, and recovery](doc/import-behavior.md)
- [Import your first Harbor job](doc/import-your-first-harbor-job.md)

## Harbor agent harnesses

The table follows the [Harbor v0.28.0 agent registry](https://github.com/harbor-framework/harbor/blob/v0.28.0/src/harbor/agents/factory.py#L61-L121)
and the [pre-integrated agent guide](https://docs.harborframework.com/agents/pre-integrated-agents).
The release registry also includes `code-puppy` and `fx-dev`. Harbor provides `oracle`
and `nop` as baselines and `acp` for agents from the [ACP registry](https://docs.harborframework.com/agents/acp).

Use [Harbor's Quick start](https://docs.harborframework.com/getting-started/quick-start)
to create a finished job. Each import example uses `./jobs/<agent>-smoke`. Replace
that path with your saved job directory as needed, and use the project settings
from [Quick start](#quick-start).

To verify an agent, first confirm the saved Harbor trial completed a model call.
A successful import reports `sync.complete: true` and `verify.exit_code: 0` in JSON.
Compare the trial results and available trace steps with the saved job in
**Evaluations**. Trials without a trajectory get a
[minimal trace](doc/import-behavior.md#cost-and-tokens).

| Harbor agent | TraceRoot import |
| --- | --- |
| [`aider`](docs/agent-harnesses/aider.md) | Pending |
| [`antigravity-cli`](docs/agent-harnesses/antigravity-cli.md) | Pending |
| [`antigravity-sdk`](docs/agent-harnesses/antigravity-sdk.md) | Pending |
| [`claude-code`](docs/agent-harnesses/claude-code.md) | Pending |
| [`cline-cli`](docs/agent-harnesses/cline-cli.md) | Pending |
| [`code-puppy`](docs/agent-harnesses/code-puppy.md) | Pending |
| [`codex`](docs/agent-harnesses/codex.md) | Verified with [Codex J2](tests/e2e/README.md) |
| [`computer-1`](docs/agent-harnesses/computer-1.md) | Pending |
| [`copilot-cli`](docs/agent-harnesses/copilot-cli.md) | Pending |
| [`cortex-code`](docs/agent-harnesses/cortex-code.md) | Pending |
| [`cursor-cli`](docs/agent-harnesses/cursor-cli.md) | Pending |
| [`deerflow`](docs/agent-harnesses/deerflow.md) | Pending |
| [`devin`](docs/agent-harnesses/devin.md) | Pending |
| [`dspy-rlm`](docs/agent-harnesses/dspy-rlm.md) | Pending |
| [`eve`](docs/agent-harnesses/eve.md) | Pending |
| [`fabric`](docs/agent-harnesses/fabric.md) | Pending |
| [`fx`](docs/agent-harnesses/fx.md) | Pending |
| [`fx-dev`](docs/agent-harnesses/fx-dev.md) | Pending |
| [`gemini-cli`](docs/agent-harnesses/gemini-cli.md) | Pending |
| [`goose`](docs/agent-harnesses/goose.md) | Pending |
| [`grok-build`](docs/agent-harnesses/grok-build.md) | Pending |
| [`hermes`](docs/agent-harnesses/hermes.md) | Pending |
| [`junie`](docs/agent-harnesses/junie.md) | Pending |
| [`kimi-cli`](docs/agent-harnesses/kimi-cli.md) | Pending |
| [`kimi-code`](docs/agent-harnesses/kimi-code.md) | Pending |
| [`kiro-cli`](docs/agent-harnesses/kiro-cli.md) | Pending |
| [`langgraph`](docs/agent-harnesses/langgraph.md) | Pending |
| [`mcode`](docs/agent-harnesses/mcode.md) | Pending |
| [`mimo`](docs/agent-harnesses/mimo.md) | Pending |
| [`mini-swe-agent`](docs/agent-harnesses/mini-swe-agent.md) | Pending |
| [`muse-code`](docs/agent-harnesses/muse-code.md) | Pending |
| [`nemo-agent`](docs/agent-harnesses/nemo-agent.md) | Pending |
| [`openclaw`](docs/agent-harnesses/openclaw.md) | Pending |
| [`opencode`](docs/agent-harnesses/opencode.md) | Pending |
| [`opencode-v2`](docs/agent-harnesses/opencode-v2.md) | Pending |
| [`openhands`](docs/agent-harnesses/openhands.md) | Pending |
| [`openhands-sdk`](docs/agent-harnesses/openhands-sdk.md) | Pending |
| [`pi`](docs/agent-harnesses/pi.md) | Pending |
| [`qwen-coder`](docs/agent-harnesses/qwen-coder.md) | Pending |
| [`rovodev-cli`](docs/agent-harnesses/rovodev-cli.md) | Pending |
| [`strands`](docs/agent-harnesses/strands.md) | Pending |
| [`swe-agent`](docs/agent-harnesses/swe-agent.md) | Pending |
| [`terminus-2`](docs/agent-harnesses/terminus-2.md) | Pending |
| [`trae-agent`](docs/agent-harnesses/trae-agent.md) | Pending |
| [`vibe`](docs/agent-harnesses/vibe.md) | Pending |
