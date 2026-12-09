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

## Harbor agent import examples

These examples cover four [pre-integrated Harbor agents](https://docs.harborframework.com/agents/pre-integrated-agents).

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
| [`codex`](docs/agent-harnesses/codex.md) | Verified with [Codex J2](tests/e2e/README.md) |
| [`claude-code`](docs/agent-harnesses/claude-code.md) | Pending |
| [`pi`](docs/agent-harnesses/pi.md) | Pending |
| [`opencode`](docs/agent-harnesses/opencode.md) | Pending |
