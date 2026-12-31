# traceroot-harbor

Import a finished [Harbor](https://github.com/harbor-framework/harbor) job into
[TraceRoot](https://traceroot.ai) from a saved job directory or automatically when
`harbor run` finishes. View trial results, verifier scores, and traces in **Evaluations**.

## Quick start

### 1. Install

Use Python 3.12 or later. Install `harbor` and `traceroot-harbor` in the **same**
Python environment so Harbor can discover the `traceroot` plugin.

**With `uv`:**

```bash
uv tool install harbor --with "git+https://github.com/traceroot-ai/traceroot-harbor.git"
```

**With `pip` in a virtual environment:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install harbor "git+https://github.com/traceroot-ai/traceroot-harbor.git"
```

*(If you only need the standalone `traceroot-harbor` CLI to import already-saved jobs, you can omit `harbor`.)*

### 2. Configure your TraceRoot project

Copy a project API key from **Settings → API Keys**. In Bash or zsh, enter it
at the prompt below. `TRACEROOT_HOST_URL` defaults to `https://app.traceroot.ai`;
set it only if you are using a self-hosted TraceRoot deployment.

```bash
printf 'TraceRoot project API key: ' >&2
IFS= read -rs TRACEROOT_API_KEY
printf '\n' >&2
export TRACEROOT_API_KEY
# Optional, for self-hosted TraceRoot only:
# export TRACEROOT_HOST_URL="https://your-traceroot-host"
```

### 3. Import a job

**Harbor plugin for automatic import.** Verify the plugin is registered, then add
`--plugin traceroot` to any `harbor run` command (works with any Harbor environment
backend such as `docker`, `smol`, `modal`, or `daytona`).

```bash
harbor plugins list
harbor run -p ./my-task -a codex -m openai/gpt-5-mini --plugin traceroot
```

If automatic import encounters a transient error, the plugin logs a warning and
prints a `traceroot-harbor import <job-dir>` command so you can retry without
re-running the evaluation.

**CLI for a saved job.** Pass the directory containing Harbor's top-level `result.json`.

```bash
traceroot-harbor import jobs/my-job
```

Open **Evaluations** in your TraceRoot project to see the imported runs. If an
import reports an incomplete sync, use the CLI with the same TraceRoot URL,
project key, and local state to [resume the import](doc/import-behavior.md#limits).

## What gets imported

- **Evaluation runs & verifier details:** Dataset version, per-trial verifier rewards,
  and grading explanations extracted from `verifier/grade.json`, `test-stdout.txt`,
  and `test-stderr.txt`.
- **Hierarchical traces:** Harbor lifecycle phase spans (`environment_setup`,
  `agent_setup`, `agent_execution`), nested `LLM` → `TOOL` spans with tool outputs,
  error states, reasoning, cache/token counts, and costs, plus a `SCORER` `verifier` span.
- **Trial metadata:** `environment_type`, configured `mcp_servers` (server names only;
  headers and credentials are never uploaded), and optional `external_links`
  (see [import behavior](doc/import-behavior.md#traces-and-trial-metadata)).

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

## Examples

- [SmolVM + Notte MCP smoke test](examples/smol-notte-smoke-test/README.md) — minimal
  end-to-end Harbor task using SmolVM (or Docker), Notte Hosted MCP, and `--plugin traceroot`.
- [Bayline `pay-rent` demo](examples/bayline-pay-rent/README.md) — realistic multi-service
  benchmark task from `personal-agent-bench` using SmolVM, Notte CDP + Playwright MCP,
  and `--plugin traceroot`.

## Harbor agent import status

See [Harbor's Quick start](https://docs.harborframework.com/getting-started/quick-start)
for task, agent, and model setup.

| Harbor agent | TraceRoot import |
| --- | --- |
| `codex` | **Verified** |
| `claude-code` | **Verified** |
| `pi` | **Verified** |
| `opencode` | **Verified** |

## Bring your own harness

Any coding agent or custom harness can use the same import workflow once Harbor
saves a complete job in its standard format. For detailed traces, write a trajectory in
[Harbor's ATIF format](https://docs.harborframework.com/agents/atif) in each trial: v1 as
`agent/trajectory.json` or v2 as `agent/trajectory.atif.jsonl`. If a trial has both, the importer
uses v1 (see [import behavior](doc/import-behavior.md#trajectory-versions)).

Run `traceroot-harbor import <job-dir>` for a saved job, or add `--plugin traceroot`
to `harbor run` to import it automatically when the job finishes. View the results
and traces in TraceRoot **Evaluations**.

## Troubleshooting

- **`harbor plugins list` is empty or missing `traceroot`:** `harbor` and
  `traceroot-harbor` are installed in different Python environments. Check `which harbor`
  and reinstall both into the same virtual environment or `uv tool` environment.
- **Repeated `harbor run` finishes immediately:** If you pass the same `--job-name`
  and output directory as a completed job, Harbor resumes and skips completed trials.
  Omit `--job-name` or choose a new name for a fresh run.
- **Automatic plugin upload failed or timed out:** Your Harbor job results are still
  saved locally. Re-run the `traceroot-harbor import <job-dir>` command printed in the
  warning message.
