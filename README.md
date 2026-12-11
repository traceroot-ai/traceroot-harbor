# traceroot-harbor

Import a finished [Harbor](https://github.com/harbor-framework/harbor) job into
[TraceRoot](https://traceroot.ai) from a saved job directory or automatically when
`harbor run` finishes. View trial results, verifier scores, and traces in **Evaluations**.

## Quick start

### 1. Install

Use Python 3.12 or later.

```bash
git clone https://github.com/traceroot-ai/traceroot-harbor.git
cd traceroot-harbor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

### 2. Configure your TraceRoot project

Copy a project API key from **Settings → API Keys**. In Bash or zsh, enter it
at the prompt below. For self-hosted TraceRoot, use your deployment's URL.

```bash
printf 'TraceRoot project API key: ' >&2
IFS= read -rs TRACEROOT_API_KEY
printf '\n' >&2
export TRACEROOT_API_KEY
export TRACEROOT_HOST_URL="https://app.traceroot.ai"
```

### 3. Import a job

**CLI for a saved job.** Pass the directory containing Harbor's top-level `result.json`.

```bash
traceroot-harbor import jobs/my-job
```

**Harbor plugin for automatic import.** Install Harbor in the same Python
environment as `traceroot-harbor`, then add `--plugin traceroot` to your usual
`harbor run` command. This example uses your own local task and an `OPENAI_API_KEY`.

```bash
python -m pip install harbor
harbor plugins list
harbor run -p ./my-task -a codex -m openai/gpt-5-mini --plugin traceroot
```

Open **Evaluations** in your TraceRoot project to see the imported runs. If the
plugin reports an incomplete sync, use the CLI with the same TraceRoot URL,
project key, and local state to [resume the import](doc/import-behavior.md#limits).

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
saves a complete job in its standard format. For detailed traces, write `agent/trajectory.json` in
each trial using [Harbor's ATIF format](https://docs.harborframework.com/agents/atif).

Run `traceroot-harbor import <job-dir>` for a saved job, or add `--plugin traceroot`
to `harbor run` to import it automatically when the job finishes. View the results
and traces in TraceRoot **Evaluations**.
