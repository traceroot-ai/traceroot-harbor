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

## Import automatically after a Harbor job

Install this repository into the Python environment that runs Harbor. Set
`TRACEROOT_HOST_URL` and `TRACEROOT_API_KEY` as above, then add `--plugin traceroot`
to your Harbor command.

```bash
python -m pip install .
harbor plugins list
harbor run -p ./my-task -a codex -m openai/gpt-5-mini --plugin traceroot
```

After Harbor saves the finished job, the plugin imports it and prints the
TraceRoot run IDs. If synchronization fails or is still pending, the plugin
reports it separately from the Harbor result. Run `traceroot-harbor import <job-dir>`
with the same TraceRoot URL, project key, and local state to continue the import.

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

Use [Harbor's Quick start](https://docs.harborframework.com/getting-started/quick-start)
to run a job, then [import the saved job](doc/import-your-first-harbor-job.md)
with `traceroot-harbor`.

| Harbor agent | TraceRoot import |
| --- | --- |
| `codex` | **Verified.** Jobs from Harbor evaluations with Codex can be imported into TraceRoot. |
| `claude-code` | **Verified.** Jobs from Harbor evaluations with Claude Code can be imported into TraceRoot. |
| `pi` | Pending |
| `opencode` | Pending |
