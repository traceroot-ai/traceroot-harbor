# CLI options and exit codes

See the [quick start](../README.md#quick-start) for installation and project
setup. Each command accepts a saved Harbor job directory. Run `--help` on a
command to see all of its options.

## Environment variables

| Variable | Required | Default | Notes |
| --- | --- | --- | --- |
| `TRACEROOT_API_KEY` | Yes | — | Project API key from TraceRoot **Settings → API Keys**. |
| `TRACEROOT_HOST_URL` | No | `https://app.traceroot.ai` | Override for self-hosted TraceRoot. Must use `https://` except for loopback (`localhost`, `127.0.0.1`, `::1`). |

## Common options

- Use `plan --out plan.json` to save the preview.
- For results without traces, pass `--no-traces` to both `import` and `verify`.
- Use the same `--state-dir` when resuming or verifying an import. See
  [import behavior and recovery](import-behavior.md) for pending trace uploads.

## `import` options not covered above

| Option | Notes |
| --- | --- |
| `--dry-run` | Print the computed plan as JSON and exit `0` without importing anything. Same plan output as the `plan` command. |
| `--stop-after STAGE` | Stop the import after one stage: `dataset`, `run`, `results` or `traces`. The report records where it stopped (`sync.stopped_after` with `--json`); resume with the same `--state-dir`. |
| `--retry-unconfirmed-trace TRACE_ID` | Retry one pending trace after confirming TraceRoot did not accept it. Takes the trace id as its argument. |
| `--wait SECONDS` | Seconds to wait for traces to be readable. Must be a finite number, `0` or more. Default `120`. |

## `verify` options not covered above

| Option | Notes |
| --- | --- |
| `--wait SECONDS` | Seconds to wait before reconciling against Harbor's own numbers. Must be a finite number, `0` or more. Default `30`. |

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success. |
| `1` | Sync is incomplete. Resume the import with the same state directory. |
| `2` | The data does not match. |
| `3` | Usage or configuration error. |

With `import --json`, check `sync.complete` for delivery status. Once delivery
completes, `verify.exit_code` reports the result of checking the import against
the saved job.
