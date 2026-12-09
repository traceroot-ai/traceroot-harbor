# CLI options and exit codes

See the [quick start](../README.md#quick-start) for installation and project
setup. Each command accepts a saved Harbor job directory. Run `--help` on a
command to see all of its options.

## Common options

- Use `plan --out plan.json` to save the preview.
- For results without traces, pass `--no-traces` to both `import` and `verify`.
- Use the same `--state-dir` when resuming or verifying an import. See
  [import behavior and recovery](import-behavior.md) for pending trace uploads.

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
