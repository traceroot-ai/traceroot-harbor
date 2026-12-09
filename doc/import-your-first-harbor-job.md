# Import your first Harbor job

Use this example to bring a finished Harbor evaluation and its traces into your
TraceRoot project. Follow the [Quick start](../README.md#quick-start) to install
the CLI and set your project API key and TraceRoot URL.

## Choose a finished job

Use the saved job directory containing Harbor's top-level `result.json` and the
trial subdirectories. Replace `jobs/my-job` with that directory.

```bash
job_dir="jobs/my-job"
traceroot-harbor plan "$job_dir"
```

The offline plan shows the trials and expected result counts.

## Import the job

```bash
traceroot-harbor import "$job_dir"
```

In your TraceRoot project, open **Evaluations** and select the imported run.
Check the verifier scores in the results table, then open a trial's trace to
inspect the agent's steps.

## Verify the import

Run a read-only check against the saved job.

```bash
traceroot-harbor verify "$job_dir"
```

See the [CLI reference](cli-reference.md) for exit codes and JSON output, or
[import behavior and recovery](import-behavior.md) to resume an incomplete import.
