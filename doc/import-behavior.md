# Import behavior, limits, and recovery

## Identity

Each job creates one run per combination of dataset version, agent name and version, model,
and agent configuration.
Each run stays pinned to its dataset version. Run IDs use Harbor's job ID, falling back to
the configured job name and then the directory name. In that last case, renaming the directory
changes the run ID.

Case IDs use the locked task identity, or the task name and checksum when no lock is available.
Repeated samples of a case get separate result keys. The trial UUID determines the trace ID.
See the [ID functions](../src/traceroot_harbor/ids.py) for the exact hashes.

## Rewards

Valid rewards keep their original numeric values. Missing rewards have no score row.
Verifier errors mark the result as errored. Invalid rewards are recorded as score errors
without a numeric value and are excluded from the mean.

## Cost and tokens

TraceRoot derives each result's cost from its trace. The importer uses per-step costs when
available and puts a total-only cost on the root span. A short breakdown gets a residual span.
If the steps exceed the recorded trial cost, verification reports `cost_conflict`.
A trial without a trajectory still gets a minimal trace. If the model name is missing, token
counts remain available in the result's candidate output but the trace has no token columns.

## Traces and trial metadata

- **Lifecycle and verifier spans.** When Harbor records phase timestamps on a trial, the importer
  wraps them as `environment_setup`, `agent_setup`, and `agent_execution` spans and emits a
  `SCORER` `verifier` span. Non-symlink `verifier/grade.json`, `verifier/test-stdout.txt`, and
  `verifier/test-stderr.txt` files are summarized into score explanations and candidate output.
- **LLM and tool spans.** ATIF trajectory steps are nested so tool calls appear under the
  preceding LLM step, preserving tool outputs, error states, reasoning, and cache/token metrics.
- **Environment and MCP names.** The root span metadata records `environment_type` and configured
  `mcp_servers` names (read from the trial config or `task.toml`). Server URLs, headers, and
  credentials are never uploaded.
- **External links.** Tasks or agents can attach flat string maps (for example, live browser
  viewer or recording URLs) in `artifacts/links.json`, `verifier/links.json`, or
  `agent_result.metadata` inside `result.json`. Symlinks and credential-like keys are ignored.

## Limits

- **Task inputs.** The importer reads `instruction.md` from the task path in `lock.json`.
  If the file cannot be read or the file or task directory is a symlink, it uses the task name.
- **Unfinished jobs.** When Harbor explicitly reports that the job is unfinished,
  `import` and `verify` reject it before contacting TraceRoot.
- **Incomplete saved jobs.** If Harbor's completed-trial count differs from the number of readable
  results, `import` and `verify` exit with code `2` before contacting TraceRoot. Re-copy or repair
  the saved job. `plan` shows the count mismatch as a warning.
- **Resuming.** Keep the same state directory. Only one import can run at a time for a
  given job, TraceRoot URL, project key, and state directory. If a previously sent trace is
  still pending when `--wait` expires, `import` exits with code `1` and reports the missing
  trace IDs in JSON. Rerun with the same state to check readback again. An upload that may have
  been accepted stays pending without being sent again. If the destination operator confirms that a specific trace was never
  accepted, rerun with the same state and `--retry-unconfirmed-trace TRACE_ID` to retry only that
  pending upload. The CLI checks visibility again before sending it. Losing the state while a
  trace is pending can cause duplicate raw span rows until ClickHouse merges them.
  Use a fresh project to validate a job whose trace was already imported by an older CLI.
- **Retries.** Saved jobs contain only the final attempt of each trial. When the costs and
  completed-trial count are available and the count matches the readable trials, run metadata
  reports discarded spend as `job_retired_attempt_spend`. This total is shared across the job's
  runs. Do not add it across runs. Per-run `retired_attempt_spend` is unset for a multi-run job.
- **Trace size.** A single trial trace must fit the default 16 MiB request limit.
  For a larger trace, use `--no-traces` to import results alone.
- **Dataset size.** A version accepts at most 1,000 changes. The importer checks every partition's
  case count before writing. Deletions of stale cases also count and are checked at publication.
  The latest version reflects the last job imported into that dataset.
- **Concurrent dataset publication.** Before registering a run, the importer verifies the
  immutable dataset version's case IDs, inputs, and metadata. If a publication returns a
  different snapshot, the importer retries against an explicit base. A matching historical
  snapshot can be reused on reimport. If publication conflicts persist or the version cannot
  be read, the import stops before registration and can be resumed.
- **Cloud verification.** The public API exposes run summaries. Verifying which individual trial
  received each score requires the local acceptance suite's database checks.
