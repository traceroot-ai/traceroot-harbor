# Import behavior, limits, and recovery

## Identity

Each job creates one run per combination of dataset version, agent name and version, model,
and agent configuration. Settings whose names look like credentials are hidden first, so
agents that differ only in a hidden setting share a run. Whole-number token limits such as
`MAX_THINKING_TOKENS` are kept.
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
A model call without reported usage is sent with zero tokens and `harbor.usage_reported = false`,
so TraceRoot does not estimate tokens from the conversation text. When no span reports tokens but
Harbor's trial result does, the root span carries the recorded counts.
If a trajectory reports more prompt tokens in total than its model calls do, the import warns. The
difference is kept in the `harbor.*` metadata of the agent span and is not counted.

## Traces and trial metadata

- **Lifecycle and verifier spans.** When Harbor records phase timestamps on a trial, the importer
  wraps them as `environment_setup`, `agent_setup`, and `agent_execution` spans and emits a
  `SCORER` `verifier` span. Non-symlink `verifier/grade.json`, `verifier/test-stdout.txt`, and
  `verifier/test-stderr.txt` files are summarized into score explanations and candidate output.
- **LLM and tool spans.** ATIF trajectory steps are nested so tool calls appear under the
  preceding LLM step, preserving tool outputs, error states, reasoning, and cache/token metrics.
  Subagent trajectories get the same treatment.
- **Complete content.** Tool arguments and results, model output, reasoning, and tool definitions
  are uploaded in full when the trace fits the size limit below. Earlier releases cut tool content
  at 2 KB and model content at 10 KB, so more of the recorded tool output now leaves your machine.
  Images and audio appear as a short placeholder, also when they are base64 inside text: `data:`
  URIs and values of 1,024 or more characters under a JSON `data` or `base64` key. Other base64
  stays. Results that Harbor did not link to a tool call are kept as `harbor.unlinked_tool_output`
  on the model-call span, or on the first tool span when the step made no model call.
- **Model inputs.** Each model call shows the conversation so far: system, user, and assistant
  messages, tool calls, and tool results. The importer rebuilds this from the saved trajectory, so
  it is not a copy of the request the agent sent. After a compaction that replaces the context,
  inputs start again from the system prompt and the summary, or a note when none was recorded. ATIF
  v1 does not mention the system prompt there. The importer keeps it because agents send it with
  every call. ATIF v1 also does not say what a `truncate` removed, so the history stays and a note
  marks the spot.
- **Trajectories that are not read.** Continuation files (`trajectory.cont-N.json`), summarization
  files, and other subagent files that no tool result references are left out with a warning.
  Their recorded cost stays in the trial total.
- **Malformed trajectories.** Fields with a wrong type are ignored. If a trajectory still cannot be
  converted, that trial gets the minimal trace and a warning, and the other trials import normally.
- **Environment and MCP names.** The root span metadata records `environment_type` and configured
  `mcp_servers` names (read from the trial config or `task.toml`). Server URLs, headers, and
  credentials are never uploaded.
- **External links.** Tasks or agents can attach flat string maps (for example, live browser
  viewer or recording URLs) in `artifacts/links.json`, `verifier/links.json`, or
  `agent_result.metadata` inside `result.json`. Symlinks and credential-like keys are ignored.

## Trajectory versions

The importer reads both versions of Harbor's trajectory format:

| File in `agent/` or `steps/*/agent/` | Used |
| --- | --- |
| `trajectory.json` (ATIF v1) | Always, when it is readable. |
| `trajectory.atif.jsonl` (ATIF v2) | When the trial has no readable v1 trajectory. If only some steps have v1, a warning names the others. |
| `trajectory.atif-e.jsonl` (ATIF v2 events) | Never. A trial with only this file gets the minimal trace and a warning. |

Harbor writes both versions until 2027-03-31 for agents that support both. From 2027-04-01 it
writes only v2 by default. Version 1 stays available with `harbor run --atif-version 1`. The
importer prefers v1 because such a trial may already be imported from it. The spans of the two
files differ, so switching would count usage twice.

From a v2 file, traces also show:

- **Recorded outcomes and times** of model calls and tool calls. A model span lasts as long as the
  recorded inference time (`duration_ms`). Without that, it covers the whole step, including the
  tool calls the step made.
- **Subagents** under the tool call that started them, and model calls that a tool made itself.
- **Discarded work.** Retries, rewinds, and losing candidates are agent spans named with the
  reason, such as `retry: claude-code`. Their usage counts only if the recorded trial cost has room
  for all of them. Otherwise it is kept as `harbor.discarded.*` attributes. Without a recorded trial
  cost, every real call counts once.
- **Notes** where the file says that content was shortened, redacted, or stored elsewhere. The
  importer never opens a path or URL found in a trajectory.

The importer skips unreadable lines with a warning. The trial gets the minimal trace and a warning
if the v2 file is a symbolic link, is over 128 MiB, has more than 50,000 steps and tool calls, or
has no readable step. The same happens when the trial needs more than 50,000 spans or does not fit
one trace even in its smallest form.

**After an upgrade.** Earlier releases imported a trial that has only v2 as one minimal span.
`verify` reports an incomplete sync for such a job until you run `import` again, which replaces the
span with the full trace once. TraceRoot meters that second upload again if it is more than 24 hours
after the first. Going back to an earlier release would make its `verify` report extra spans.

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
- **Repeated history.** Every model input repeats the conversation so far. When the repeats of one
  trial (all model inputs minus one copy of each conversation) are over 4 MiB, model inputs are
  shortened as in step 1 below, at the largest cap that brings the repeats under 4 MiB. A run of
  about 50 calls with 4 KB results can already reach this. The warning names this limit and not the
  upload limit. The first input of each conversation stays complete, with the whole system prompt.
  So does all content on other spans, such as tool results and answers. A long system prompt in many
  calls can keep a trial over 4 MiB. Such a trial uses the 1 KiB cap.
  An ATIF v2 branch that stores copies of its parent's steps counts as its own conversation.
- **Trace size.** A single trial trace must fit the default 16 MiB request limit. The importer
  aims for 15 MiB and shortens a larger trace, with one warning that says how:
  1. Each model input keeps the system prompt, the latest compaction summary, and the newest
     messages. The cap per input halves from 4 MiB down to 1 KiB. A message over half the cap is
     cut in that input only. A note counts the messages left out. The system prompt and the
     summary are cut in the inputs too, but never below 16 KiB each.
  2. Single contents are cut in the middle, at 8 MiB halving down to 4 KiB, or 10 KB for model
     content. The start and end stay.
  3. Model inputs hold only the current turn's user and system messages, in 10 KB. Model content
     is cut at 10 KB and tool content at 2 KB, the limits of earlier releases.
  4. Only if that is still over 16 MiB, the limits of step 3 halve, down to 1/32.

  If the last form is still over 16 MiB, use `--no-traces` to import results alone.
- **Jobs that are already imported.** They keep their shortened content. The importer does not send
  a trace again, except when [a v2 trajectory adds spans](#trajectory-versions). To get the
  complete content, import the job into a fresh project.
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
