# Acceptance tests and Codex J2 reproduction

Install the development dependencies with `python -m pip install -e '.[dev]'` and run
`python -m pytest` from the repository root for unit tests. To validate a real model call,
generate the J2 fixture below. Only the fixture generation step calls OpenAI.

## Reproduce J2 with Harbor and Codex

Use Python 3.12, Docker with Linux containers, and `jq`. Run the blocks in the same Bash
or zsh shell, starting at the checkout root. Keep the scratch directory to reuse the job.

```bash
export HBR_E2E_WORK="$(mktemp -d)"
python3.12 -m venv "$HBR_E2E_WORK/importer"
. "$HBR_E2E_WORK/importer/bin/activate"
python -m pip install -e '.[dev]'
python -m venv "$HBR_E2E_WORK/harbor"
"$HBR_E2E_WORK/harbor/bin/python" -m pip install 'harbor==0.28.0'
export HBR_HARBOR_BIN="$HBR_E2E_WORK/harbor/bin/harbor"
```

Build the [J2 image](../tests/e2e/codex/Dockerfile) once so Harbor can skip Codex installation
during the trial. If the model endpoint requires a proxy CA, set `HBR_PROXY_CA_CERT` to its
public certificate. The file must not contain a private key.

```bash
docker build -t traceroot-harbor-j2:local tests/e2e/codex
j2_root="$HBR_E2E_WORK/fixtures/J2"
job_dir="$j2_root/jobs/J2"
python - "$j2_root" <<'PY'
import os
import shutil
import sys
from pathlib import Path

from tests.e2e.tasks import make_task

task = make_task(Path(sys.argv[1]) / "tasks", "t_codex", "hello")
env_dir = task / "environment"
dockerfile = "FROM traceroot-harbor-j2:local\n"
if ca := os.environ.get("HBR_PROXY_CA_CERT"):
    shutil.copyfile(ca, env_dir / "proxy-ca.crt")
    dockerfile += "COPY proxy-ca.crt /usr/local/share/ca-certificates/proxy-ca.crt\nRUN update-ca-certificates\n"
(env_dir / "Dockerfile").write_text(dockerfile)
PY
j2_args=(-p "$j2_root/tasks/t_codex" -a codex -m openai/gpt-5-mini
  --ak skip_install=true -k 1 -n 1 -r 0 --cpus ignore --memory ignore)
"$HBR_HARBOR_BIN" run "${j2_args[@]}" --install-only \
  --jobs-dir "$HBR_E2E_WORK/preflight" --job-name codex-setup
jq -e 'select(.exception_info == null) | .agent_info.version' \
  "$HBR_E2E_WORK"/preflight/codex-setup/*/result.json
```

When the key-free preflight prints the Codex version, run the next block **once** with an
OpenAI key for `gpt-5-mini`. This is one billable trial with no trial retries. Codex may make
multiple calls to write `hello` to `/app/hello.txt`.

```bash
(
  if [ -e "$job_dir" ]; then
    printf 'J2 already exists at %s. Inspect it before starting another paid run.\n' "$job_dir" >&2
    exit 1
  fi
  unset CODEX_API_KEY CODEX_AUTH_JSON_PATH CODEX_FORCE_AUTH_JSON TRACEROOT_API_KEY
  if [ -z "${TRACEROOT_E2E_OPENAI_KEY:-}" ]; then
    printf 'OpenAI test key (input hidden): ' >&2
    IFS= read -rs TRACEROOT_E2E_OPENAI_KEY
    printf '\n' >&2
  fi
  OPENAI_API_KEY="${TRACEROOT_E2E_OPENAI_KEY:?missing OpenAI key}" OPENAI_BASE_URL=https://api.openai.com/v1 \
    "$HBR_HARBOR_BIN" run "${j2_args[@]}" --api-key-name OPENAI_API_KEY \
    --jobs-dir "$j2_root/jobs" --job-name J2
)
```

Check the saved trial before importing. The command must print positive input tokens,
output tokens and estimated cost. If it fails, stop and inspect the trial's `exception_info`.

```bash
jq -e 'select(.agent_info.model_info.name == "gpt-5-mini" and .exception_info == null
              and .verifier_result.rewards.reward == 1)
  | .agent_result | select(.n_input_tokens > 0 and .n_output_tokens > 0 and .cost_usd > 0)
  | {n_input_tokens, n_cache_tokens, n_output_tokens, cost_usd}' "$job_dir"/*/result.json &&
  traceroot-harbor plan "$job_dir"
```

## Verify the saved job on staging

Use a staging **project** key. Confirm the workspace and project in the response before
uploading. The import sends the task, scores and trajectory to that project.

```bash
export TRACEROOT_HOST_URL=https://staging.traceroot.ai
printf 'TraceRoot staging project key (input hidden): ' >&2
IFS= read -rs TRACEROOT_API_KEY
printf '\n' >&2
export TRACEROOT_API_KEY
printf 'Authorization: Bearer %s\n' "$TRACEROOT_API_KEY" |
  curl -fsS -H @- "$TRACEROOT_HOST_URL/api/v1/public/whoami" | jq '{workspace_name, project_name, project_id}'
```

```bash
state="$HBR_E2E_WORK/state-staging"
traceroot-harbor import "$job_dir" --state-dir "$state" --wait 180 --json
traceroot-harbor verify "$job_dir" --state-dir "$state" --wait 180 --json
```

Expect `sync.complete` to be `true`, `sync.missing_traces` to be empty, and `verify` to return
`exit_code: 0`. In **Evaluations**, open the Codex run. Match its trace ID to your plan and
compare its token counts and cost with your saved trial.

## Run the local J2 acceptance test

For local database checks, run the TraceRoot development stack from a separate
[TraceRoot checkout](https://github.com/traceroot-ai/traceroot). The suite uses its
Postgres and ClickHouse containers. Set `HBR_E2E_SEED` to the absolute path of the
shared e2e seed script and keep the same `HBR_E2E_WORK`. Run pytest from this
repository's root.

```bash
python -m pytest -m e2e -rs tests/e2e/test_acceptance.py::test_R9_real_codex_job
```

`1 passed` confirms that trace cost, result cost, and input, output and cached token counts
matched the saved job. `J2 not generated` means it skipped because
`$HBR_E2E_WORK/fixtures/J2/jobs/J2` was missing.
