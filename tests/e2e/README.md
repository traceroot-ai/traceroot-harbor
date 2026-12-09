# Reproduce and verify a real Codex job (J2)

Use Python 3.12, Docker with Linux containers, and `jq`. Run the commands from
the repository root in the same Bash or zsh session.

## Set up Harbor and the importer

```bash
export HBR_E2E_WORK="$(mktemp -d)"
python3.12 -m venv "$HBR_E2E_WORK/importer"
. "$HBR_E2E_WORK/importer/bin/activate"
python -m pip install -e '.[dev]'
python -m venv "$HBR_E2E_WORK/harbor"
"$HBR_E2E_WORK/harbor/bin/python" -m pip install 'harbor==0.28.0'
export HBR_HARBOR_BIN="$HBR_E2E_WORK/harbor/bin/harbor"
```

## Build the Codex image and check setup

If your network requires a proxy CA, set `HBR_PROXY_CA_CERT` to the path of its
public certificate before running the [image build](codex/Dockerfile).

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

## Run one Codex trial

After the preflight prints the Codex version, run the trial with your OpenAI API
key. This step incurs model charges.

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

## Check the saved usage and cost

```bash
jq -e 'select(.agent_info.model_info.name == "gpt-5-mini" and .exception_info == null
              and .verifier_result.rewards.reward == 1)
  | .agent_result | select(.n_input_tokens > 0 and .n_output_tokens > 0 and .cost_usd > 0)
  | {n_input_tokens, n_cache_tokens, n_output_tokens, cost_usd}' "$job_dir"/*/result.json &&
  traceroot-harbor plan "$job_dir"
```

The command checks that the verifier passed and the saved trial recorded positive
input tokens, output tokens, and cost.

## Import and verify in TraceRoot

Enter your TraceRoot URL and destination project's API key. Check the workspace
and project in the output before importing.

```bash
printf 'TraceRoot URL: ' >&2
IFS= read -r TRACEROOT_HOST_URL
export TRACEROOT_HOST_URL="${TRACEROOT_HOST_URL%/}"
printf 'TraceRoot project key (input hidden): ' >&2
IFS= read -rs TRACEROOT_API_KEY
printf '\n' >&2
export TRACEROOT_API_KEY
printf 'Authorization: Bearer %s\n' "$TRACEROOT_API_KEY" |
  curl -fsS -H @- "$TRACEROOT_HOST_URL/api/v1/public/whoami" | jq '{workspace_name, project_name, project_id}'
```

```bash
state="$HBR_E2E_WORK/state-import"
traceroot-harbor import "$job_dir" --state-dir "$state" --wait 180 --json
traceroot-harbor verify "$job_dir" --state-dir "$state" --wait 180 --json
```

Check for `sync.complete: true` and `verify.exit_code: 0` in the import output.
In **Evaluations**, open the imported trace and compare its token counts and
cost with the saved trial.

To run the entire end-to-end suite, see the
[acceptance suite setup](acceptance-suite.md).
