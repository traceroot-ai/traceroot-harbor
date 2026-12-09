# Run the Harbor acceptance suite

The suite runs Harbor jobs and checks their imports against a local TraceRoot
stack. It uses the web app and REST API to create test projects, and queries
Postgres and ClickHouse for per-trial results and traces.

## Set up the test environment

1. Start a local [TraceRoot development checkout](https://github.com/traceroot-ai/traceroot)
   with `make dev`. Use the default Docker Compose project name `traceroot`, so
   the database containers are `traceroot-postgres-1` and `traceroot-clickhouse-1`.
   Keep Docker, the web app, the API, and the ingest worker running. The
   TypeScript worker started by `make dev` populates the standard model
   price catalog used by the cost tests.
2. Clone the [TraceRoot maintainer tools](https://github.com/traceroot-ai/traceroot-internal-skills)
   alongside this checkout. Repository access is required for the
   `shared/skills/e2e-seed/seed.py` script and its companion files.
3. From the root of this repository, follow the
   [tool setup](README.md#set-up-harbor-and-the-importer) to install the
   development dependencies and Harbor into separate Python environments.

Set the paths and local service URLs in the same shell. Update the checkout
path if you cloned the maintainer tools elsewhere.

```bash
export HBR_E2E_SEED="$PWD/../traceroot-internal-skills/shared/skills/e2e-seed/seed.py"
export TRACEROOT_UI_URL="http://localhost:3000"
export TRACEROOT_API_URL="http://localhost:8000"
test -f "$HBR_E2E_SEED"
```

## Run the tests

For coverage of a real Codex job, [generate J2](README.md#build-the-codex-image-and-check-setup)
in the same `HBR_E2E_WORK` directory. The J2 test skips when that saved job is
absent. The rest of the suite generates or uses local scripted Harbor jobs.

```bash
python -m pytest -m e2e -rs tests/e2e
```

The harness invokes the seed script to create a separate local test project for
each case. See `$HBR_E2E_WORK/evidence/` for per-test JSON results.
