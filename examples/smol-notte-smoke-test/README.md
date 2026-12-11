# SmolVM + Notte MCP + TraceRoot smoke test

A minimal, self-contained Harbor task (~1 minute end-to-end) that verifies:

- **Harbor** running an agent inside **SmolVM** (`-e smol`) or **Docker** (`-e docker`)
- **Notte Hosted MCP** (`https://api.notte.cc/mcp`) wired through `[[environment.mcp_servers]]`
- **traceroot-harbor** (`--plugin traceroot`) importing the evaluation run, verifier score,
  and hierarchical trace automatically into TraceRoot **Evaluations**

The agent starts a Notte browser session, visits `https://example.com`, stops the session,
and writes `/workspace/answer.json`. The verifier checks the output and writes
`reward.txt` (`1` or `0`) and `grade.json`.

## Prerequisites

1. Python 3.12+ with `harbor[smol]` and `traceroot-harbor` installed in the **same**
   environment (`--python 3.12` ensures `uv` fetches Python 3.12 even on hosts whose
   system Python is 3.11):

   ```bash
   uv tool install --python 3.12 "harbor[smol]" --with "git+https://github.com/traceroot-ai/traceroot-harbor.git"
   ```

   *(If you want to run with Docker instead of SmolVM, install `harbor` instead of `harbor[smol]`.)*

2. Three API keys in your shell environment:

   - `TRACEROOT_API_KEY` — TraceRoot project key from **Settings → API Keys**
     (`TRACEROOT_HOST_URL` defaults to `https://app.traceroot.ai`; set it only for self-hosted deployments)
   - `NOTTE_API_KEY` — Notte API key for `https://api.notte.cc/mcp`
   - `ANTHROPIC_API_KEY` — for `claude-code` (or use `OPENAI_API_KEY` with `-a codex`)

   ```bash
   export TRACEROOT_API_KEY="..."
   export NOTTE_API_KEY="..."
   export ANTHROPIC_API_KEY="..."
   ```

## Run

From the repository root:

```bash
harbor plugins list

harbor run \
  -p ./examples/smol-notte-smoke-test \
  -e smol \
  -a claude-code \
  -m anthropic/claude-sonnet-5-5 \
  --plugin traceroot \
  -y
```

To run on Linux/cloud hosts without `/dev/kvm`, use Smol Cloud by setting `SMOL_CLOUD_TOKEN`
and adding `--ek target=cloud` to `harbor run`.
To run with Docker instead of SmolVM, swap `-e smol` for `-e docker`.
To run with Codex instead of Claude Code, swap `-a claude-code -m anthropic/claude-sonnet-5-5`
for `-a codex -m openai/gpt-5-mini` (with `OPENAI_API_KEY`).

## Expected result

- Terminal prints `Reward: 1.0` and `TraceRoot import complete. Run IDs: <run-id>`.
- In TraceRoot **Evaluations**, open the run to inspect:
  - The verifier score (`1`) and `grade.json` explanation;
  - The trial trace tree (`environment_setup`, `agent_setup`, `agent_execution` with nested
    `LLM` → `TOOL` Notte MCP spans, and the `SCORER` `verifier` span);
  - Root span metadata (`environment_type: smol`, `mcp_servers: ["notte"]`).
