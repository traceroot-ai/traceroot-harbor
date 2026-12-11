# Bayline `pay-rent` demo (Harbor + SmolVM + Notte CDP + TraceRoot)

A realistic multi-service benchmark task from
[traceroot-ai/personal-agent-bench](https://github.com/traceroot-ai/personal-agent-bench)
(`pay-rent`) wired for:

- **Harbor + SmolVM** (`-e smol`, or `-e docker`) running an agent such as `claude-code`
- **Notte cloud browser over CDP** bridged through `@playwright/mcp@0.0.68` so the agent
  can log into simulated sites (BayRent, CoastBank, BillLink) and you can watch the live
  session in **Notte Live Viewer**
- **Bayline virtual world** (`baymail`, `baychat`, `baycal` MCP servers + simulated web apps
  + deterministic `/__grade` endpoint)
- **traceroot-harbor** (`--plugin traceroot`) importing the evaluation score, verifier
  `grade.json`, hierarchical trace tree, and `notte.viewer_url` metadata into TraceRoot

> **Why Notte CDP + `@playwright/mcp` instead of Notte Hosted MCP?**
> Notte's hosted MCP endpoint instructs agents not to type credentials into login forms.
> Bridging a Notte session's CDP WebSocket through `@playwright/mcp@0.0.68 --output-mode stdout`
> lets the agent sign into Bayline's synthetic test accounts while still running the browser
> remotely on Notte with Live Viewer recording.

## Prerequisites

1. Python 3.12+ with `harbor[smol]` and `traceroot-harbor` installed in the **same**
   environment:

   ```bash
   uv tool install "harbor[smol]" --with "git+https://github.com/traceroot-ai/traceroot-harbor.git"
   ```

2. Node.js 20+ (for `npx @playwright/mcp@0.0.68`) and the `notte` CLI (`pip install notte`).
3. A checkout of [traceroot-ai/personal-agent-bench](https://github.com/traceroot-ai/personal-agent-bench)
   with its dependencies installed (unless you already have a hosted Bayline URL).
4. An HTTPS tunnel that can forward local ports to a public origin (for example,
   [Tailscale Funnel](https://tailscale.com/kb/1223/funnel) or ngrok) so the Notte cloud
   browser and SmolVM can reach your local Bayline world and Playwright MCP bridge.
5. API keys in your shell:

   ```bash
   export TRACEROOT_API_KEY="..."      # TRACEROOT_HOST_URL defaults to https://app.traceroot.ai
   export NOTTE_API_KEY="..."
   export ANTHROPIC_API_KEY="..."      # or OPENAI_API_KEY when using -a codex
   ```

## Step 1: Start the Bayline world proxy

Point `hosted_world_proxy.py` at your `personal-agent-bench` checkout (using that repo's
Python environment so `bayline`, `world`, and `uvicorn` are available):

```bash
/path/to/personal-agent-bench/.venv/bin/python \
  examples/bayline-pay-rent/hosted_world_proxy.py \
  --bench-dir /path/to/personal-agent-bench \
  --task pay-rent \
  --port 8788
```

Expose port `8788` over HTTPS (example with Tailscale Funnel):

```bash
tailscale funnel --bg 8788
# Suppose this prints https://<your-host>.ts.net
export BAYLINE_BASE_URL="https://<your-host>.ts.net"
```

Verify the proxy responds:

```bash
curl -fsS "$BAYLINE_BASE_URL/__health"
```

## Step 2: Start a Notte CDP session and Playwright MCP bridge

Create a Notte browser session and capture its session ID, CDP WebSocket URL, and Live Viewer URL:

```bash
notte sessions start --headless=false -o json > /tmp/notte_session.json
export NOTTE_SESSION_ID="$(jq -r '.session_id' /tmp/notte_session.json)"
export NOTTE_VIEWER_URL="$(notte sessions viewer "$NOTTE_SESSION_ID")"
NOTTE_CDP_URL="$(notte sessions cdp-url "$NOTTE_SESSION_ID")"

echo "Live Viewer: $NOTTE_VIEWER_URL"
```

In a second terminal, bridge that CDP endpoint over HTTP MCP (pin `0.0.68` and
`--output-mode stdout` so snapshots return inline):

```bash
npx -y @playwright/mcp@0.0.68 \
  --cdp-endpoint "$NOTTE_CDP_URL" \
  --host 127.0.0.1 \
  --port 8939 \
  --allowed-hosts '*' \
  --output-mode stdout
```

Expose port `8939` over HTTPS (example with Tailscale Funnel on a subpath):

```bash
tailscale funnel --bg --set-path /pw-mcp 8939
export BROWSER_MCP_URL="$BAYLINE_BASE_URL/pw-mcp/mcp"
```

## Step 3: Render the Harbor task directory

Use `render.py` to turn `template/` into a concrete Harbor task directory (also writes
`tests/links.json` with your `notte.viewer_url` so `traceroot-harbor` attaches it to the
root span metadata):

```bash
python3 examples/bayline-pay-rent/render.py \
  --bayline-url "$BAYLINE_BASE_URL" \
  --browser-mcp-url "$BROWSER_MCP_URL" \
  --notte-session-id "$NOTTE_SESSION_ID" \
  --notte-viewer-url "$NOTTE_VIEWER_URL" \
  --out /tmp/bayline-pay-rent-task
```

## Step 4: Run with Harbor + TraceRoot

Before each repeat run on the same proxy instance, reset the Bayline SQLite database:

```bash
curl -fsS -X POST "$BAYLINE_BASE_URL/__reset"
```

Run the trial:

```bash
harbor run \
  -p /tmp/bayline-pay-rent-task \
  -e smol \
  -a claude-code \
  -m anthropic/claude-sonnet-5-5 \
  --plugin traceroot \
  -y
```

Open `$NOTTE_VIEWER_URL` in your browser during the run to watch the agent operate BayRent
and CoastBank live, then open TraceRoot **Evaluations** when the run finishes to inspect
the hierarchical trace, verifier `grade.json`, and root span metadata (`environment_type`,
`mcp_servers`, `notte.viewer_url`, `bayline.world_url`).

## Cleanup

Stop the Notte session when done (archives the recording and stops billing) and disable
your tunnel:

```bash
notte sessions stop "$NOTTE_SESSION_ID" -y
tailscale funnel --https=443 off
```
