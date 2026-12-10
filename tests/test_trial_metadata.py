"""Tests for trial environment, MCP server names, external links, and root metadata JSON."""

from __future__ import annotations

import json
from pathlib import Path

from traceroot_harbor.jobdir import read_job
from traceroot_harbor.plan import build_plan
from traceroot_harbor.spans import _get, build_trace
from traceroot_harbor.upload import _result_body

from .conftest import traj, write_job


def _root(built):
    spans = [s for rs in built.request.resource_spans for ss in rs.scope_spans for s in ss.spans]
    return next(s for s in spans if not s.parent_span_id)


def test_environment_mcp_servers_and_external_links_metadata(tmp_path: Path) -> None:
    task_dir = tmp_path / "task_src"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text(
        """
[environment]
docker_image = "node:22-bookworm"

[[environment.mcp_servers]]
name = "browser"
transport = "streamable-http"
url = "https://api.notte.cc/mcp"
headers = { Authorization = "Bearer ${NOTTE_API_KEY}" }

[[environment.mcp_servers]]
name = "baymail"
transport = "streamable-http"
url = "https://world.example/s/mcp/baymail/mcp"
""".strip()
    )

    job_dir = write_job(
        tmp_path,
        [{"task": "pay-rent", "rewards": {"reward": 1}, "cost": 0.02, "traj": traj([0.02], 0.02)}],
    )
    lock = json.loads((job_dir / "lock.json").read_text())
    lock["trials"][0]["task"]["name"] = "x/pay-rent"
    lock["trials"][0]["task"]["path"] = str(task_dir)
    (job_dir / "lock.json").write_text(json.dumps(lock))

    trial_dir = job_dir / "pay-rent__0"
    raw = json.loads((trial_dir / "result.json").read_text())
    raw["config"]["environment"] = {"type": "smol"}
    raw["config"]["agent"]["mcp_servers"] = [{"name": "browser"}, {"name": "extra_mcp"}]
    raw["agent_result"]["metadata"] = {
        "replay_url": "https://replay.example/r/1",
        "api_token": "should-be-ignored",
    }
    (trial_dir / "result.json").write_text(json.dumps(raw))

    verifier_dir = trial_dir / "verifier"
    verifier_dir.mkdir(parents=True, exist_ok=True)
    (verifier_dir / "links.json").write_text(
        json.dumps(
            {
                "notte.session_id": "sid-456",
                "notte.viewer_url": "https://console.notte.cc/static/viewer?s=456",
                "secret_key": "must-not-appear",
            }
        )
    )

    job = read_job(job_dir)
    plan = build_plan(job)
    tp = plan.partitions[0].trials[0]
    root = _root(build_trace(tp.trial))

    assert _get(root, "harbor.environment.type") == "smol"
    assert _get(root, "harbor.mcp_servers") == "browser, extra_mcp, baymail"
    assert _get(root, "notte.session_id") == "sid-456"
    assert _get(root, "notte.viewer_url") == "https://console.notte.cc/static/viewer?s=456"
    assert _get(root, "harbor.link.replay_url") == "https://replay.example/r/1"
    assert _get(root, "harbor.link.secret_key") is None
    assert _get(root, "harbor.link.api_token") is None

    root_meta = json.loads(_get(root, "traceroot.span.metadata"))
    assert root_meta["environment_type"] == "smol"
    assert root_meta["mcp_servers"] == ["browser", "extra_mcp", "baymail"]
    assert root_meta["notte.session_id"] == "sid-456"
    assert "secret_key" not in root_meta
    assert "api_token" not in root_meta

    body = _result_body(plan.partitions[0], tp, with_trace=True)
    cand = json.loads(body["candidate_output"])
    assert cand["environment_type"] == "smol"
    assert cand["mcp_servers"] == ["browser", "extra_mcp", "baymail"]
    assert cand["external_links"]["notte.session_id"] == "sid-456"
    assert "secret_key" not in cand["external_links"]


def test_links_json_symlink_is_ignored(tmp_path: Path) -> None:
    job_dir = write_job(
        tmp_path,
        [{"task": "smoke", "rewards": {"reward": 1}, "cost": 0.01, "traj": traj([0.01], 0.01)}],
    )
    trial_dir = job_dir / "smoke__0"
    artifacts_dir = trial_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside_links.json"
    outside.write_text(json.dumps({"notte.session_id": "leaked"}))
    (artifacts_dir / "links.json").symlink_to(outside)

    trial = read_job(job_dir).trials[0]
    assert trial.external_links == {}
