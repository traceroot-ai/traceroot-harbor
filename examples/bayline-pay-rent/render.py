"""Render the Bayline pay-rent Harbor task template with concrete URLs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlparse

TEMPLATE_DIR = Path(__file__).resolve().parent / "template"
TEXT_FILES = (
    Path("task.toml"),
    Path("instruction.md"),
    Path("environment/RULES.md"),
    Path("environment/SITES.md"),
    Path("environment/vault.json"),
    Path("tests/test.sh"),
)


def _validate_url(value: str, name: str) -> str:
    cleaned = value.strip().rstrip("/")
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise SystemExit(f"{name} must be a valid http(s) URL without whitespace")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SystemExit(f"{name} must start with http:// or https://, got {value!r}")
    return cleaned


def render(
    *,
    bayline_url: str,
    browser_mcp_url: str,
    out_dir: Path,
    notte_session_id: str | None = None,
    notte_viewer_url: str | None = None,
) -> Path:
    """Write a runnable Harbor task directory from template/ into out_dir."""
    bayline_base = _validate_url(bayline_url, "--bayline-url")
    browser_mcp = _validate_url(browser_mcp_url, "--browser-mcp-url")
    replacements = {
        "__BAYLINE_BASE_URL__": bayline_base,
        "__BROWSER_MCP_URL__": browser_mcp,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in TEXT_FILES:
        src = TEMPLATE_DIR / rel
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = src.read_text(encoding="utf-8")
        for placeholder, target in replacements.items():
            text = text.replace(placeholder, target)
        dst.write_text(text, encoding="utf-8")
        if rel == Path("tests/test.sh"):
            dst.chmod(0o755)

    links: dict[str, str] = {"bayline.world_url": bayline_base}
    if notte_session_id and notte_session_id.strip():
        links["notte.session_id"] = notte_session_id.strip()
    if notte_viewer_url and notte_viewer_url.strip():
        links["notte.viewer_url"] = _validate_url(notte_viewer_url, "--notte-viewer-url")
    (out_dir / "tests" / "links.json").write_text(
        json.dumps(links, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the Bayline pay-rent Harbor task template into a runnable directory."
    )
    parser.add_argument(
        "--bayline-url",
        default=os.environ.get("BAYLINE_BASE_URL", ""),
        help="Public or reachable base URL of the Bayline proxy (or BAYLINE_BASE_URL env var).",
    )
    parser.add_argument(
        "--browser-mcp-url",
        default=os.environ.get("BROWSER_MCP_URL", ""),
        help="Reachable URL of the Playwright/Notte browser MCP server (or BROWSER_MCP_URL).",
    )
    parser.add_argument(
        "--notte-session-id",
        default=os.environ.get("NOTTE_SESSION_ID"),
        help="Optional Notte session ID to attach to verifier/links.json.",
    )
    parser.add_argument(
        "--notte-viewer-url",
        default=os.environ.get("NOTTE_VIEWER_URL"),
        help="Optional Notte live viewer URL to attach to verifier/links.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./rendered-bayline-pay-rent"),
        help="Output Harbor task directory (default: ./rendered-bayline-pay-rent).",
    )
    args = parser.parse_args()
    out = render(
        bayline_url=args.bayline_url,
        browser_mcp_url=args.browser_mcp_url,
        out_dir=args.out,
        notte_session_id=args.notte_session_id,
        notte_viewer_url=args.notte_viewer_url,
    )
    print(f"Rendered Harbor task to {out.resolve()}")


if __name__ == "__main__":
    main()
