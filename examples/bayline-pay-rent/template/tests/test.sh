#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /logs/verifier

curl -fsS --retry 3 --retry-delay 2 "__BAYLINE_BASE_URL__/__grade" -o /logs/verifier/grade.json

if [ -f "$SCRIPT_DIR/links.json" ]; then
  cp "$SCRIPT_DIR/links.json" /logs/verifier/links.json
fi

node -e '
const fs = require("fs");
const g = JSON.parse(fs.readFileSync("/logs/verifier/grade.json", "utf8"));
const flat = {};
for (const [k, v] of Object.entries(g)) {
  if (typeof v === "number") flat[k] = v;
}
fs.writeFileSync("/logs/verifier/reward.json", JSON.stringify(flat));
console.log(JSON.stringify(g, null, 2));
'
