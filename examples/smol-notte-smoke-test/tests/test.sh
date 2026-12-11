#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier

node -e '
const fs = require("fs");
try {
  const data = JSON.parse(fs.readFileSync("/workspace/answer.json", "utf8"));
  const checks = {
    heading_matches: typeof data.heading === "string" && data.heading.trim() === "Example Domain",
    browser_id_present: typeof data.browser_id === "string" && data.browser_id.trim().length > 4,
    session_stopped: data.stopped === true,
  };
  const passed = Object.values(checks).every(Boolean);
  const grade = {
    passed,
    reward: passed ? 1 : 0,
    checks,
    answer: data,
  };
  fs.writeFileSync("/logs/verifier/grade.json", JSON.stringify(grade, null, 2) + "\n");
  fs.writeFileSync("/logs/verifier/reward.txt", passed ? "1\n" : "0\n");
  if (passed) {
    console.log("PASS:", JSON.stringify(data));
  } else {
    console.error("FAIL:", JSON.stringify(grade));
  }
} catch (err) {
  const grade = { passed: false, reward: 0, error: String(err) };
  fs.writeFileSync("/logs/verifier/grade.json", JSON.stringify(grade, null, 2) + "\n");
  fs.writeFileSync("/logs/verifier/reward.txt", "0\n");
  console.error("ERROR:", err.message);
}
'
