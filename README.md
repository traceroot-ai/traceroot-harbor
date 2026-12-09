# traceroot-harbor

Offline parsing, reward mapping and deterministic planning for saved
[Harbor](https://github.com/harbor-framework/harbor) jobs.

## Development

Use Python 3.12 or later. From the repository root:

```sh
python -m pip install -e '.[dev]'
python -m pytest
```

## Identity

Ids are pure functions of what Harbor recorded, never of directory names or import time.

* dataset: Harbor dataset name and resolved version; the dataset version is published once with an
  idempotency key over the task set and task digests, and a run always pins an explicit version.
* case: the task's identity from `lock.json` (name, type, git url and commit). Without a lock the
  identity is the task name together with its recorded checksum, so two revisions of a lockless
  task become two cases.
* run: one per (job id, dataset and resolved version, agent, agent version, model, agent config).
  The job id is Harbor's recorded id; a job with neither `result.json` id nor `config.json` job name
  falls back to the directory name, and then renaming the directory makes a new run.
* result: the case id, plus `~<suffix>` when the job takes more than one sample per task. The suffix
  is the first 8 hex characters of `sha256(JSON(["trial", trial_uuid]))` (compact JSON, no spaces).
* trace: first 16 bytes of sha256 of the trial UUID. Span times come from Harbor's timestamps.

## Rewards

Rewards are never rescaled and a missing reward is never turned into zero. A valid reward is stored as
a numeric score. A missing reward has no score row. A verifier error is stored as an errored result. A
reward Harbor marks invalid is stored as an errored score without a value, so it is left out of the
mean, matching Harbor's own denominator.
