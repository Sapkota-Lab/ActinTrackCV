# Cloud handoff

Local-only baseline for later cloud validation. This document does not start cloud jobs.

## What cloud may do

- Use synthetic fixtures and repository tests only.
- Prepare Ubuntu with `scripts/cloud_bootstrap.sh`.
- Run targeted tests for the current change.
- Run full publication gates at meaningful milestones or releases.

## What stays local

- Native PyQt GUI verification.
- Any research dataset, workspace, or microscopy file.
- Secrets, tokens, and personal machine paths.

## GitHub Actions

`.github/workflows/validation.yml` still runs on pushes to `main`/`master` and on pull requests into those branches. Deliberate milestone pushes may use `cloud-baseline/**`.

The workflow keeps the Ubuntu standard runner, Python 3.12, `QT_QPA_PLATFORM=offscreen`, R 4.4, and the existing gates. It uses `contents: read`, prints the verified HEAD SHA, dependency versions, and Python unittest count with pass/fail, and keeps a failing exit status. Artifact upload is skipped for `cloud-baseline/**` runs. Datasets and logs are not uploaded.

## Cloud Agent environment

Documented install command:

```bash
bash scripts/cloud_bootstrap.sh
```

The same command is stored in `.cursor/environment.json`. Builds read committed environment files from the default branch. Because this work stays on `feature/video-orientation` and the default branch will not change, configure the Grok Build / Cursor Cloud Agent dashboard with that install command. Do not auto-run tests from bootstrap.

R 4.4 and `jsonlite` publication gates remain GitHub Actions-owned unless R is already installed in the agent environment.

## Review loop

Keep corrections on the feature branch. Do not merge to `main` or push without approval. After GPT review, apply iterative same-thread fixes on that branch.

Active scope is VO-9. Metric Analysis VIEW can inspect a current saved Manual Filament Orientation snapshot for stills and videos. Native GUI verification stays local.
