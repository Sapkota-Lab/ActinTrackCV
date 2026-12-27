# AGENTS.md

Guidance for coding agents working in ActinTrackCV.

## Scope

Preserve existing scientific behavior. The tracker is traditional computer vision. Do not add model-training dependencies, change calibration meaning, or alter persisted schemas unless a task explicitly requires it.

Active branch work is VO-8 on `feature/video-orientation`: compact Sample Results, Analysis-menu detail access, and sample-load read reuse. Remaining investigation: Metric Analysis VIEW does not overlay manual filament traces.

## Tests

- Run targeted tests for the files and behavior you change.
- Run the full publication gates only at meaningful milestones or releases:
  - `python -m unittest discover -s tests -v`
  - `python scripts/validate_tracker.py`
  - `python scripts/validate_tracker.py --tracking-method template`
  - `python scripts/validate_optical_flow.py`
  - `python scripts/validate_stage_calibration.py --synthetic`
  - `Rscript tests/test_shiny_helpers.R`
  - `python scripts/validate_shiny_workflow.py`
- Cloud runs use synthetic fixtures only. Do not upload research datasets, keys, or logs.

## Local vs cloud

Native GUI verification stays local. Cloud agents may prepare the Ubuntu environment with `scripts/cloud_bootstrap.sh` and run offscreen/synthetic checks. R 4.4 Shiny gates are owned by GitHub Actions unless R is already installed.

## Git

Work on the feature branch. Do not merge to `main` or push without approval. After GPT review, apply iterative corrections in the same thread on the feature branch.

See `docs/CLOUD_HANDOFF.md` and `CLAUDE.md`.
