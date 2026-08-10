# TASK.md — triage-sklearn

Priority task list. See `PLANNING.md` for architecture context.

## High priority

- [ ] **Replace `scripts/generate_fixtures.py` with a real case-intake data
  source** — the CLI currently only ever trains/tests on synthetic fixtures.
  This is the primary next-step extension called out in `PLANNING.md`.
- [ ] **Add CI** — no workflow currently runs `uv run pytest` on push; a
  clean `uv sync` + `uv run pytest` + `docker build` should be the merge bar.
- [ ] **Restructure `tests/__init__.py` into `test_*.py` modules** — all
  tests currently live in one file (`TestDossierParser`, `TestPreprocessor`,
  `TestCostWeights`, `TestModelTrainer`, `TestTriageReport`); splitting per
  milestone would match conventional pytest discovery/layout.

## Medium priority

- [ ] **Dossier parsing robustness** — `parse_dossier()` is regex-based and
  silently falls back to dataclass defaults on non-matching text; add
  validation/logging when expected fields aren't found so a
  differently-worded dossier doesn't fail silently (same concern as
  `spectral-deconvolution`'s calibration dossier parsing).
- [ ] **Surface dossier-minimum violations as a hard failure mode** —
  `cli.py` currently only logs a warning when CV F1 or test accuracy falls
  below the dossier's `min_weighted_f1`/`min_accuracy`; decide whether that
  should instead be a non-zero exit code for CI/production use.
- [ ] **Split train/serve Docker images** — `Dockerfile` currently generates
  fixtures and runs the full pipeline as one `CMD`; consider separating
  fixture/data generation from the trained-model-serving path once a real
  data source lands.

## Low priority / infra

- [x] Cost-sensitive model training with asymmetric FN/FP sample weighting
  (`compute_cost_weights`).
- [x] Sigmoid probability calibration (`CalibratedClassifierCV`) on all
  candidate models.
- [x] Ranked triage report (JSON + CSV + diagnostic plots).
- [x] `pytest` suite in `tests/__init__.py` covering all three milestones.
- [x] Dockerfile + `docker-compose.yml`.
- [x] UV-based dependency management (`pyproject.toml`, replacing
  `requirements.txt`).
- [x] `.gitignore` covering `fixtures/`, `results/`, `__pycache__/`,
  `graphify-out/`.
- [ ] `.planning/` `graphify` scaffold (`config.json` + `graphs/`) is
  present but not otherwise populated — out of scope for this Framework
  migration.
