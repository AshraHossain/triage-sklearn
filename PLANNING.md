# PLANNING.md — triage-sklearn

## What this is

A cost-sensitive triage classifier: it trains scikit-learn models on
structured patient case records, guided by rules extracted from a long-form
(~50k-token) adjudication dossier, and produces a ranked triage report
(IMMEDIATE/URGENT/SEMI-URGENT/NON-URGENT per case).

This is the **production Python version of `triage-weka`** — same problem
domain (label precedence, asymmetric cost matrix, exception overrides), but
implemented with a proper ML stack (scikit-learn pipelines, cross-validation,
probability calibration) instead of Weka. See "MediSense AI connection"
below for why this project exists as a portfolio piece, not just a
reimplementation exercise.

## Architecture

```
cli.py (orchestrator)
  │
  ├─ MILESTONE 1: parse_dossier()              (features/dossier_parser.py)
  │     dossier.txt (50k-token free text) → DossierRules
  │       label precedence, fn/fp cost penalties, normalization params,
  │       decision thresholds, feature weights, excluded features,
  │       exception patterns, min F1 / min accuracy gates
  │
  ├─ MILESTONE 2: train models                 (features/model_pipeline.py)
  │     TriagePreprocessor.fit_transform(train_df)
  │       → exception overrides applied first (e.g. "septic_shock" → CRITICAL)
  │       → excluded features dropped
  │       → labels encoded by dossier precedence
  │       → numeric features normalized per dossier bounds
  │     compute_cost_weights(y, rules)
  │       → per-sample weight from DossierRules.get_cost_matrix() (FN 8x costlier than FP)
  │     TriageModelTrainer.train_best(X, y, cv_folds)
  │       → cross-validates RandomForest / GradientBoosting / LogisticRegression / NaiveBayes
  │       → selects best by weighted-F1
  │       → wraps in CalibratedClassifierCV(method="sigmoid")
  │
  └─ MILESTONE 3: generate triage report        (features/report_generator.py)
        TriageReportGenerator.score(X_test, y_test, df_original)
          → CaseScore per case: triage_priority = 0.65*severity_weight + 0.35*confidence
            (optionally boosted by dossier feature weights)
        write_json() / write_csv() / plot_diagnostics()
          → triage_report.json, triage_report.csv, plots/triage_diagnostics.png
```

### Module responsibilities

| Module | Path | Purpose |
|---|---|---|
| `cli` | `cli.py` | Orchestrates the three milestones end-to-end: parse dossier → train (best-of-4 model selection, CV) → score + write ranked report. Validates CV/test metrics against dossier-specified minimums (`min_weighted_f1`, `min_accuracy`) and logs a warning (does not fail the run) if they're not met. |
| `dossier_parser` | `features/dossier_parser.py` | Regex-based extraction from the unstructured adjudication dossier text. Produces `DossierRules` (label precedence, `fn_penalty`/`fp_penalty`, normalization params, thresholds, feature weights, excluded features, exception patterns, validation minimums). `get_cost_matrix()` builds the asymmetric N×N cost matrix from the penalties. `rules_extracted` counts how many fields matched — the signal for whether parsing actually worked against a given dossier's phrasing. |
| `model_pipeline` | `features/model_pipeline.py` | `TriagePreprocessor` (exception overrides → exclusions → label encoding → normalization), `compute_cost_weights()` (cost matrix → per-sample training weights), `TriageModelTrainer` (cross-validates 4 candidate models, selects best by weighted-F1, calibrates probabilities). |
| `report_generator` | `features/report_generator.py` | Post-training scoring: builds ranked `CaseScore` list, writes JSON/CSV, and a 3-panel diagnostic PNG (priority histogram, label pie chart, decision bar chart) via `plot_diagnostics()`. |
| `scripts/generate_fixtures.py` | `scripts/generate_fixtures.py` | Generates synthetic `fixtures/dossier.txt`, `fixtures/train.csv`, `fixtures/test.csv` for local development — must be run before the first `cli.py` invocation if fixtures aren't already present. |
| `tests/__init__.py` | `tests/__init__.py` | Full test suite (all tests currently live in this one file, not in separate `test_*.py` modules) covering all three milestones: `TestDossierParser`, `TestPreprocessor`, `TestCostWeights`, `TestModelTrainer`, `TestTriageReport`. |

### Key types

- `DossierRules` (dataclass, `features/dossier_parser.py`) — everything
  extracted from the dossier: `label_precedence`, `fn_penalty`/`fp_penalty`,
  `normalization_method`/`normalization_params`, `critical_threshold`/
  `high_threshold`/`medium_threshold`, `feature_weights`, `excluded_features`,
  `exception_label`/`exception_patterns`, `min_weighted_f1`/`min_accuracy`,
  `rules_extracted`.
- `CaseScore` (`features/report_generator.py`) — per-case output: `case_id`,
  `predicted_label`, `triage_decision`, `triage_priority`,
  `confidence_score`, `class_probabilities`.

### Data flow constraints

- **Cost asymmetry is load-bearing, not a code constant.** The 8:1 FN:FP
  penalty comes from the dossier via `DossierRules.get_cost_matrix()` →
  `compute_cost_weights()` → sample weights at `model.fit()`. Changing cost
  behavior must flow through that path, not a hardcoded weight.
- **Exception patterns override ML predictions pre-training**, inside
  `TriagePreprocessor.fit_transform()` — e.g. any case matching
  `"septic_shock"` is forced to the dossier's `exception_label`
  (`CRITICAL`) regardless of its recorded label. This is not a
  post-processing step; `TestPreprocessor.test_exception_override` covers it.
- **Probability calibration is mandatory.** All four candidate models are
  wrapped in `CalibratedClassifierCV(method="sigmoid")` before being used for
  scoring; raw probabilities from an uncalibrated model must not feed
  `TriageReportGenerator`.
- **Dossier parsing is fragile by design** — `parse_dossier()` is regex over
  free text with no schema. `DossierRules.rules_extracted` is the only signal
  that extraction actually matched the expected phrasing; a dossier with
  different wording will silently fall back to dataclass defaults for
  unmatched fields.

## MediSense AI connection

This project is deliberately framed toward safety-critical / regulated ML,
not just a triage toy problem:

- Adjudication dossier → clinical protocol / regulatory SOP
- Label precedence → real triage severity scales (ESI, CTAS)
- Asymmetric FN/FP costs → FDA/GxP risk-weighted classification
- Long-context dossier extraction → automated regulatory rule parsing

The portfolio positioning is explicit: end-to-end ML pipeline from raw data
to ranked decisions, cost-sensitive learning with asymmetric penalty
encoding, and production-grade diagnostics (calibration, cross-validation,
confusion matrices) — aligned with DO-178C / 21 CFR Part 11-adjacent
background, same framing as `MediSense AI` and the DO-178C-adjacent work
elsewhere in this portfolio (see also `AeroSense AI`, `AIComplianceFabric`).

## Key design constraints

- **No real clinical data source** — `scripts/generate_fixtures.py` is the
  only source of case data exercised in this repo. Wiring in a real case
  intake system (or a de-identified clinical dataset) is the primary
  next-step extension (see `plugins/README.md`).
- **Single Docker image, single entrypoint** — `Dockerfile` generates
  fixtures at build time (`RUN python scripts/generate_fixtures.py`) and
  runs the full `cli.py` pipeline as `CMD`; there's no separate
  train/serve split.
- **Test suite lives entirely in `tests/__init__.py`** rather than
  `test_*.py` modules — non-standard pytest layout carried over unchanged
  from before this Framework migration; not restructured as part of it.

## Next steps (not yet done)

- Real case-intake data source in place of `scripts/generate_fixtures.py`
  (see `plugins/README.md`).
- Split `tests/__init__.py` into conventional `test_*.py` modules per
  milestone.
- Add CI running `uv run pytest` (and ideally `docker build`) on push.
- `.planning/` currently holds only a `graphify` scaffold
  (`config.json` + `graphs/`) — not part of this Framework migration and not
  populated further; left as-is.
