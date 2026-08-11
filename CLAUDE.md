# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**triage-sklearn** is a cost-sensitive triage classifier using scikit-learn. It trains ML models on structured patient case records guided by rules extracted from a long-form adjudication dossier (~50k tokens). The output is a ranked triage report assigning each case a severity decision (IMMEDIATE/URGENT/SEMI-URGENT/NON-URGENT).

## Commands

**Setup:**
```bash
uv sync
uv run python scripts/generate_fixtures.py   # generates fixtures/dossier.txt, train.csv, test.csv
```

**Run end-to-end:**
```bash
python cli.py \
  --dossier fixtures/dossier.txt \
  --train fixtures/train.csv \
  --test fixtures/test.csv \
  --output results/ \
  --model best \
  --cv 5 \
  --plot \
  --verbose
```

**Run tests:**
```bash
uv run pytest tests/ -v
uv run pytest tests/ -v -k "TestDossierParser"   # single test class
uv run pytest tests/ -v -k "test_label_encoding"  # single test
```

## Framework

This project follows the SuperClaude Framework structure adopted across the portfolio — see [PLANNING.md](PLANNING.md) for architecture and [TASK.md](TASK.md) for priorities. Dependencies are managed with UV (`pyproject.toml` + `uv.lock`), not pip/requirements.txt directly.

## Architecture

Data flows through three sequential milestones orchestrated by `cli.py`:

```
dossier.txt (50k-token document)
  → dossier_parser.parse_dossier()   → DossierRules (extracted config)
  → model_pipeline.TriagePreprocessor  → normalized X_train / encoded y_train
  → model_pipeline.TriageModelTrainer  → calibrated sklearn pipeline
  → report_generator.TriageReportGenerator → ranked JSON/CSV/plots
```

### Key modules

**`features/dossier_parser.py`** — Regex-based extraction from scattered sections of the adjudication dossier. Produces a `DossierRules` dataclass holding label precedence, asymmetric cost penalties (`fn_penalty=8.0`, `fp_penalty=1.0`), per-feature normalization params, decision thresholds, feature weights, excluded features, and exception patterns. `get_cost_matrix()` builds the asymmetric matrix used for sample weighting.

**`features/model_pipeline.py`** — Three responsibilities:
- `TriagePreprocessor`: applies exception overrides (e.g., "septic_shock" → force CRITICAL), drops excluded features, encodes labels by dossier precedence, normalizes per extracted bounds.
- `compute_cost_weights()`: derives per-sample training weights from the cost matrix so under-predicting severity is penalized 8× more than over-predicting.
- `TriageModelTrainer`: cross-validates four candidates (RandomForest, GradientBoosting, LogisticRegression, NaiveBayes), selects best by weighted-F1, applies sigmoid probability calibration.

**`features/report_generator.py`** — Post-training scoring. `CaseScore.triage_priority = 0.65 × severity_weight + 0.35 × confidence`, optionally boosted by dossier feature weights. Writes `triage_report.json`, `triage_report.csv`, and a 3-panel diagnostic PNG.

**`scripts/generate_fixtures.py`** — Creates synthetic development fixtures. Run this before the first `cli.py` invocation.

### Outputs (in `--output` directory)

| File | Contents |
|------|----------|
| `extracted_config.json` | Parsed dossier rules |
| `cv_metrics.json` | Cross-validation scores |
| `test_metrics.json` | Hold-out evaluation, feature importances, cost matrix |
| `triage_model.pkl` | Serialized model + preprocessor + rules |
| `triage_report.json` | Ranked cases with probabilities and decisions |
| `triage_report.csv` | Summary table (rank, case_id, label, decision, priority) |
| `plots/triage_diagnostics.png` | Priority histogram, label pie chart, decision bar chart |

## Design Constraints

- **Cost asymmetry is load-bearing.** The 8:1 FN:FP penalty comes from the dossier, not from code constants. Changes to cost encoding must flow through `DossierRules.get_cost_matrix()` → `compute_cost_weights()` → sample weights at `model.fit()`.
- **Exception patterns override ML predictions.** They are applied in `TriagePreprocessor.fit_transform()` before training, not as post-processing. Tests in `TestPreprocessor` cover this.
- **Probability calibration is required.** All models are wrapped in `CalibratedClassifierCV(method="sigmoid")` before use; raw predicted probabilities from uncalibrated models should not be used in scoring.
- **Dossier parsing is fragile by design.** `parse_dossier()` uses regex on unstructured text; the `rules_extracted` counter on `DossierRules` is the signal for whether extraction succeeded.
