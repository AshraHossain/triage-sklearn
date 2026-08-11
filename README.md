# Cost-Sensitive Triage Trainer (scikit-learn)

Production Python version of the Weka triage task.
Same problem domain — proper ML stack.

Trains a cost-sensitive triage classifier from structured case records
and a 50k-token adjudication dossier using scikit-learn.

## Why This Exists
The Weka version (triage-weka/) demonstrates the task as specified.
This version demonstrates how you'd actually build it in production:
Python + scikit-learn + calibrated probabilities + proper diagnostics.

## Milestones
1. **Parse Dossier Rules** — Long Context extraction (same as Weka version)
2. **Train Models** — RandomForest/GradientBoosting/Logistic with cost-sensitive
   sample weighting, cross-validation, probability calibration
3. **Generate Triage Report** — Ranked JSON + CSV + diagnostic plots

## Framework

This project follows SuperClaude Framework conventions — see [PLANNING.md](PLANNING.md) for architecture and [TASK.md](TASK.md) for priorities. Contributions welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quickstart

```bash
uv sync
uv run python scripts/generate_fixtures.py

python cli.py \
  --dossier fixtures/dossier.txt \
  --train   fixtures/train.csv \
  --test    fixtures/test.csv \
  --output  results/ \
  --model   best \
  --cv      5 \
  --plot

uv run pytest tests/ -v
```

## Outputs
```
results/
├── extracted_config.json        # Dossier rules extracted (Long Context)
├── cv_metrics.json              # Cross-validation metrics
├── test_metrics.json            # Hold-out evaluation + feature importances
├── triage_model.pkl             # Serialized sklearn pipeline
├── triage_report.json           # Ranked triage report (all cases)
├── triage_report.csv            # Summary CSV
└── plots/
    └── triage_diagnostics.png   # Priority distribution + decision breakdown
```

## Architecture
```
parse_dossier()         →  DossierRules  (Long Context: 50k-token extraction)
TriagePreprocessor      →  X, y arrays   (normalization, exclusions, exceptions)
compute_cost_weights()  →  sample_weight (asymmetric FN/FP cost encoding)
TriageModelTrainer      →  calibrated sklearn pipeline
TriageReportGenerator   →  ranked CaseScore list → JSON/CSV/plots
```

## Cost-Sensitive Learning Approach

The dossier defines asymmetric error costs:
- **False negative** (under-predicting severity): 8.0 × delta
- **False positive** (over-predicting severity): 1.0 × delta

These are encoded as per-sample weights during model training.
CRITICAL cases receive the highest weights — misclassifying them
as LOW is 24× more costly than the reverse.

## MediSense AI Connection

This architecture maps directly to clinical decision support:
- Adjudication dossier → clinical protocol / regulatory SOP
- Label precedence → triage severity scale (ESI, CTAS)
- Asymmetric costs → FDA/GxP risk-weighted classification
- Long Context extraction → automated regulatory rule parsing

## Portfolio Positioning

This project demonstrates:
- End-to-end ML pipeline from raw data to ranked decisions
- Long Context reasoning over technical documents
- Cost-sensitive learning with asymmetric penalty encoding
- Production-grade code: calibration, cross-validation, diagnostics
- Safety-critical framing aligned with DO-178C / 21 CFR Part 11 background

## License

Proprietary. See [LICENSE](LICENSE). All rights reserved.
