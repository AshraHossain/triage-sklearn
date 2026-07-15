# Graph Report - triage-sklearn  (2026-06-05)

## Corpus Check
- 8 files · ~5,550 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 138 nodes · 211 edges · 12 communities (10 shown, 2 thin omitted)
- Extraction: 74% EXTRACTED · 26% INFERRED · 0% AMBIGUOUS · INFERRED: 54 edges (avg confidence: 0.67)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 8|Community 8]]
- [[_COMMUNITY_Community 9|Community 9]]
- [[_COMMUNITY_Community 10|Community 10]]

## God Nodes (most connected - your core abstractions)
1. `TriagePreprocessor` - 28 edges
2. `TestDossierParser` - 24 edges
3. `TriageModelTrainer` - 22 edges
4. `TriageReportGenerator` - 15 edges
5. `DossierRules` - 14 edges
6. `TestTriageReport` - 14 edges
7. `TestPreprocessor` - 11 edges
8. `TestModelTrainer` - 11 edges
9. `Cost-Sensitive Triage Trainer (scikit-learn)` - 9 edges
10. `compute_cost_weights()` - 8 edges

## Surprising Connections (you probably didn't know these)
- `main()` --calls--> `parse_dossier()`  [INFERRED]
  cli.py → features/dossier_parser.py
- `main()` --calls--> `TriagePreprocessor`  [INFERRED]
  cli.py → features/model_pipeline.py
- `main()` --calls--> `TriageModelTrainer`  [INFERRED]
  cli.py → features/model_pipeline.py
- `main()` --calls--> `TriageReportGenerator`  [INFERRED]
  cli.py → features/report_generator.py
- `TestDossierParser` --uses--> `DossierRules`  [INFERRED]
  tests/__init__.py → features/dossier_parser.py

## Communities (12 total, 2 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.17
Nodes (8): Cost-sensitive triage model pipeline using scikit-learn. Implements: feature pre, Trains and evaluates cost-sensitive triage classifiers., Evaluate trained model. Returns comprehensive metrics dict., Applies dossier-defined normalization and exclusion rules., TriageModelTrainer, TriagePreprocessor, TestModelTrainer, TestPreprocessor

### Community 2 - "Community 2"
Cohesion: 0.15
Nodes (8): CaseScore, Triage report generator. Scores and ranks held-out cases by predicted severity a, Write full triage report as JSON., Generate diagnostic plots., Scored and ranked triage case., Generate ranked triage reports from model predictions., Score all cases and return ranked list., TriageReportGenerator

### Community 3 - "Community 3"
Cohesion: 0.21
Nodes (6): compute_cost_weights(), Compute per-sample weights from dossier cost matrix.     Higher-severity classes, Train a single model with cost-sensitive sample weights., Train all candidate models and select best by cost-weighted F1.         Returns, Full cross-validation with multiple metrics., TestCostWeights

### Community 4 - "Community 4"
Cohesion: 0.15
Nodes (12): Architecture, code:bash (pip install -r requirements.txt), code:block2 (results/), code:block3 (parse_dossier()         →  DossierRules  (Long Context: 50k-), Cost-Sensitive Learning Approach, Cost-Sensitive Triage Trainer (scikit-learn), MediSense AI Connection, Milestones (+4 more)

### Community 5 - "Community 5"
Cohesion: 0.17
Nodes (10): Architecture, code:bash (pip install -r requirements.txt), code:bash (python cli.py \), code:bash (pytest tests/ -v), code:block4 (dossier.txt (50k-token document)), Commands, Design Constraints, Key modules (+2 more)

### Community 6 - "Community 6"
Cohesion: 0.2
Nodes (7): DossierRules, parse_dossier(), Long Context adjudication dossier parser. Extracts triage rules from a 50k+ toke, Extracted rules from adjudication dossier., Build asymmetric cost matrix as nested list.         cost[i][j] = cost of predic, Extract triage rules from 50k-token adjudication dossier.     Rules are scattere, rules()

### Community 8 - "Community 8"
Cohesion: 0.29
Nodes (4): Encode labels using dossier-defined precedence order., Apply dossier-defined min/max normalization to known features., Fit preprocessor on training data and transform.         Returns (X, y) arrays., Transform new data using fitted preprocessor.

### Community 9 - "Community 9"
Cohesion: 0.47
Nodes (4): make_df(), Tests for cost-sensitive triage pipeline (scikit-learn version)., test_df(), train_df()

### Community 10 - "Community 10"
Cohesion: 0.6
Nodes (4): main(), parse_args(), Cost-Sensitive Triage CLI — scikit-learn Portfolio Version  This is the producti, setup_logging()

## Knowledge Gaps
- **40 isolated node(s):** `Cost-Sensitive Triage CLI — scikit-learn Portfolio Version  This is the producti`, `Long Context adjudication dossier parser. Extracts triage rules from a 50k+ toke`, `Extracted rules from adjudication dossier.`, `Build asymmetric cost matrix as nested list.         cost[i][j] = cost of predic`, `Extract triage rules from 50k-token adjudication dossier.     Rules are scattere` (+35 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `TestDossierParser` connect `Community 1` to `Community 0`, `Community 9`, `Community 2`, `Community 6`?**
  _High betweenness centrality (0.210) - this node is a cross-community bridge._
- **Why does `TriagePreprocessor` connect `Community 0` to `Community 1`, `Community 3`, `Community 6`, `Community 7`, `Community 8`, `Community 9`, `Community 10`?**
  _High betweenness centrality (0.196) - this node is a cross-community bridge._
- **Why does `TriageModelTrainer` connect `Community 0` to `Community 1`, `Community 3`, `Community 6`, `Community 7`, `Community 10`?**
  _High betweenness centrality (0.159) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `TriagePreprocessor` (e.g. with `DossierRules` and `TestDossierParser`) actually correct?**
  _`TriagePreprocessor` has 20 INFERRED edges - model-reasoned connections that need verification._
- **Are the 4 inferred relationships involving `TestDossierParser` (e.g. with `DossierRules` and `TriagePreprocessor`) actually correct?**
  _`TestDossierParser` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Are the 14 inferred relationships involving `TriageModelTrainer` (e.g. with `DossierRules` and `TestDossierParser`) actually correct?**
  _`TriageModelTrainer` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Are the 8 inferred relationships involving `TriageReportGenerator` (e.g. with `DossierRules` and `TestDossierParser`) actually correct?**
  _`TriageReportGenerator` has 8 INFERRED edges - model-reasoned connections that need verification._