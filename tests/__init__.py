"""
Tests for cost-sensitive triage pipeline (scikit-learn version).
"""

import numpy as np
import pandas as pd
import pytest
import random

from features.dossier_parser import parse_dossier, DossierRules
from features.model_pipeline import (
    TriagePreprocessor, TriageModelTrainer, compute_cost_weights
)
from features.report_generator import TriageReportGenerator


# ----------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------

SAMPLE_DOSSIER = """
Adjudication Dossier Version: 2.1

Section 2: Label Precedence
Label precedence: LOW > MEDIUM > HIGH > CRITICAL

Section 3: Normalization
Min-max normalization applied to all numeric features.
Normalize age: [0, 100]
Normalize severity_score: [0, 10]
Normalize vitals_index: [0, 5]

Section 4: Cost Matrix
False negative cost: 8.0
False positive cost: 1.0

Section 5: Thresholds
Critical threshold: 0.75
High threshold: 0.45
Medium threshold: 0.20

Section 6: Feature Weights
Weight severity_score: 2.5
Weight vitals_index: 1.8
Weight age: 0.5

Section 7: Exclusions
Exclude features: case_notes, timestamp

Section 8: Exceptions
Exception label: CRITICAL
Exception: septic_shock
Exception: cardiac_arrest

Section 9: Validation
Minimum weighted F1: 0.65
Minimum accuracy: 60%
"""


def make_df(n=100, seed=42):
    rng = random.Random(seed)
    np.random.seed(seed)
    labels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    severity_map = {"LOW": 0.2, "MEDIUM": 0.45, "HIGH": 0.70, "CRITICAL": 0.90}
    rows = []
    for i in range(n):
        label = labels[i % 4]
        base = severity_map[label]
        rows.append({
            "age": round(20 + rng.random() * 70, 1),
            "severity_score": round(base * 10 + rng.gauss(0, 0.5), 2),
            "vitals_index": round(base * 5 + rng.gauss(0, 0.3), 2),
            "heart_rate": round(60 + base * 60 + rng.gauss(0, 5), 1),
            "case_notes": f"notes_{i}",
            "timestamp": "2024-01-01",
            "label": label,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def rules():
    return parse_dossier(SAMPLE_DOSSIER)


@pytest.fixture
def train_df():
    return make_df(n=120, seed=42)


@pytest.fixture
def test_df():
    return make_df(n=40, seed=99)


# ----------------------------------------------------------------
# Milestone 1: Dossier parsing
# ----------------------------------------------------------------

class TestDossierParser:

    def test_parses_version(self, rules):
        assert rules.dossier_version == "2.1"

    def test_parses_label_precedence(self, rules):
        assert rules.label_precedence == ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    def test_parses_normalization_method(self, rules):
        assert rules.normalization_method == "minmax"

    def test_parses_normalization_params(self, rules):
        assert "age" in rules.normalization_params
        assert rules.normalization_params["age"] == (0.0, 100.0)

    def test_parses_fn_penalty(self, rules):
        assert rules.fn_penalty == pytest.approx(8.0)

    def test_parses_fp_penalty(self, rules):
        assert rules.fp_penalty == pytest.approx(1.0)

    def test_parses_critical_threshold(self, rules):
        assert rules.critical_threshold == pytest.approx(0.75)

    def test_parses_high_threshold(self, rules):
        assert rules.high_threshold == pytest.approx(0.45)

    def test_parses_medium_threshold(self, rules):
        assert rules.medium_threshold == pytest.approx(0.20)

    def test_parses_feature_weights(self, rules):
        assert "severity_score" in rules.feature_weights
        assert rules.feature_weights["severity_score"] == pytest.approx(2.5)

    def test_parses_excluded_features(self, rules):
        assert "case_notes" in rules.excluded_features
        assert "timestamp" in rules.excluded_features

    def test_parses_exception_patterns(self, rules):
        assert any("septic" in p for p in rules.exception_patterns)

    def test_parses_exception_label(self, rules):
        assert rules.exception_label == "CRITICAL"

    def test_parses_min_f1(self, rules):
        assert rules.min_weighted_f1 == pytest.approx(0.65)

    def test_defaults_on_empty(self):
        r = parse_dossier("")
        assert isinstance(r, DossierRules)
        assert len(r.label_precedence) >= 2

    def test_rules_extracted_count(self, rules):
        assert rules.rules_extracted >= 8

    def test_cost_matrix_asymmetric(self, rules):
        cm = rules.get_cost_matrix()
        # FN cost: predicting LOW when true is CRITICAL > FP cost
        assert cm[0][3] > cm[3][0]

    def test_cost_matrix_diagonal_zero(self, rules):
        cm = rules.get_cost_matrix()
        for i in range(len(cm)):
            assert cm[i][i] == pytest.approx(0.0)

    def test_to_dict_complete(self, rules):
        d = rules.to_dict()
        required = ["dossier_version", "label_precedence", "normalization_method",
                    "fn_penalty", "fp_penalty", "critical_threshold",
                    "feature_weights", "excluded_features", "rules_extracted"]
        for key in required:
            assert key in d


# ----------------------------------------------------------------
# Milestone 2: Preprocessing and training
# ----------------------------------------------------------------

class TestPreprocessor:

    def test_fit_transform_shape(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, y = prep.fit_transform(train_df)
        assert X.shape[0] == len(train_df)
        assert X.shape[1] > 0

    def test_excludes_features(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, y = prep.fit_transform(train_df)
        assert "case_notes" not in prep.feature_names
        assert "timestamp" not in prep.feature_names

    def test_labels_encoded_correctly(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, y = prep.fit_transform(train_df)
        assert np.all(y >= 0)
        assert np.all(y < len(rules.label_precedence))

    def test_transform_consistent(self, rules, train_df, test_df):
        prep = TriagePreprocessor(rules)
        X_train, y_train = prep.fit_transform(train_df)
        X_test, y_test = prep.transform(test_df)
        assert X_test.shape[1] == X_train.shape[1]

    def test_exception_override(self, rules):
        df = make_df(n=10, seed=1)
        df.loc[0, "case_notes"] = "patient presenting with septic_shock"
        df.loc[0, "label"] = "LOW"
        prep = TriagePreprocessor(rules)
        _, y = prep.fit_transform(df)
        # First case should be CRITICAL (index 3) due to exception
        assert y[0] == rules.label_precedence.index("CRITICAL")

    def test_output_float64(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, _ = prep.fit_transform(train_df)
        assert X.dtype == np.float64


class TestCostWeights:

    def test_output_length(self, rules):
        y = np.array([0, 1, 2, 3, 0, 1])
        weights = compute_cost_weights(y, rules)
        assert len(weights) == len(y)

    def test_critical_higher_weight(self, rules):
        y = np.array([0, 3])  # LOW, CRITICAL
        weights = compute_cost_weights(y, rules)
        assert weights[1] >= weights[0]

    def test_all_positive(self, rules):
        y = np.array([0, 1, 2, 3])
        weights = compute_cost_weights(y, rules)
        assert np.all(weights > 0)


class TestModelTrainer:

    def test_trains_successfully(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, y = prep.fit_transform(train_df)
        trainer = TriageModelTrainer(rules)
        trainer.preprocessor = prep
        model = trainer.train(X, y, model_name="RandomForest")
        assert model is not None

    def test_predicts_valid_labels(self, rules, train_df, test_df):
        prep = TriagePreprocessor(rules)
        X_train, y_train = prep.fit_transform(train_df)
        X_test, _ = prep.transform(test_df)
        trainer = TriageModelTrainer(rules)
        trainer.preprocessor = prep
        model = trainer.train(X_train, y_train)
        preds = model.predict(X_test)
        assert np.all(preds >= 0)
        assert np.all(preds < len(rules.label_precedence))

    def test_cross_validate_returns_metrics(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, y = prep.fit_transform(train_df)
        trainer = TriageModelTrainer(rules)
        trainer.preprocessor = prep
        metrics = trainer.cross_validate_model(X, y, cv_folds=3)
        assert "f1_weighted_mean" in metrics
        assert "accuracy_mean" in metrics
        assert 0.0 <= metrics["f1_weighted_mean"] <= 1.0

    def test_evaluate_returns_metrics(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, y = prep.fit_transform(train_df)
        trainer = TriageModelTrainer(rules)
        trainer.preprocessor = prep
        trainer.train(X, y)
        metrics = trainer.evaluate(X, y)
        required = ["accuracy", "f1_weighted", "total_cost", "confusion_matrix"]
        for key in required:
            assert key in metrics

    def test_total_cost_nonnegative(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, y = prep.fit_transform(train_df)
        trainer = TriageModelTrainer(rules)
        trainer.preprocessor = prep
        trainer.train(X, y)
        metrics = trainer.evaluate(X, y)
        assert metrics["total_cost"] >= 0.0

    def test_different_model_names(self, rules, train_df):
        prep = TriagePreprocessor(rules)
        X, y = prep.fit_transform(train_df)
        for model_name in ["RandomForest", "LogisticRegression", "NaiveBayes"]:
            trainer = TriageModelTrainer(rules)
            trainer.preprocessor = prep
            model = trainer.train(X, y, model_name=model_name)
            assert model is not None


# ----------------------------------------------------------------
# Milestone 3: Triage report
# ----------------------------------------------------------------

class TestTriageReport:

    def _get_scored(self, rules, train_df, test_df):
        prep = TriagePreprocessor(rules)
        X_train, y_train = prep.fit_transform(train_df)
        X_test, y_test = prep.transform(test_df)
        trainer = TriageModelTrainer(rules)
        trainer.preprocessor = prep
        model = trainer.train(X_train, y_train)
        reporter = TriageReportGenerator(rules, model, prep.feature_names)
        return reporter.score(X_test, y_test, df_original=test_df), reporter

    def test_scores_all_cases(self, rules, train_df, test_df):
        scores, _ = self._get_scored(rules, train_df, test_df)
        assert len(scores) == len(test_df)

    def test_sorted_by_priority_descending(self, rules, train_df, test_df):
        scores, _ = self._get_scored(rules, train_df, test_df)
        for i in range(1, len(scores)):
            assert scores[i-1].triage_priority >= scores[i].triage_priority

    def test_priority_between_0_and_1(self, rules, train_df, test_df):
        scores, _ = self._get_scored(rules, train_df, test_df)
        for s in scores:
            assert 0.0 <= s.triage_priority <= 1.0

    def test_valid_triage_decisions(self, rules, train_df, test_df):
        scores, _ = self._get_scored(rules, train_df, test_df)
        valid = {"IMMEDIATE", "URGENT", "SEMI-URGENT", "NON-URGENT"}
        for s in scores:
            assert s.triage_decision in valid

    def test_class_probabilities_sum_to_one(self, rules, train_df, test_df):
        scores, _ = self._get_scored(rules, train_df, test_df)
        for s in scores:
            total = sum(s.class_probabilities.values())
            assert abs(total - 1.0) < 0.01

    def test_to_dict_schema(self, rules, train_df, test_df):
        scores, _ = self._get_scored(rules, train_df, test_df)
        d = scores[0].to_dict()
        for key in ["case_id", "predicted_label", "triage_decision",
                    "triage_priority", "confidence_score", "class_probabilities"]:
            assert key in d

    def test_write_json(self, rules, train_df, test_df, tmp_path):
        scores, reporter = self._get_scored(rules, train_df, test_df)
        metrics = {"accuracy": 0.8, "f1_weighted": 0.78}
        out = str(tmp_path / "report.json")
        reporter.write_json(scores, metrics, out)
        import json
        with open(out) as f:
            data = json.load(f)
        assert "ranked_cases" in data
        assert len(data["ranked_cases"]) == len(scores)
        assert "label_distribution" in data

    def test_write_csv(self, rules, train_df, test_df, tmp_path):
        scores, reporter = self._get_scored(rules, train_df, test_df)
        out = str(tmp_path / "report.csv")
        reporter.write_csv(scores, out)
        df = pd.read_csv(out)
        assert "rank" in df.columns
        assert "predicted_label" in df.columns
        assert len(df) == len(scores)
