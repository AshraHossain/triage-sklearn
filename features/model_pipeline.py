"""
Cost-sensitive triage model pipeline using scikit-learn.
Implements: feature preprocessing, cost-sensitive classification,
cross-validation, calibration, and evaluation metrics.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple, Any

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score, roc_auc_score
)
from sklearn.utils.class_weight import compute_sample_weight

from features.dossier_parser import DossierRules

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Feature preprocessor
# ------------------------------------------------------------------

class TriagePreprocessor:
    """
    Applies dossier-defined normalization and exclusion rules.
    """

    def __init__(self, rules: DossierRules):
        self.rules = rules
        self.scaler = None
        self.feature_names: List[str] = []
        self.label_encoder = LabelEncoder()

    def fit_transform(
        self,
        df: pd.DataFrame,
        label_col: str = "label",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit preprocessor on training data and transform.
        Returns (X, y) arrays.
        """
        df = df.copy()

        # Apply exception overrides
        if self.rules.exception_patterns:
            str_df = df.astype(str).apply(lambda col: col.str.lower())
            for pattern in self.rules.exception_patterns:
                mask = str_df.apply(
                    lambda row: row.str.contains(pattern, regex=False).any(), axis=1
                )
                if mask.any():
                    df.loc[mask, label_col] = self.rules.exception_label
                    logger.info(f"Exception '{pattern}' applied to {mask.sum()} cases")

        # Extract labels
        y_raw = df[label_col].str.upper().values
        y = self._encode_labels(y_raw, fit=True)

        # Drop excluded + label columns
        exclude = set(self.rules.excluded_features) | {label_col}
        feature_cols = [c for c in df.columns if c.lower() not in exclude]
        self.feature_names = feature_cols

        X = df[feature_cols].copy()

        # Apply dossier normalization params where available
        X = self._apply_dossier_params(X)

        # Fit scaler on remaining
        X_arr = X.values.astype(np.float64)
        if self.rules.normalization_method == "zscore":
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler()

        X_arr = self.scaler.fit_transform(X_arr)
        logger.info(f"Preprocessed: {X_arr.shape[0]} samples, {X_arr.shape[1]} features")
        return X_arr, y

    def transform(
        self,
        df: pd.DataFrame,
        label_col: Optional[str] = "label",
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform new data using fitted preprocessor."""
        df = df.copy()

        y = None
        if label_col and label_col in df.columns:
            y_raw = df[label_col].str.upper().values
            y = self._encode_labels(y_raw, fit=False)

        exclude = set(self.rules.excluded_features)
        if label_col:
            exclude.add(label_col)
        feature_cols = [c for c in self.feature_names if c in df.columns]

        X = df[feature_cols].copy()
        X = self._apply_dossier_params(X)
        X_arr = X.values.astype(np.float64)
        X_arr = self.scaler.transform(X_arr)
        return X_arr, y

    def _encode_labels(self, y_raw: np.ndarray, fit: bool) -> np.ndarray:
        """Encode labels using dossier-defined precedence order."""
        label_map = {label: i for i, label in enumerate(self.rules.label_precedence)}
        encoded = np.array([label_map.get(l, 0) for l in y_raw])
        return encoded

    def _apply_dossier_params(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply dossier-defined min/max normalization to known features."""
        for col in X.columns:
            col_lower = col.lower()
            if col_lower in self.rules.normalization_params:
                p1, p2 = self.rules.normalization_params[col_lower]
                if self.rules.normalization_method == "minmax":
                    rng = p2 - p1
                    if rng > 0:
                        X[col] = (X[col] - p1) / rng
                elif self.rules.normalization_method == "zscore":
                    mean, std = p1, p2
                    if std > 0:
                        X[col] = (X[col] - mean) / std
        return X


# ------------------------------------------------------------------
# Cost-sensitive sample weight computation
# ------------------------------------------------------------------

def compute_cost_weights(
    y: np.ndarray,
    rules: DossierRules,
) -> np.ndarray:
    """
    Compute per-sample weights from dossier cost matrix.
    Higher-severity classes get higher weights to penalize misclassification.
    This implements cost-sensitive learning via sample reweighting.
    """
    n_classes = len(rules.label_precedence)
    cost_matrix = np.array(rules.get_cost_matrix())

    # Per-class weight = mean cost of misclassifying that class
    class_weights = np.zeros(n_classes)
    for i in range(n_classes):
        # Average cost of predicting i incorrectly
        costs = [cost_matrix[j][i] for j in range(n_classes) if j != i]
        class_weights[i] = np.mean(costs) if costs else 1.0

    # Normalize
    class_weights = class_weights / class_weights.sum() * n_classes

    sample_weights = np.array([class_weights[yi] for yi in y])
    logger.info(f"Class weights: {dict(zip(rules.label_precedence, class_weights.round(3)))}")
    return sample_weights


# ------------------------------------------------------------------
# Model trainer
# ------------------------------------------------------------------

class TriageModelTrainer:
    """
    Trains and evaluates cost-sensitive triage classifiers.
    """

    def __init__(self, rules: DossierRules):
        self.rules = rules
        self.best_model = None
        self.best_model_name = None
        self.preprocessor = TriagePreprocessor(rules)

    def _get_candidates(self) -> Dict[str, Any]:
        return {
            "RandomForest": RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            "GradientBoosting": GradientBoostingClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
            ),
            "LogisticRegression": LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
            "NaiveBayes": GaussianNB(),
        }

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str = "RandomForest",
    ):
        """Train a single model with cost-sensitive sample weights."""
        candidates = self._get_candidates()
        if model_name not in candidates:
            raise ValueError(f"Unknown model: {model_name}. Choose from {list(candidates)}")

        model = candidates[model_name]
        sample_weights = compute_cost_weights(y, self.rules)

        logger.info(f"Training {model_name} on {X.shape[0]} samples...")

        try:
            model.fit(X, y, sample_weight=sample_weights)
        except TypeError:
            # Some models don't support sample_weight
            model.fit(X, y)

        # Calibrate probabilities
        calibrated = CalibratedClassifierCV(model, method="sigmoid", cv="prefit")
        try:
            calibrated.fit(X, y, sample_weight=sample_weights)
            self.best_model = calibrated
        except Exception:
            self.best_model = model

        self.best_model_name = model_name
        logger.info(f"Training complete: {model_name}")
        return self.best_model

    def train_best(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5,
    ):
        """
        Train all candidate models and select best by cost-weighted F1.
        Returns best model.
        """
        candidates = self._get_candidates()
        sample_weights = compute_cost_weights(y, self.rules)
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        best_score = -1.0
        best_name = None

        for name, model in candidates.items():
            try:
                fold_scores = []
                for train_idx, val_idx in cv.split(X, y):
                    m = clone(model)
                    sw = sample_weights[train_idx] if name != "NaiveBayes" else None
                    try:
                        m.fit(X[train_idx], y[train_idx], sample_weight=sw)
                    except TypeError:
                        m.fit(X[train_idx], y[train_idx])
                    fold_scores.append(
                        f1_score(y[val_idx], m.predict(X[val_idx]),
                                 average="weighted", zero_division=0)
                    )
                mean_score = float(np.mean(fold_scores))
                logger.info(f"{name} CV weighted-F1: {mean_score:.4f}")
                if mean_score > best_score:
                    best_score = mean_score
                    best_name = name
            except Exception as e:
                logger.warning(f"CV failed for {name}: {e}")

        logger.info(f"Best model: {best_name} (F1={best_score:.4f})")
        return self.train(X, y, model_name=best_name or "RandomForest")

    def cross_validate_model(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5,
    ) -> Dict[str, Any]:
        """Full cross-validation with multiple metrics."""
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        )
        sample_weights = compute_cost_weights(y, self.rules)
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        f1w, acc, f1m = [], [], []
        for train_idx, val_idx in cv.split(X, y):
            m = clone(model)
            sw = sample_weights[train_idx]
            try:
                m.fit(X[train_idx], y[train_idx], sample_weight=sw)
            except TypeError:
                m.fit(X[train_idx], y[train_idx])
            y_pred = m.predict(X[val_idx])
            f1w.append(f1_score(y[val_idx], y_pred, average="weighted", zero_division=0))
            acc.append(accuracy_score(y[val_idx], y_pred))
            f1m.append(f1_score(y[val_idx], y_pred, average="macro", zero_division=0))

        return {
            "cv_folds": cv_folds,
            "f1_weighted_mean": round(float(np.mean(f1w)), 4),
            "f1_weighted_std": round(float(np.std(f1w)), 4),
            "accuracy_mean": round(float(np.mean(acc)), 4),
            "accuracy_std": round(float(np.std(acc)), 4),
            "f1_macro_mean": round(float(np.mean(f1m)), 4),
        }

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Dict[str, Any]:
        """Evaluate trained model. Returns comprehensive metrics dict."""
        if self.best_model is None:
            raise RuntimeError("No trained model")

        y_pred = self.best_model.predict(X)
        try:
            y_proba = self.best_model.predict_proba(X)
        except Exception:
            y_proba = None

        labels = self.rules.label_precedence
        report = classification_report(y, y_pred,
                                        target_names=labels[:len(set(y))],
                                        output_dict=True,
                                        zero_division=0)
        cm = confusion_matrix(y, y_pred).tolist()

        # Total cost
        cost_matrix = np.array(self.rules.get_cost_matrix())
        total_cost = 0.0
        for true, pred in zip(y, y_pred):
            if true < len(cost_matrix) and pred < len(cost_matrix[0]):
                total_cost += cost_matrix[pred][true]

        metrics = {
            "model_name": self.best_model_name,
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "f1_weighted": round(float(f1_score(y, y_pred, average="weighted", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y, y_pred, average="macro", zero_division=0)), 4),
            "total_cost": round(total_cost, 2),
            "confusion_matrix": cm,
            "classification_report": report,
            "n_samples": len(y),
        }

        # Feature importances
        try:
            base = self.best_model.estimator if hasattr(self.best_model, "estimator") else self.best_model
            if hasattr(base, "feature_importances_"):
                fi = base.feature_importances_
                metrics["feature_importances"] = {
                    name: round(float(imp), 6)
                    for name, imp in sorted(
                        zip(self.preprocessor.feature_names, fi),
                        key=lambda x: -x[1]
                    )[:15]
                }
        except Exception:
            pass

        return metrics
