"""
Triage report generator.
Scores and ranks held-out cases by predicted severity and confidence.
Applies dossier-defined feature weights and thresholds.
"""

import numpy as np
import pandas as pd
import csv
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime

from features.dossier_parser import DossierRules

logger = logging.getLogger(__name__)


@dataclass
class CaseScore:
    """Scored and ranked triage case."""
    case_id: str
    case_index: int
    predicted_label: str
    predicted_label_index: int
    confidence_score: float
    triage_priority: float
    triage_decision: str
    class_probabilities: Dict[str, float] = field(default_factory=dict)
    true_label: Optional[str] = None
    is_exception: bool = False

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "predicted_label": self.predicted_label,
            "triage_decision": self.triage_decision,
            "triage_priority": round(self.triage_priority, 4),
            "confidence_score": round(self.confidence_score, 4),
            "class_probabilities": {k: round(v, 4) for k, v in self.class_probabilities.items()},
            "true_label": self.true_label,
            "is_exception": self.is_exception,
        }


class TriageReportGenerator:
    """Generate ranked triage reports from model predictions."""

    def __init__(self, rules: DossierRules, model, feature_names: List[str]):
        self.rules = rules
        self.model = model
        self.feature_names = feature_names

    def score(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        df_original: Optional[pd.DataFrame] = None,
    ) -> List[CaseScore]:
        """Score all cases and return ranked list."""
        predictions = self.model.predict(X)

        try:
            probas = self.model.predict_proba(X)
        except Exception:
            n = len(self.rules.label_precedence)
            probas = np.eye(n)[predictions]

        scores = []
        for i in range(len(X)):
            pred_idx = int(predictions[i])
            pred_label = self.rules.label_precedence[
                min(pred_idx, len(self.rules.label_precedence) - 1)
            ]

            # Confidence = probability of predicted class
            confidence = float(probas[i][pred_idx]) if pred_idx < len(probas[i]) else 0.5

            # Triage priority: severity weight + confidence boost
            severity_weight = pred_idx / max(len(self.rules.label_precedence) - 1, 1)
            triage_priority = 0.65 * severity_weight + 0.35 * confidence

            # Apply dossier feature weights
            if self.rules.feature_weights and i < len(X):
                boost = 0.0
                for j, fname in enumerate(self.feature_names):
                    fname_lower = fname.lower()
                    if fname_lower in self.rules.feature_weights:
                        w = self.rules.feature_weights[fname_lower]
                        boost += w * float(X[i][j]) / 10.0
                triage_priority = min(1.0, triage_priority + 0.05 * boost)

            # Triage decision
            if triage_priority >= self.rules.critical_threshold:
                decision = "IMMEDIATE"
            elif triage_priority >= self.rules.high_threshold:
                decision = "URGENT"
            elif triage_priority >= self.rules.medium_threshold:
                decision = "SEMI-URGENT"
            else:
                decision = "NON-URGENT"

            # Class probabilities
            class_probs = {}
            for j, label in enumerate(self.rules.label_precedence):
                class_probs[label] = float(probas[i][j]) if j < len(probas[i]) else 0.0

            # True label
            true_label = None
            if y is not None:
                true_idx = int(y[i])
                true_label = self.rules.label_precedence[
                    min(true_idx, len(self.rules.label_precedence) - 1)
                ]

            # Case ID
            if df_original is not None and "case_id" in df_original.columns:
                case_id = str(df_original.iloc[i]["case_id"])
            else:
                case_id = f"CASE-{i+1:04d}"

            scores.append(CaseScore(
                case_id=case_id,
                case_index=i,
                predicted_label=pred_label,
                predicted_label_index=pred_idx,
                confidence_score=confidence,
                triage_priority=triage_priority,
                triage_decision=decision,
                class_probabilities=class_probs,
                true_label=true_label,
            ))

        # Sort by priority descending
        scores.sort(key=lambda s: s.triage_priority, reverse=True)
        logger.info(f"Scored and ranked {len(scores)} cases")
        return scores

    def write_json(self, scores: List[CaseScore], metrics: Dict, output_path: str) -> None:
        """Write full triage report as JSON."""
        # Summary
        from collections import Counter
        label_counts = Counter(s.predicted_label for s in scores)
        decision_counts = Counter(s.triage_decision for s in scores)

        report = {
            "report_timestamp": datetime.now().isoformat(),
            "total_cases": len(scores),
            "label_precedence": self.rules.label_precedence,
            "dossier_version": self.rules.dossier_version,
            "rules_extracted": self.rules.rules_extracted,
            "model_metrics": metrics,
            "label_distribution": dict(label_counts),
            "decision_distribution": dict(decision_counts),
            "ranked_cases": [
                {"rank": i + 1, **s.to_dict()}
                for i, s in enumerate(scores)
            ],
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Triage report written to {output_path}")

    def write_csv(self, scores: List[CaseScore], output_path: str) -> None:
        """Write summary CSV."""
        fieldnames = [
            "rank", "case_id", "predicted_label", "true_label",
            "triage_decision", "triage_priority", "confidence_score",
        ]
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank, s in enumerate(scores, 1):
                writer.writerow({
                    "rank": rank,
                    "case_id": s.case_id,
                    "predicted_label": s.predicted_label,
                    "true_label": s.true_label or "",
                    "triage_decision": s.triage_decision,
                    "triage_priority": round(s.triage_priority, 4),
                    "confidence_score": round(s.confidence_score, 4),
                })
        logger.info(f"Summary CSV written to {output_path}")

    def plot_diagnostics(self, scores: List[CaseScore], output_dir: str) -> None:
        """Generate diagnostic plots."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns
            from pathlib import Path

            Path(output_dir).mkdir(parents=True, exist_ok=True)

            # Priority distribution by label
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle("Triage Model Diagnostics", fontsize=13, fontweight="bold")

            # 1. Priority histogram by predicted label
            colors = {"LOW": "#2c7bb6", "MEDIUM": "#fdae61", "HIGH": "#d7191c", "CRITICAL": "#7b0000"}
            for label in self.rules.label_precedence:
                prios = [s.triage_priority for s in scores if s.predicted_label == label]
                if prios:
                    axes[0].hist(prios, bins=20, alpha=0.6,
                                label=label, color=colors.get(label, "gray"))
            axes[0].set_xlabel("Triage Priority Score")
            axes[0].set_ylabel("Count")
            axes[0].set_title("Priority Distribution by Label")
            axes[0].legend(fontsize=8)
            axes[0].grid(True, alpha=0.3)

            # 2. Label distribution pie
            from collections import Counter
            label_counts = Counter(s.predicted_label for s in scores)
            pie_labels = [k for k in self.rules.label_precedence if k in label_counts]
            pie_values = [label_counts[k] for k in pie_labels]
            pie_colors = [colors.get(k, "gray") for k in pie_labels]
            axes[1].pie(pie_values, labels=pie_labels, colors=pie_colors,
                       autopct="%1.0f%%", startangle=90)
            axes[1].set_title("Label Distribution")

            # 3. Decision distribution bar
            decision_counts = Counter(s.triage_decision for s in scores)
            decision_order = ["IMMEDIATE", "URGENT", "SEMI-URGENT", "NON-URGENT"]
            dec_colors = ["#7b0000", "#d7191c", "#fdae61", "#2c7bb6"]
            bars = [decision_counts.get(d, 0) for d in decision_order]
            axes[2].bar(decision_order, bars, color=dec_colors, alpha=0.8)
            axes[2].set_xlabel("Triage Decision")
            axes[2].set_ylabel("Count")
            axes[2].set_title("Triage Decision Distribution")
            axes[2].tick_params(axis="x", rotation=15)
            axes[2].grid(True, alpha=0.3)

            plt.tight_layout()
            fig.savefig(f"{output_dir}/triage_diagnostics.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Diagnostics plot saved to {output_dir}/triage_diagnostics.png")

        except ImportError:
            logger.warning("matplotlib/seaborn not available — skipping plots")
