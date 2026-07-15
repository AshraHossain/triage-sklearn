"""
Long Context adjudication dossier parser.
Extracts triage rules from a 50k+ token document using
regex pattern matching across scattered technical sections.
"""

import re
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class DossierRules:
    """Extracted rules from adjudication dossier."""

    # Label precedence (ascending severity)
    label_precedence: List[str] = field(
        default_factory=lambda: ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    )

    # Asymmetric cost matrix: cost[predicted][actual]
    fn_penalty: float = 8.0
    fp_penalty: float = 1.0

    # Normalization
    normalization_method: str = "minmax"
    normalization_params: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    # Thresholds for triage decision
    critical_threshold: float = 0.75
    high_threshold: float = 0.45
    medium_threshold: float = 0.20

    # Feature weights for ranking
    feature_weights: Dict[str, float] = field(default_factory=dict)

    # Exclusions
    excluded_features: List[str] = field(default_factory=list)

    # Exception handling
    exception_patterns: List[str] = field(default_factory=list)
    exception_label: str = "CRITICAL"

    # Validation criteria
    min_weighted_f1: float = 0.65
    min_accuracy: float = 0.60

    # Metadata
    dossier_version: str = "unknown"
    rules_extracted: int = 0

    def get_cost_matrix(self) -> list:
        """
        Build asymmetric cost matrix as nested list.
        cost[i][j] = cost of predicting class i when true class is j.
        Under-predicting severity costs fn_penalty * delta,
        over-predicting costs fp_penalty * delta.
        """
        n = len(self.label_precedence)
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    matrix[i][j] = 0.0
                elif j > i:  # under-prediction (FN)
                    matrix[i][j] = self.fn_penalty * (j - i)
                else:  # over-prediction (FP)
                    matrix[i][j] = self.fp_penalty * (i - j)
        return matrix

    def to_dict(self) -> dict:
        return {
            "dossier_version": self.dossier_version,
            "label_precedence": self.label_precedence,
            "normalization_method": self.normalization_method,
            "normalization_params": {k: list(v) for k, v in self.normalization_params.items()},
            "fn_penalty": self.fn_penalty,
            "fp_penalty": self.fp_penalty,
            "critical_threshold": self.critical_threshold,
            "high_threshold": self.high_threshold,
            "medium_threshold": self.medium_threshold,
            "feature_weights": self.feature_weights,
            "excluded_features": self.excluded_features,
            "exception_patterns": self.exception_patterns,
            "exception_label": self.exception_label,
            "min_weighted_f1": self.min_weighted_f1,
            "min_accuracy": self.min_accuracy,
            "rules_extracted": self.rules_extracted,
        }


def parse_dossier(text: str) -> DossierRules:
    """
    Extract triage rules from 50k-token adjudication dossier.
    Rules are scattered across sections; full-document reasoning required.
    """
    rules = DossierRules()
    extracted = 0

    # --- Version ---
    m = re.search(r"(?:dossier|adjudication)\s+version[:\s]+([\d.]+)", text, re.I)
    if m:
        rules.dossier_version = m.group(1)
        extracted += 1

    # --- Label precedence ---
    m = re.search(r"label\s+precedence:\s*([A-Z,\s>→|]+)", text, re.I)
    if m:
        raw = m.group(1)
        labels = [p.strip().upper() for p in re.split(r"[,>→|\s]+", raw)
                  if p.strip() and re.match(r"^[A-Z_]+$", p.strip())]
        if len(labels) >= 2:
            rules.label_precedence = labels
            extracted += 1
            logger.info(f"Label precedence: {labels}")

    # --- Normalization method ---
    if re.search(r"z[-_]?score\s+normali[sz]ation", text, re.I):
        rules.normalization_method = "zscore"
        extracted += 1
    elif re.search(r"min[-_]?max\s+normali[sz]ation", text, re.I):
        rules.normalization_method = "minmax"
        extracted += 1

    # --- Normalization params ---
    for m in re.finditer(
        r"(?:normalize|scale)\s+(\w+)[:\s]+\[?([\d.\-]+)[,\s]+([\d.\-]+)\]?", text, re.I
    ):
        feat = m.group(1).lower()
        p1, p2 = float(m.group(2)), float(m.group(3))
        rules.normalization_params[feat] = (p1, p2)
        extracted += 1
    logger.info(f"Normalization params extracted: {len(rules.normalization_params)}")

    # --- Cost penalties ---
    m = re.search(r"false\s+negative\s+cost[:\s]+([\d.]+)", text, re.I)
    if m:
        rules.fn_penalty = float(m.group(1))
        extracted += 1

    m = re.search(r"false\s+positive\s+cost[:\s]+([\d.]+)", text, re.I)
    if m:
        rules.fp_penalty = float(m.group(1))
        extracted += 1

    # --- Thresholds ---
    m = re.search(r"critical\s+threshold[:\s]+([\d.]+)", text, re.I)
    if m:
        rules.critical_threshold = float(m.group(1))
        extracted += 1

    m = re.search(r"high\s+threshold[:\s]+([\d.]+)", text, re.I)
    if m:
        rules.high_threshold = float(m.group(1))
        extracted += 1

    m = re.search(r"medium\s+threshold[:\s]+([\d.]+)", text, re.I)
    if m:
        rules.medium_threshold = float(m.group(1))
        extracted += 1

    # --- Feature weights ---
    for m in re.finditer(r"weight\s+(\w+)[:\s]+([\d.]+)", text, re.I):
        rules.feature_weights[m.group(1).lower()] = float(m.group(2))
        extracted += 1
    logger.info(f"Feature weights extracted: {len(rules.feature_weights)}")

    # --- Excluded features ---
    m = re.search(r"exclude\s+features?[:\s]+([^\n.;]+)", text, re.I)
    if m:
        raw = m.group(1)
        rules.excluded_features = [
            f.strip().lower() for f in re.split(r"[,;\s]+", raw) if f.strip()
        ]
        extracted += 1

    # --- Exception patterns ---
    for m in re.finditer(r"^exception[:\s]+([^\n]+)", text, re.I | re.MULTILINE):
        pat = m.group(1).strip()
        if pat and not pat.lower().startswith("label"):
            rules.exception_patterns.append(pat.lower())
            extracted += 1

    m = re.search(r"exception\s+label[:\s]+([A-Z_]+)", text, re.I)
    if m:
        rules.exception_label = m.group(1).upper()

    # --- Validation criteria ---
    m = re.search(r"minimum\s+weighted\s+f1[:\s]+([\d.]+)", text, re.I)
    if m:
        rules.min_weighted_f1 = float(m.group(1))
        extracted += 1

    m = re.search(r"minimum\s+accuracy[:\s]+([\d.]+)", text, re.I)
    if m:
        val = float(m.group(1))
        rules.min_accuracy = val / 100.0 if val > 1.0 else val
        extracted += 1

    rules.rules_extracted = extracted
    logger.info(f"Dossier parsing complete. Rules extracted: {extracted}")
    return rules
