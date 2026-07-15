#!/usr/bin/env python3
"""
Generate sample adjudication dossier and synthetic case CSV files
for local development and testing of the sklearn triage CLI.

Run: python scripts/generate_fixtures.py
"""

import csv
import random
import os

os.makedirs("fixtures", exist_ok=True)

DOSSIER = """
ADJUDICATION DOSSIER
Dossier Version: 2.1
Classification: Medical Triage Decision Support

================================================================================
SECTION 1: INTRODUCTION
================================================================================
This adjudication dossier defines the rules, label precedence, feature
normalization protocols, asymmetric error cost structures, and exception
handling criteria for the triage classification system. Rules are deliberately
scattered across sections to require full-document reasoning during extraction.

================================================================================
SECTION 2: LABEL PRECEDENCE AND CLASSIFICATION HIERARCHY
================================================================================
Label precedence: LOW > MEDIUM > HIGH > CRITICAL

Label Definitions:
- LOW:      Non-urgent. Patient stable, no immediate intervention needed.
- MEDIUM:   Semi-urgent. Requires attention within 2 hours.
- HIGH:     Urgent. Requires attention within 30 minutes.
- CRITICAL: Immediate. Life-threatening, requires immediate intervention.

================================================================================
SECTION 3: FEATURE NORMALIZATION RULES
================================================================================
Min-max normalization applied to all numeric features.

Normalize age: [0, 100]
Normalize severity_score: [0, 10]
Normalize vitals_index: [0, 5]
Normalize heart_rate: [30, 200]
Normalize respiratory_rate: [5, 60]
Normalize oxygen_saturation: [70, 100]
Normalize systolic_bp: [60, 200]
Normalize temperature: [34, 42]
Normalize pain_score: [0, 10]
Normalize lab_wbc: [0, 50]

================================================================================
SECTION 4: ASYMMETRIC ERROR COST STRUCTURE
================================================================================
Under-predicting severity (false negatives) carries significantly higher cost
than over-predicting severity (false positives).

False negative cost: 8.0
False positive cost: 1.0

================================================================================
SECTION 5: CLASSIFICATION THRESHOLDS
================================================================================
Critical threshold: 0.75
High threshold: 0.45
Medium threshold: 0.20

================================================================================
SECTION 6: FEATURE WEIGHTS FOR TRIAGE RANKING
================================================================================
Weight severity_score: 2.5
Weight vitals_index: 1.8
Weight pain_score: 1.5
Weight oxygen_saturation: 1.4
Weight heart_rate: 1.2
Weight respiratory_rate: 1.1
Weight age: 0.5

================================================================================
SECTION 7: FEATURE EXCLUSIONS
================================================================================
Exclude features: case_notes, timestamp, case_id, admission_source

================================================================================
SECTION 8: EXCEPTION HANDLING
================================================================================
Exception label: CRITICAL

Exception: septic_shock
Exception: cardiac_arrest
Exception: respiratory_failure
Exception: anaphylaxis

================================================================================
SECTION 9: VALIDATION AND QUALITY CRITERIA
================================================================================
Minimum weighted F1: 0.65
Minimum accuracy: 60%
Maximum acceptable total cost: 500.0
================================================================================
""" + "\n" * 200

with open("fixtures/dossier.txt", "w") as f:
    f.write(DOSSIER)
print(f"Dossier written ({len(DOSSIER):,} chars)")

LABELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
WEIGHTS = [0.35, 0.30, 0.20, 0.15]
rng = random.Random(42)


def make_case(label, seed):
    r = random.Random(seed)
    base = {"LOW": 0.2, "MEDIUM": 0.45, "HIGH": 0.70, "CRITICAL": 0.90}[label]
    return {
        "age":                  round(20 + r.random() * 70, 1),
        "severity_score":       round(max(0, min(10, base * 10 + r.gauss(0, 0.8))), 2),
        "vitals_index":         round(max(0, min(5,  base * 5  + r.gauss(0, 0.4))), 2),
        "heart_rate":           round(max(30, 60 + base * 80 + r.gauss(0, 8)), 1),
        "respiratory_rate":     round(max(5,  12 + base * 25 + r.gauss(0, 3)), 1),
        "oxygen_saturation":    round(max(70, 99 - base * 25 + r.gauss(0, 2)), 1),
        "systolic_bp":          round(max(60, 120 - base * 40 + r.gauss(0, 10)), 1),
        "temperature":          round(max(34, 37 + base * 2  + r.gauss(0, 0.3)), 1),
        "pain_score":           round(max(0, min(10, base * 10 + r.gauss(0, 1))), 1),
        "lab_wbc":              round(max(0, 5 + base * 20 + r.gauss(0, 2)), 1),
        "case_notes":           f"Patient presents with {label.lower()} acuity",
        "timestamp":            f"2024-01-{15 + r.randint(0,14):02d}T{r.randint(0,23):02d}:00:00",
        "label":                label,
    }


def write_csv(path, records):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Written {len(records)} records -> {path}")


train = [make_case(rng.choices(LABELS, weights=WEIGHTS)[0], i*7+100) for i in range(400)]
test  = [make_case(rng.choices(LABELS, weights=WEIGHTS)[0], i*13+9999) for i in range(100)]

write_csv("fixtures/train.csv", train)
write_csv("fixtures/test.csv",  test)

print("\nRun:")
print("  pip install -r requirements.txt")
print("  python cli.py \\")
print("    --dossier fixtures/dossier.txt \\")
print("    --train   fixtures/train.csv \\")
print("    --test    fixtures/test.csv \\")
print("    --output  results/ \\")
print("    --plot")
