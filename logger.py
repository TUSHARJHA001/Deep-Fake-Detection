"""
logger.py — Prediction Data Logger
====================================

WHAT THIS FILE DOES:
    Saves every prediction result to a CSV file (predictions_log.csv).
    This lets the Metrics page calculate accuracy, draw confusion matrices, etc.

WHY CSV?
    Simple, human-readable, no database setup required.
    Open in Excel, Google Sheets, or load with pandas — zero friction.

COLUMNS SAVED:
    timestamp       : when the image was analysed (e.g. 2024-05-01 14:32:00)
    image_name      : filename uploaded by the user (e.g. "photo.jpg")
    predicted_label : what the model said — "Real" or "Fake"
    confidence      : model confidence as a percentage (e.g. 87.3)
    actual_label    : what the user confirmed — "Real", "Fake", or blank
"""

import csv
import os
from datetime import datetime

# CSV file location — same folder as the app scripts.
# Change this path if you want logs stored elsewhere.
LOG_FILE = "predictions_log.csv"

# Column names — must match the order used in writerow() below.
COLUMNS = ["timestamp", "image_name", "predicted_label", "confidence", "actual_label"]


def log_prediction(
    image_name: str,
    predicted_label: str,
    confidence: float,
    actual_label=None,
) -> None:
    """
    Append one prediction result to the CSV log.

    Args:
        image_name      : filename of the uploaded image (e.g. "face.jpg")
        predicted_label : "Real" or "Fake"
        confidence      : confidence percentage (e.g. 87.3)
        actual_label    : "Real", "Fake", or None if the user didn't select one

    HOW IT WORKS:
        - 'a' (append) mode adds rows without overwriting existing data.
        - The header row is written only when the file doesn't exist yet.
    """
    file_exists = os.path.exists(LOG_FILE)

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "timestamp"      : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_name"     : image_name,
            "predicted_label": predicted_label,
            "confidence"     : round(confidence, 2),
            "actual_label"   : actual_label if actual_label else "",
        })


def load_log():
    """
    Load the prediction log into a pandas DataFrame.

    Returns:
        pd.DataFrame — all saved predictions.
                       Returns an empty DataFrame (with correct columns) if the
                       log file doesn't exist yet, so callers never receive None.
    """
    import pandas as pd

    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=COLUMNS)

    return pd.read_csv(LOG_FILE)