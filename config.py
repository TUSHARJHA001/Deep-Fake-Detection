"""
config.py — Central Configuration File
=======================================

WHY THIS FILE EXISTS:
    Instead of scattering "magic numbers" across multiple files, every
    setting lives here. Change a value once — it applies everywhere.

HOW IT WORKS:
    Other files import constants from here:
        from config import IMAGE_SIZE, FAKE_THRESHOLD, ...

    os.getenv() lets you override MODEL_PATH via an environment variable,
    useful when the model is stored in a different location per machine.
"""
# ── Model ─────────────────────────────────────────────────────────────────────

# Path to the trained CNN weights file.
# Override by setting the DEEPFAKE_MODEL_PATH environment variable:
#   Windows : set DEEPFAKE_MODEL_PATH=C:\path\to\cnn_model.h5
#   Mac/Linux: export DEEPFAKE_MODEL_PATH=/path/to/cnn_model.h5
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "cnn_model.h5")

# ── Preprocessing ─────────────────────────────────────────────────────────────

# The CNN was trained on 128×128 images — every input must match exactly.
# Format: (width, height)  — passed directly to cv2.resize().
IMAGE_SIZE = (128, 128)


# ── Classification thresholds ─────────────────────────────────────────────────

# The CNN's sigmoid output convention used in this project:
#   output ≤ 0.5  →  FAKE   (closer to 0 = more confident it's fake)
#   output  > 0.5 →  REAL   (closer to 1 = more confident it's real)
FAKE_THRESHOLD = 0.5

# Severity for FAKE predictions (based on confidence %):
#   confidence > 80%  → "High"    (very sure it's fake)
#   confidence ≤ 80%  → "Medium"
FAKE_HIGH_SEVERITY_THRESHOLD = 80.0

# Severity for REAL predictions (based on confidence %):
#   confidence > 60%  → "Moderate"
#   confidence ≤ 60%  → "Low"
REAL_MODERATE_THRESHOLD = 60.0


# ── UI labels ─────────────────────────────────────────────────────────────────

APP_TITLE = "Deepfake Image Detector"
APP_ICON  = "🕵️"

# Only these file types are accepted in the upload widget.
SUPPORTED_FORMATS = ["jpg", "jpeg", "png"]