"""
utils.py — Preprocessing and Prediction Logic
==============================================

FIXES APPLIED:
    1. MTCNN is now LAZY-LOADED — the `detector = MTCNN()` line that previously
       ran at module import time (blocking Streamlit startup) has been moved
       inside detect_and_crop_face(). It is initialised only on the first
       prediction call, and cached in `_detector` for all subsequent calls.

    2. Confidence calculation for REAL predictions is fixed:
       - FAKE: confidence = (1.0 - sigmoid) * 100  ✓ (unchanged)
       - REAL: confidence = sigmoid * 100           ✓ (was wrongly using 1 - sigmoid)

WHY THIS FILE EXISTS:
    Contains all AI processing logic — completely separate from the UI (app.py).
    You can import and test these functions independently of Streamlit.

THE THREE STEPS:
    1. detect_and_crop_face() — find and isolate the face
    2. preprocess()           — resize and normalise for the CNN
    3. interpret()            — turn the model's raw float into a human result

    predict() ties all three steps together.
"""

import numpy as np
import cv2
from tensorflow.keras.utils import img_to_array

from config import (
    IMAGE_SIZE,
    FAKE_THRESHOLD,
    FAKE_HIGH_SEVERITY_THRESHOLD,
    REAL_MODERATE_THRESHOLD,
)


# ── Lazy detector cache ───────────────────────────────────────────────────────
# FIX: Previously `detector = MTCNN()` ran at module level, causing Streamlit
# to hang on startup while MTCNN downloaded weights and built its TF graph.
# Now we initialise it on the first call to detect_and_crop_face() only.
_detector = None


# ── Step 1: Face Detection ────────────────────────────────────────────────────

def detect_and_crop_face(img_bgr: np.ndarray) -> tuple:
    """
    Find the primary face in an image and return a cropped, resized version.

    WHY WE DO THIS:
        The CNN was trained on face crops, not full scene photos. Cropping the
        face first gives the model exactly what it was trained on, which
        dramatically improves prediction accuracy.

    HOW IT WORKS:
        MTCNN scans the image and returns bounding boxes for detected faces.
        We take the first (most prominent) face, clamp its coordinates to the
        image boundaries, crop, and resize to IMAGE_SIZE.

        If no face is found we fall back to the full image resized — the UI
        warns the user in this case.

    LAZY LOADING:
        The global `_detector` is None until this function is called for the
        first time. On first call, MTCNN is imported and instantiated (this
        takes a few seconds). On every subsequent call the cached instance is
        reused instantly.

    COLOUR NOTE:
        OpenCV (BGR) ↔ MTCNN (RGB). We convert before detection, then work
        with BGR for the rest of the pipeline.

    Args:
        img_bgr: Input image in OpenCV BGR format (H×W×3 uint8 array).

    Returns:
        (crop, face_detected):
            crop          — 128×128 BGR image of the face (or full image).
            face_detected — True if a face was found, False otherwise.
    """
    global _detector

    # Initialise MTCNN on first call only
    if _detector is None:
        from mtcnn import MTCNN
        _detector = MTCNN()

    # MTCNN expects RGB
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    detections = _detector.detect_faces(rgb)

    if detections:
        x, y, w, h = detections[0]["box"]

        # Clamp — MTCNN can return slightly negative coordinates
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_bgr.shape[1], x + w)   # shape[1] = width
        y2 = min(img_bgr.shape[0], y + h)   # shape[0] = height

        face_crop = cv2.resize(img_bgr[y1:y2, x1:x2], IMAGE_SIZE)
        return face_crop, True

    # No face found — use full image as fallback
    return cv2.resize(img_bgr, IMAGE_SIZE), False


# ── Step 2: Preprocessing ─────────────────────────────────────────────────────

def preprocess(face_bgr: np.ndarray) -> np.ndarray:
    """
    Convert a face crop into the exact tensor format the CNN expects.

    THREE OPERATIONS:
        1. Convert to float32 NumPy array
        2. Normalise pixel values [0, 255] → [0.0, 1.0]
        3. Add batch dimension: (128, 128, 3) → (1, 128, 128, 3)

    Args:
        face_bgr: 128×128 BGR image from detect_and_crop_face().

    Returns:
        np.ndarray — shape (1, 128, 128, 3), dtype float32, values in [0, 1].
    """
    arr = img_to_array(face_bgr).astype("float32")
    arr /= 255.0                        # normalise
    return np.expand_dims(arr, axis=0)  # add batch dimension


# ── Step 3: Interpret the model's output ──────────────────────────────────────

def interpret(raw_sigmoid: float) -> tuple:
    """
    Convert the CNN's raw sigmoid output into a human-readable result.

    CONVENTION (this project):
        sigmoid ≤ 0.5  →  FAKE  (closer to 0.0 = more confident fake)
        sigmoid  > 0.5 →  REAL  (closer to 1.0 = more confident real)

    FIX APPLIED — confidence for REAL was wrong in the original code:
        WRONG: confidence = (1.0 - sigmoid) * 100   ← gives fake confidence
        RIGHT: confidence = sigmoid * 100            ← gives real confidence

        Example: sigmoid = 0.95 (very confident it's real)
          Wrong  → (1 - 0.95) * 100 = 5%   ← nonsensical
          Correct → 0.95 * 100 = 95%        ← correct

    Args:
        raw_sigmoid: Model output, a float in [0.0, 1.0].

    Returns:
        (label, confidence, severity):
            label      — "Fake" or "Real"
            confidence — float percentage, e.g. 87.3
            severity   — "High" | "Medium" | "Moderate" | "Low"
    """
    if raw_sigmoid <= FAKE_THRESHOLD:
        label      = "Fake"
        confidence = (1.0 - raw_sigmoid) * 100.0   # closer to 0 → higher fake confidence
        severity   = "High" if confidence > FAKE_HIGH_SEVERITY_THRESHOLD else "Medium"
    else:
        label      = "Real"
        confidence = raw_sigmoid * 100.0            # closer to 1 → higher real confidence
        severity   = "Moderate" if confidence > REAL_MODERATE_THRESHOLD else "Low"

    return label, confidence, severity


# ── Public API — the single function app.py calls ─────────────────────────────

def predict(pil_image, model) -> tuple:
    """
    Run the full deepfake detection pipeline on a PIL image.

    FULL DATA FLOW:
        PIL image (RGB, from Streamlit)
            ↓  cv2.cvtColor → BGR array
        detect_and_crop_face()
            ↓  128×128 BGR crop (or full-image fallback)
        preprocess()
            ↓  (1, 128, 128, 3) float32 tensor
        model.predict()
            ↓  raw sigmoid float in [0.0, 1.0]
        interpret()
            ↓
        (label, confidence, face_detected, severity)

    Args:
        pil_image : PIL.Image in RGB mode (what Streamlit returns after Image.open).
        model     : Loaded Keras CNN from model.get_model().

    Returns:
        (label, confidence, face_detected, severity):
            label          — "Fake" or "Real"
            confidence     — confidence percentage, e.g. 91.4
            face_detected  — True if MTCNN found a face
            severity       — "High" | "Medium" | "Moderate" | "Low"

    Raises:
        RuntimeError: If model is None (not loaded).
        ValueError:   If the image is not a 3-channel colour image.
    """
    if model is None:
        raise RuntimeError(
            "Model is not loaded. Fix the model path error and restart the app."
        )

    # PIL (RGB) → OpenCV (BGR)
    img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(
            "Expected a 3-channel (RGB/BGR) colour image. "
            "Greyscale or RGBA images are not supported."
        )

    # Step 1: detect face and crop
    face_crop, face_detected = detect_and_crop_face(img_bgr)

    # Step 2: prepare tensor
    input_tensor = preprocess(face_crop)

    # Step 3: run model (verbose=0 suppresses progress bar in terminal)
    raw = float(model.predict(input_tensor, verbose=0)[0][0])

    # Step 4: convert raw float → result
    label, confidence, severity = interpret(raw)

    return label, confidence, face_detected, severity