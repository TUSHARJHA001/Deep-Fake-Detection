"""
model.py — Model Loader
=======================

WHY THIS FILE EXISTS:
    Loading a large .h5 model from disk is slow. Without caching it would
    reload on every Streamlit rerun (every button click / upload), making
    the app sluggish. @st.cache_resource ensures it is loaded exactly once
    per server session and kept in memory thereafter.

WHAT IT EXPOSES:
    get_model() — returns the loaded Keras model, or None on failure.

WHAT IT DOES NOT DO:
    - No preprocessing  (utils.py)
    - No UI             (app.py)
    - No constants      (config.py)
"""

import os
import streamlit as st

from config import MODEL_PATH


@st.cache_resource(show_spinner="Loading detection model…")
def get_model():
    """
    Load the CNN model from disk and cache it for the session lifetime.

    @st.cache_resource runs this function only ONCE. Every subsequent call
    from any page rerun returns the already-loaded model instantly.

    Returns:
        keras.Model  — ready for predictions.
        None         — if the file is missing or failed to load.
                       app.py checks for None and disables the Analyse
                       button with a clear error message.
    """
    # Step 1 — verify the file exists before attempting to open it
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"**Model file not found:** `{MODEL_PATH}`\n\n"
            "Place `cnn_model.h5` in the project root folder, or point to it "
            "with the `DEEPFAKE_MODEL_PATH` environment variable."
        )
        return None

    try:
        # Import TensorFlow inside the function so that a missing installation
        # produces a clear, localised error rather than crashing the whole app.
        from tensorflow.keras.models import load_model

        model = load_model(MODEL_PATH)
        return model

    except Exception as exc:
        st.error(
            f"**Failed to load model:** {exc}\n\n"
            "Common causes: corrupted `.h5` file, TensorFlow version mismatch, "
            "or incompatible model architecture."
        )
        return None