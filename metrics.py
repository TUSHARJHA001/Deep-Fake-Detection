"""
metrics.py — Metrics Calculation and Confusion Matrix
======================================================

WHAT THIS FILE DOES:
    Loads the saved prediction log, calculates ML evaluation metrics
    (Accuracy, Precision, Recall, F1), and renders a confusion matrix
    heatmap — all inside the Streamlit UI.

KEY METRICS (plain-English summary):

    Accuracy  = out of ALL predictions, how many were correct?
    Precision = when the model said "Fake", how often was it right?
    Recall    = out of all ACTUAL fakes, how many did the model catch?
    F1 Score  = harmonic mean of Precision and Recall

    Confusion Matrix rows = actual labels, columns = predicted labels:
        Top-left  (TN) : said Real,  is Real   ✓
        Top-right (FP) : said Fake,  is Real   ✗  (false alarm)
        Bottom-left (FN): said Real, is Fake   ✗  (missed fake)
        Bottom-right (TP): said Fake, is Fake  ✓

DUMMY DATA:
    If no labelled predictions have been saved yet, example data is shown
    so you can see how everything looks before real data exists.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from logger import load_log


# ── Dummy data fallback ───────────────────────────────────────────────────────
DUMMY_TRUE  = [1, 0, 1, 1, 0, 0, 1, 0]   # 1 = Fake, 0 = Real (actual labels)
DUMMY_PRED  = [1, 0, 1, 0, 0, 0, 1, 1]   # what the model predicted
DUMMY_NAMES = [
    "img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg",
    "img5.jpg", "img6.jpg", "img7.jpg", "img8.jpg",
]


def _label_to_int(label: str) -> int:
    """Convert text label to integer for sklearn. 1 = Fake, 0 = Real."""
    return 1 if str(label).strip().lower() == "fake" else 0


def show_metrics_page() -> None:
    """
    Render the entire Metrics & History page.
    Called from app.py when the user navigates to this page.
    """
    st.title("📊 Metrics & History")
    st.caption("Track model performance over time using saved predictions.")
    st.divider()

    # ── Load saved data ───────────────────────────────────────────────────────
    df = load_log()

    # Only rows where the user provided an actual label are usable for metrics
    df_labelled = df[df["actual_label"].notna() & (df["actual_label"] != "")]

    using_dummy = False

    if df_labelled.empty:
        st.info(
            "No labelled predictions found yet. "
            "Showing **example data** so you can see how metrics look. "
            "To see real metrics: analyse some images and select the actual label "
            "before clicking *Save Result to Log*."
        )
        using_dummy = True

        df_labelled = pd.DataFrame({
            "image_name"     : DUMMY_NAMES,
            "predicted_label": ["Fake" if p == 1 else "Real" for p in DUMMY_PRED],
            "actual_label"   : ["Fake" if t == 1 else "Real" for t in DUMMY_TRUE],
            "confidence"     : [85, 70, 91, 62, 78, 88, 95, 55],
        })

    # Convert text labels → ints for sklearn
    y_true = [_label_to_int(v) for v in df_labelled["actual_label"]]
    y_pred = [_label_to_int(v) for v in df_labelled["predicted_label"]]

    # ── Metrics Section ───────────────────────────────────────────────────────
    st.subheader("📈 Performance Metrics")
    if using_dummy:
        st.caption("⚠️ Using example data")

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",  f"{acc  * 100:.1f}%", help="Overall correct predictions")
    c2.metric("Precision", f"{prec * 100:.1f}%", help="When we say Fake, how often correct?")
    c3.metric("Recall",    f"{rec  * 100:.1f}%", help="Of all real fakes, how many caught?")
    c4.metric("F1 Score",  f"{f1   * 100:.1f}%", help="Balance between Precision and Recall")

    st.divider()

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    st.subheader("🔲 Confusion Matrix")
    st.caption(
        "Diagonal cells (top-left = Real✓, bottom-right = Fake✓) are correct predictions."
    )

    # labels=[0,1] → 0 = Real, 1 = Fake
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    class_names    = ["Real", "Fake"]
    tick_positions = [0, 1]
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_yticklabels(class_names, fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("Actual Label",    fontsize=13, labelpad=10)
    ax.set_title("Confusion Matrix", fontsize=14, pad=15)

    # Write count inside each cell; pick text colour by brightness
    max_val = cm.max() if cm.max() > 0 else 1
    for row in range(2):
        for col in range(2):
            value      = cm[row, col]
            text_color = "white" if value > max_val / 2 else "black"
            ax.text(
                col, row, str(value),
                ha="center", va="center",
                fontsize=16, fontweight="bold", color=text_color,
            )

    plt.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)   # free memory after rendering

    st.divider()

    # ── Prediction History Table ──────────────────────────────────────────────
    st.subheader("📋 Prediction History")

    df_all = load_log() if not using_dummy else df_labelled

    if df_all.empty:
        st.info("No predictions logged yet. Analyse some images to see history here.")
    else:
        st.caption(f"Total predictions logged: {len(df_all)}")

        st.dataframe(df_all, use_container_width=True, hide_index=True)

        csv_data = df_all.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Log as CSV",
            data=csv_data,
            file_name="predictions_log.csv",
            mime="text/csv",
        )