"""
app.py — Streamlit Web Application (Entry Point)
=================================================

FIXES APPLIED:
    1. Removed broken `from xml.parsers.expat import model` import
    2. Model is loaded via get_model() and stored in a local variable
    3. MTCNN is now lazy-loaded inside utils.py (no longer blocks startup)
    4. Confidence calculation fixed for Real predictions
    5. Proper error handling and Streamlit best practices throughout

HOW TO RUN:
    streamlit run app.py
"""

import streamlit as st
from PIL import Image
from config import APP_TITLE, APP_ICON, SUPPORTED_FORMATS
from model import get_model
from utils import predict
from logger import log_prediction
from metrics import show_metrics_page


# ─── Page setup (must be first Streamlit call) ────────────────────────────────
st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
if "last_saved_file" not in st.session_state:
    st.session_state.last_saved_file = None

st.markdown("""
<style>
/* Upload area */
.upload-box {
    border: 2px dashed #4f46e5;
    border-radius: 14px;
    padding: 28px;
    text-align: center;
    background: #1e293b;
}
/* Result card */
.result-card {
    background: linear-gradient(145deg, #1e293b, #0f172a);
    border-radius: 14px;
    padding: 24px;
}
/* Progress bar colour */
.stProgress > div > div { background-color: #4f46e5 !important; }
/* Heading colours */
h1, h2, h3 { color: #e0e7ff !important; }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar navigation ───────────────────────────────────────────────────────
with st.sidebar:
    st.title(f"{APP_ICON} {APP_TITLE}")
    st.divider()
    page = st.radio(
        "Navigate",
        ["🔍 Detect Image", "📊 Metrics & History"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Built with Streamlit + TensorFlow")


# ─── Load model ONCE (cached across reruns by @st.cache_resource) ─────────────
# FIX: Previously `from xml.parsers.expat import model` was wrongly imported here,
#      shadowing this variable. That line has been removed.
model = get_model()      
if "result_data" not in st.session_state:
    st.session_state.result_data = None
# prediction logic


# ─── PAGE 1: Detect Image ────────────────────────────────────────────────────
if page == "🔍 Detect Image":

    st.title(f"{APP_ICON} {APP_TITLE}")
    st.caption("Upload a face image to check whether it is real or AI-generated.")
    st.divider()

    # Guard: if the model failed to load, show an error and stop the page.
    if model is None:
        st.error(
            "**Model not loaded.** Please check that `cnn_model.h5` exists in the "
            "project root (or set the `DEEPFAKE_MODEL_PATH` environment variable), "
            "then restart the app."
        )
        st.stop()

    col_left, col_right = st.columns([1, 1.4], gap="large")

    with col_left:
        st.markdown("<div class='upload-box'>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Drag & drop or click to upload",
            type=SUPPORTED_FORMATS,
            label_visibility="collapsed",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded_file:
            # Open image — show a friendly error on corrupted files
            try:
                image = Image.open(uploaded_file).convert("RGB")
            except Exception as exc:
                st.error(f"Could not read this image: {exc}. Please upload a valid JPG or PNG.")
                st.stop()

            # Warn about very small images (likely low quality / thumbnail)
            if image.width < 50 or image.height < 50:
                st.warning(
                    f"Image is very small ({image.width}×{image.height} px). "
                    "Results may be unreliable."
                )

            # Show preview
            st.image(image, use_container_width=True)
            st.caption(f"{image.width} × {image.height} px  |  {uploaded_file.type}")

            analyse_clicked = st.button(
                "🔍 Analyse Image",
                use_container_width=True,
                disabled=(model is None),
            )

            if analyse_clicked:
                with st.spinner("Analysing image — please wait…"):
                    try:
                        st.session_state.result_data = predict(image, model)
                    except ValueError as exc:
                        st.error(f"Image error: {exc}")
                    except RuntimeError as exc:
                        st.error(str(exc))
                    except Exception as exc:
                        st.error(f"Unexpected error during analysis: {exc}")

    with col_right:

        if st.session_state.result_data:
            label, confidence, face_detected, severity = st.session_state.result_data

            st.markdown("<div class='result-card'>", unsafe_allow_html=True)
            st.subheader("Analysis Results")

            if not face_detected:
                st.warning(
                    "No face detected — the full image was analysed instead. "
                    "Accuracy may be lower for non-face images."
                )

            # Colour-coded verdict
            if label == "Fake":
                st.error("### 🚫 Verdict: FAKE")
            else:
                st.success("### ✅ Verdict: REAL")

            col_a, col_b = st.columns(2)
            col_a.metric("Confidence", f"{confidence:.1f}%")
            col_b.metric("Severity",   severity)

            st.progress(confidence / 100)

            # Low confidence advisory
            if confidence < 60:
                st.info(
                    "⚠️ Confidence is below 60% — treat this result with caution. "
                    "Try a clearer, front-facing photo for a stronger signal."
                )

            st.divider()

            # Optional: let user confirm the actual label for metrics tracking
            st.markdown("**Was this prediction correct? Select the actual label:**")
            st.caption("Optional — helps calculate real accuracy on the Metrics page.")

            actual_label = st.selectbox(
                "Actual label",
                ["-- Not sure --", "Real", "Fake"],
                label_visibility="collapsed",
            )

            if st.button("💾 Save Result to Log", use_container_width=True):
                if uploaded_file is None:
                    st.error("No uploaded file to save. Please upload and analyse an image first.")
                elif uploaded_file.name == st.session_state.last_saved_file:
                    st.info("This result was already saved to the log.")
                else:
                    actual = actual_label if actual_label != "-- Not sure --" else None
                    log_prediction(
                        image_name=uploaded_file.name,
                        predicted_label=label,
                        confidence=confidence,
                        actual_label=actual,
                    )
                    st.session_state.last_saved_file = uploaded_file.name
                    st.success("Result saved! View it on the Metrics & History page.")

            with st.expander("How does this work?"):
                st.write(
                    "The CNN inspects subtle inconsistencies in texture, lighting, "
                    "and facial geometry to separate real photos from AI-generated ones. "
                    "MTCNN is used to detect and crop the face region before the main "
                    "model runs, so it analyses the most relevant part of your image."
                )

            st.markdown("</div>", unsafe_allow_html=True)

        elif not uploaded_file:
            st.info("⬆️ Upload an image on the left to get started.")


# ─── PAGE 2: Metrics & History ───────────────────────────────────────────────
elif page == "📊 Metrics & History":
    show_metrics_page()