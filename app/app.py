from __future__ import annotations

import io
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

# Fix path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Imports
from src.predict import predict_image, get_model
from src.gradcam import generate_gradcam, calculate_infection_severity


# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🫁",
    layout="centered"
)

st.title("🫁 Pneumonia Detection System")
st.write("Upload a chest X-ray image to detect **NORMAL** or **PNEUMONIA**.")

uploaded_file = st.file_uploader(
    "Upload X-ray Image",
    type=["jpg", "jpeg", "png"]
)


# ─────────────────────────────────────────────
# MAIN LOGIC
# ─────────────────────────────────────────────
if uploaded_file is not None:
    try:
        image_bytes = uploaded_file.getvalue()
        image = Image.open(io.BytesIO(image_bytes))

        with st.spinner("Analyzing image..."):
            label, confidence = predict_image(io.BytesIO(image_bytes))

            model = get_model()
            overlay, heatmap = generate_gradcam(image, model)

            # Calculate severity
            percentage, severity = calculate_infection_severity(heatmap)

        # Display images
        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Original", use_column_width=True)

        with col2:
            st.image(overlay, caption="Grad-CAM", use_column_width=True)

        # Prediction result
        if label == "PNEUMONIA":
            st.error(f"🛑 Prediction: {label}")
        else:
            st.success(f"✅ Prediction: {label}")

        st.info(f"Confidence: {confidence * 100:.2f}%")

        # ─────────────────────────────────────────────
        # 🔥 FIXED LOGIC (IMPORTANT)
        # ─────────────────────────────────────────────
        if label == "PNEUMONIA":
            st.info(f"Infection Area: {percentage:.2f}%")

            if severity == "Severe":
                st.error(f"Severity: {severity}")
            elif severity == "Moderate":
                st.warning(f"Severity: {severity}")
            else:
                st.success(f"Severity: {severity}")
        else:
            st.info("No infection detected (Normal case)")

    except Exception as e:
        st.error(f"❌ Error: {e}")