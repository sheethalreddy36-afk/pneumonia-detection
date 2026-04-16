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

def resize_display_image(image, size=(224, 224)):
    return image.resize(size)
# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon="🫁",
    layout="centered"
)

# ─────────────────────────────────────────────
# HEADER (Improved)
# ─────────────────────────────────────────────
st.markdown("""
<h1 style='text-align: center;'>🫁 Pneumonia Detection System</h1>
<p style='text-align: center; color: gray; font-size:18px;'>
AI-based analysis of chest X-ray images
</p>
<hr>
""", unsafe_allow_html=True)
st.warning("⚠ This tool is for educational purposes only and not for clinical diagnosis.")

# ─────────────────────────────────────────────
# UPLOAD SECTION
# ─────────────────────────────────────────────
st.markdown("### 📤 Upload X-ray Image")

uploaded_file = st.file_uploader(
    "",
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

            percentage, severity = calculate_infection_severity(heatmap)

        st.markdown("---")

        # ─────────────────────────────────────
        # IMAGE DISPLAY (SIDE-BY-SIDE)
        # ─────────────────────────────────────
        col1, col2 = st.columns(2)

        display_original = resize_display_image(image)
        display_overlay = resize_display_image(Image.fromarray((overlay * 255).astype("uint8")))
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🖼️ Original Image")
            st.image(display_original, width=300)
        with col2:
            st.markdown("### 🔥 Grad-CAM Heatmap")
            st.image(display_overlay, width=300)    

        st.markdown("---")
        st.caption("Grad-CAM highlights the regions in the X-ray that influenced the model's decision.")
        # ─────────────────────────────────────
        # RESULT SECTION (CARD STYLE)
        # ─────────────────────────────────────
        st.markdown("## 📊 Analysis Result")

        # Prediction
        if label == "PNEUMONIA":
            st.error(f"🛑 Prediction: {label}")
        else:
            st.success(f"✅ Prediction: {label}")

        # Confidence
        st.markdown("### Confidence Score")
        st.progress(int(confidence * 100))
        st.write(f"{confidence * 100:.2f}%")

        # Severity (only if pneumonia)
        if label == "PNEUMONIA":
            st.markdown("### Infection Area")
            st.write(f"{percentage:.2f}%")

            st.markdown("### Severity Level")

            if severity == "Severe":
                st.error(severity)
            elif severity == "Moderate":
                st.warning(severity)
            else:
                st.success(severity)
        else:
            st.info("No infection detected (Normal case)")

    except Exception as e:
        st.error(f"❌ Error: {e}")