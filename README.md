# 🫁 Pneumonia Detection System

An AI-powered web application for detecting pneumonia from chest X-ray images using Deep Learning and Grad-CAM visualization.

---

## 🚀 Features

- ✅ Binary Classification (Normal vs Pneumonia)
- 🔥 Grad-CAM Heatmap Visualization (Explainability)
- 📊 Infection Area Estimation (%)
- ⚠ Severity Classification (Mild / Moderate / Severe)
- 📈 Confidence Score Display
- 🌐 Streamlit Web Interface

---

## 🧠 Model Details

- Model: DenseNet121 (Transfer Learning)
- Input Size: 224x224
- Output: Binary Classification

---

## 🖼️ Screenshots

### 🔹 Home Screen
![Home](assets/home.png)

### 🔹 Normal Prediction
![Normal](assets/normal_result.png)

### 🔹 Pneumonia Detection with Grad-CAM
![Pneumonia](assets/pneumonia_result.png)

---

## ⚙️ Installation

```bash
git clone https://github.com/gvasu-2023/pneumonia-detection.git
cd pneumonia-detection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt