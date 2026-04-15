# 🫁 Pneumonia Detection System

## 📌 Overview

This project is a deep learning-based web application that detects pneumonia from chest X-ray images using DenseNet121.

## 🚀 Features

* Binary classification (NORMAL / PNEUMONIA)
* Grad-CAM visualization (model explainability)
* Infection area estimation (%)
* Severity classification (Mild / Moderate / Severe)
* Streamlit web interface

## 🧠 Model

* Architecture: DenseNet121
* Input size: 224x224
* Output: Binary classification

## 📊 Explainability

Grad-CAM is used to highlight regions influencing the model’s prediction.

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## ▶️ Run App

```bash
streamlit run app/app.py
```

## 📷 Usage

Upload a chest X-ray image and get:

* Prediction
* Confidence
* Heatmap visualization
* Severity analysis

## 🎯 Future Improvements

* PDF medical report generation
* Multi-image comparison
* Cloud deployment

## 👨‍💻 Author

Vasu
