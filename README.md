# 🧠 Deepfake Image Detector

### AI-powered Real vs Fake Face Detection (Streamlit + TensorFlow)

A machine learning web app that detects whether an image is **Real or Deepfake** using a Convolutional Neural Network (CNN). Built with Streamlit for an interactive UI and real-time predictions.

---

## 🚀 Features

- 📸 Upload image and analyze instantly
- 🧠 Face detection using MTCNN
- 🔍 Auto preprocessing (crop + resize to 128×128)
- 🤖 CNN-based classification
- 📊 Confidence score display
- 📁 Prediction logging (CSV)
- 📈 Metrics dashboard (Accuracy, Precision, Recall, F1 Score)
- ⚡ Fast UI with Streamlit

---

## 🏗️ Project Structure

Deep-Fake-Detection/
│
├── app.py # Streamlit UI
├── model.py # Model loader (cached)
├── utils.py # Face detection + preprocessing + prediction
├── config.py # Constants & configs
├── logger.py # Prediction logging
├── metrics.py # Metrics computation
├── Explain.txt # Detailed explanation
├── requirements.txt # Dependencies
├── .gitignore
├── .gitattributes
└── README.md

---

## ⚙️ How It Works

1. Upload an image
2. MTCNN detects face
3. Face cropped → resized to **128×128**
4. Image normalized
5. CNN predicts probability (sigmoid)

### 🎯 Prediction Logic

- `≤ 0.5` → **Fake**
- `> 0.5` → **Real**

---

## 🧪 Installation

```bash
git clone https://github.com/TUSHARJHA001/Deep-Fake-Detection.git
cd Deep-Fake-Detection
pip install -r requirements.txt
```
