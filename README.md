# ✍️ AI Handwritten Digit Recognizer

## 📌 Project Overview

AI Handwritten Digit Recognizer is a Deep Learning application that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN). Users can draw a digit on a canvas, and the trained AI model predicts the digit with a confidence score.

---

## 🚀 Features

* Draw handwritten digits (0–9)
* Real-time digit prediction
* Confidence percentage display
* Deep Learning using CNN
* Interactive Streamlit web application
* Trained on the MNIST dataset
* User-friendly interface

---

## 🛠️ Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Pillow
* Streamlit
* streamlit-drawable-canvas

---

## 📂 Project Structure

```text
handwritten-digit-recognizer/
│
├── dataset/
├── models/
│   └── digit_recognizer.keras
│
├── image_utils.py
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🧠 Model Architecture

* Conv2D (32 Filters)
* MaxPooling2D
* Conv2D (64 Filters)
* MaxPooling2D
* Flatten
* Dense (128 Neurons)
* Dropout (0.3)
* Dense (10 Output Classes)

---

## 📊 Dataset

**MNIST Handwritten Digits Dataset**

* Training Images: 60,000
* Testing Images: 10,000
* Image Size: 28 × 28 pixels
* Classes: 10 (Digits 0–9)

---

## 📈 Model Performance

* Model: Convolutional Neural Network (CNN)
* Training Epochs: 5
* Test Accuracy: **99.23%**

---

## ▶️ Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## 📷 Application

The application allows users to:

* Draw a handwritten digit
* Predict the digit using AI
* View prediction confidence

---

## 🔮 Future Improvements

* Upload handwritten images
* Prediction history
* Dark/Light mode
* Better image preprocessing
* Mobile responsive interface
* Top-3 prediction probabilities

---

## 👨‍💻 Developer

** DUMMU NAISHA**

B.Tech – Computer Science & Engineering (AI & ML)

Avanthi Institute of Engineering and Technology

---

## 📄 License

This project was developed for educational and internship purposes.
