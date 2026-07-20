from image_utils import preprocess_canvas_image
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="AI Handwritten Digit Recognizer",
    page_icon="✍️",
    layout="centered"
)
with st.sidebar:
    st.title("🤖 AI Model")

    st.metric("Accuracy", "99.23%")

    st.metric("Dataset", "MNIST")

    st.metric("Classes", "10")

    st.metric("Framework", "TensorFlow")

    st.divider()

    st.info("Draw a digit between 0 and 9 and click Predict.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/digit_recognizer.keras")

model = load_model()

st.title("✍️ AI Handwritten Digit Recognizer")

st.caption("Deep Learning based Digit Recognition using CNN")
st.write("Draw a digit (0–9) below and click **Predict**.")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("🔍 Predict Digit"):

    if canvas_result.image_data is not None:

        processed = preprocess_canvas_image(canvas_result.image_data)

        if processed is None:
            st.warning("Please draw a digit first.")
        else:

                      prediction = model.predict(processed, verbose=0)

digit = np.argmax(prediction)

confidence = float(np.max(prediction) * 100)

st.success(f"🎯 Prediction : {digit}")
st.balloons()

st.metric("Confidence", f"{confidence:.2f}%")

st.subheader("Top Predictions")

top3 = np.argsort(prediction[0])[::-1][:3]

for i in top3:
    st.progress(float(prediction[0][i]))
    st.write(f"Digit {i} : {prediction[0][i]*100:.2f}%")
    