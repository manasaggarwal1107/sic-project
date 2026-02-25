import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Load model safely
model = load_model("pneumonia_model_fixed.h5", compile=False)

# Page config
st.set_page_config(
    page_title="Pneumonia Detection AI",
    page_icon="🩺",
    layout="centered"
)

# Header
st.title("🩺 Pneumonia Detection from Chest X-ray")
st.markdown("Upload a chest X-ray image to check for **Pneumonia using AI model**.")

# Sidebar info
st.sidebar.title("About Project")
st.sidebar.info(
    """
    ✔ CNN + MobileNetV2 Model  
    ✔ Trained on Chest X-ray Dataset  
    ✔ Detects Pneumonia vs Normal  
    ✔ Educational Demonstration Only
    """
)

# File upload
uploaded_file = st.file_uploader(
    "📤 Upload Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    # Display uploaded image
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Preprocessing
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction spinner
    with st.spinner("Analyzing X-ray..."):
        pred = model.predict(img_array)[0][0]

    confidence = float(pred)

    # Confidence meter
    st.subheader("Prediction Confidence")
    st.progress(confidence)

    st.write(f"Confidence Score: **{confidence:.2f}**")

    # Result display
    if confidence > 0.5:
        st.error("⚠ Pneumonia Detected")
    else:
        st.success("✅ Normal Chest X-ray")

    # Disclaimer
    st.caption(
        "⚠ This AI tool is for educational/demo purposes only — "
        "not a medical diagnosis."
    )