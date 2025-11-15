import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
import cv2
from PIL import Image

# Load the trained model
model = load_model('models/asl_cnn_model.keras')  # update if your file name differs

# Class labels - dynamically load from dataset directory
import os
dataset_path = 'data/asl_alphabet_train'
classes = sorted([f for f in os.listdir(dataset_path) if not f.startswith('.')])
print(f"Class labels loaded: {classes}")

# Title
st.title("ASL Sign Language Detection")

# File uploader
uploaded_file = st.file_uploader("Upload an ASL Image", type=["jpg", "jpeg", "png"])

# Prediction logic
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Preprocess the image
    img = image.resize((64, 64))  # match your model input size
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    predicted_class = classes[np.argmax(prediction)]

    st.success(f"Predicted Sign: **{predicted_class}**")
