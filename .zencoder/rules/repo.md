---
description: Repository Information Overview
alwaysApply: true
---

# Sign Language Detection Information

## Summary
This project uses machine learning to detect American Sign Language (ASL) letters from images and video. It includes a CNN model trained on ASL alphabet images, with interfaces for real-time detection via webcam and a Streamlit web application.

## Structure
- `scripts/`: Contains training and preprocessing Python scripts
- `models/`: Stores the trained CNN model (asl_cnn_model.keras)
- `notebooks/`: Jupyter notebooks for experiments and exploration
- `data/`: Dataset folder with ASL alphabet images organized by letter
- `app.py`: Streamlit web application for image-based sign detection
- `detect.py`: Real-time sign detection using webcam with audio feedback
- `voice_to_sign.py`: Speech-to-ASL translation application

## Language & Runtime
**Language**: Python
**Version**: 3.10.13
**Package Manager**: pip

## Dependencies
**Main Dependencies**:
- tensorflow: Deep learning framework for model training and inference
- opencv-python: Computer vision library for image processing
- streamlit: Web application framework for UI
- numpy: Numerical computing library
- matplotlib: Data visualization
- scikit-learn: Machine learning utilities
- pyttsx3: Text-to-speech engine
- speech_recognition: Speech recognition for voice input

## Build & Installation
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage
```bash
# Preprocess the dataset
python scripts/preprocess.py

# Train the model
python scripts/train.py

# Run the Streamlit web application
streamlit run app.py

# Run real-time detection with webcam
python detect.py

# Run voice-to-sign translation
streamlit run voice_to_sign.py
```

## Testing
**Test File**: test_app.py
**Run Command**:
```bash
# Run the test application
streamlit run test_app.py
```

## Data
**Dataset**: ASL Alphabet dataset in data/asl_alphabet_train
**Format**: Images organized in directories by letter (A-Z, del, nothing, space)
**Sample Images**: Reference images available in data/asl_alphabet