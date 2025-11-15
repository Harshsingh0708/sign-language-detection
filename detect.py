import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pyttsx3
import os

# Initialize text-to-speech engine
engine = pyttsx3.init()

# Load your trained model
model_path = 'models/asl_cnn_model.keras'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}")
model = load_model(model_path)

# IMPORTANT: Dynamically get class labels from your training data directory structure
dataset_path = 'data/asl_alphabet_train'  # Folder containing subfolders A, B, C, ..., Z

# Build class_labels list from folder names, sorted alphabetically
class_labels = sorted([f for f in os.listdir(dataset_path) if not f.startswith('.')])
print(f"Class labels loaded: {class_labels}")

# Start video capture
cap = cv2.VideoCapture(0)

prev_prediction = None  # to avoid repeated speech for same prediction

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)  # Mirror image for user friendliness

    # Define ROI coordinates - adjust if needed
    x1, y1, x2, y2 = 100, 100, 300, 300
    roi = frame[y1:y2, x1:x2]

    # Preprocess ROI for prediction
    roi_resized = cv2.resize(roi, (64, 64))
    roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    roi_normalized = roi_rgb.astype("float32") / 255.0
    roi_expanded = np.expand_dims(roi_normalized, axis=0)  # Shape: (1,64,64,3)

    # Predict probabilities for each class
    prediction = model.predict(roi_expanded)
    print(f"Prediction probabilities: {prediction}")  # Debug print

    pred_index = np.argmax(prediction)
    predicted_class = class_labels[pred_index]

    label = f"Prediction: {predicted_class}"

    # Speak only if prediction changed to avoid repeats
    if prev_prediction != predicted_class:
        engine.say(f"The detected letter is {predicted_class}")
        engine.runAndWait()
        prev_prediction = predicted_class

    # Draw rectangle and label on frame
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("ASL Sign Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
