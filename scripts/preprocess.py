import os
import cv2
import numpy as np

DATA_DIR = "data/asl_alphabet_train"
IMG_SIZE = 64  # Resize images to 64x64

def load_images(data_dir):
    images = []
    labels = []
    class_names = sorted(os.listdir(data_dir))
    print(f"Classes found: {class_names}")

    for label, class_name in enumerate(class_names):
        class_folder = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_folder):
            continue
        for filename in os.listdir(class_folder):
            filepath = os.path.join(class_folder, filename)
            img = cv2.imread(filepath)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(label)
    images = np.array(images)
    labels = np.array(labels)
    print(f"Loaded {len(images)} images.")
    return images, labels, class_names

if __name__ == "__main__":
    images, labels, class_names = load_images(DATA_DIR)
