# Brain Tumor Detection & Segmentation Web App

This project demonstrates an **end-to-end AI solution** for detecting, classifying, and segmenting brain tumors from MRI scans. It combines **Data Science, Machine Learning, Deep Learning**, and **full-stack deployment** using Flask.

---

## Table of Contents
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Data Preprocessing](#data-preprocessing)
- [Model Training](#model-training)
- [Segmentation Workflow](#segmentation-workflow)
- [Flask Web App](#flask-web-app)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Key Learnings](#key-learnings)
- [Future Improvements](#future-improvements)

---

## Features
- **Tumor Classification:** MobileNetV2 fine-tuned on MRI scans to classify tumor types: Glioma, Meningioma, Pituitary, or No Tumor.
- **Tumor Segmentation:** YOLOv8 predicts pixel-wise tumor masks and bounding boxes.
- **Web App Deployment:** Flask interface for real-time predictions, showing annotated MRI images with overlay masks and bounding boxes.
- **End-to-End Pipeline:** From preprocessing → model training → evaluation → real-time deployment.

---

## Dataset
- **MRI images** of brains with corresponding tumor labels.
- Labels: **masks** or **polygon annotations** (.txt files).
- Goal: Detect tumor region and segment it pixel-wise.

---

## Model Architecture

### Classification: MobileNetV2
- Pretrained on ImageNet, fine-tuned on MRI dataset.
- Input: 224×224×3 MRI images
- Dense + Dropout head for 4-class classification.
- Optimizations: frozen layers, EarlyStopping, ReduceLROnPlateau.

### Segmentation: YOLOv8
- YOLOv8 nano segmentation model (`yolov8n-seg.pt`) fine-tuned on tumor masks.
- Input: 512×512 MRI images
- Output: Binary tumor mask + optional bounding box.

---

## Data Preprocessing
- Resize images to match model input.
- Normalize pixel values.
- Convert grayscale MRI to 3 channels.
- Apply data augmentation: rotation, zoom, shift.
- One-hot encode classification labels.

---

## Model Training
- **MobileNetV2:** Fine-tuned for classification.
- **YOLOv8:** Trained on tumor masks for segmentation.
- Training took **20+ hours**, including debugging and optimizing for GPU memory.
- Saved models in `.h5` (MobileNet) and YOLOv8 format for inference.

---

## Segmentation Workflow
1. Input MRI → YOLOv8 predicts **binary mask**.
2. Convert mask to 3 channels → overlay on MRI using `cv2.addWeighted`.
3. Calculate **bounding box** around tumor using `cv2.findNonZero` + `cv2.boundingRect`.
4. Overlay color: Blue (mask), Yellow (bounding box).
5. Output: Annotated image showing tumor region and class.

---

## Flask Web App
- **Frontend:** HTML/CSS interface for image upload.
- **Backend:** Flask routes:
  - Receive MRI image
  - Run MobileNetV2 classification
  - Run YOLOv8 segmentation
  - Generate overlay + bounding box
  - Return results to user
- Users can download annotated images.

---

## Results
- **Classification Accuracy:** ~85–86% on validation set.
- **Segmentation Quality:** Tumor masks accurately overlayed with bounding boxes.
- **End-to-End Pipeline:** Predicts tumor location, class, and provides visualizations in real-time.

---

## Installation
1. Clone the repository:
```bash
git clone <repo_url>
cd brain-tumor-detection
Install dependencies:

bash
Copy code
pip install -r requirements.txt
Run Flask app:

bash
Copy code
python app.py
Open http://127.0.0.1:5000 in your browser.

Usage
Upload MRI image via web interface.

View tumor classification and segmentation overlay.

Download annotated image (optional).

Key Learnings
Built CNNs from scratch to understand layer interactions and overfitting.

Applied transfer learning for faster training and better accuracy.

Learned end-to-end data preprocessing, model training, evaluation, and deployment.

Debugged GPU memory issues and optimized batch sizes.

Developed a real-world AI application combining classification and segmentation.

Future Improvements
Deploy on cloud for public access.

Implement real-time MRI video segmentation.

Improve segmentation accuracy using advanced architectures like U-Net or EfficientDet.

Add a user-friendly dashboard for multiple MRI analysis.

Technologies
Python, TensorFlow/Keras, OpenCV, NumPy

Flask for web deployment

HTML/CSS for frontend

MobileNetV2 (classification)

YOLOv8 (segmentation)

GPU acceleration for model training

Outcome:
A fully functional AI solution for brain tumor detection and segmentation, demonstrating the integration of Data Science, Machine Learning, Deep Learning, and web deployment.