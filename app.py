import os
from flask import Flask, request, render_template, send_from_directory
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from datetime import datetime
from matplotlib import cm
from ultralytics import YOLO

app = Flask(__name__)

# Folders
UPLOAD_FOLDER = 'uploads'
MASK_FOLDER = 'mask_upload'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MASK_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MASK_FOLDER'] = MASK_FOLDER

# Load models
cnn_model = load_model("mobilenetv2_128.h5")
yolo_model = YOLO("best.pt")

# Classes and descriptions
classes = ["Glioma_tumor", "Meningioma_tumor", "No_tumor", "Pituitary_tumor"]
descriptions = {
    "Glioma_tumor": "Glioma is a type of tumor that occurs in the brain and spinal cord...",
    "Meningioma_tumor": "Meningioma is a tumor that forms on membranes covering the brain and spinal cord...",
    "Pituitary_tumor": "Pituitary tumors are abnormal growths in the pituitary gland, affecting hormone production..."
}

# CNN preprocessing
def preprocess_image(image):
    img = cv2.resize(image, (128, 128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Generate visualizations for tumor
def generate_visualizations(filepath):
    img = cv2.imread(filepath)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    base_name = os.path.basename(filepath)

    # YOLO mask
    results = yolo_model.predict(filepath)
    mask_uint8 = np.zeros(img.shape[:2], dtype=np.uint8)
    if results and results[0].masks:
        mask = results[0].masks.data[0].cpu().numpy() > 0
        mask_uint8 = (mask.astype(np.uint8) * 255)
        if mask_uint8.shape != img.shape[:2]:
            mask_uint8 = cv2.resize(mask_uint8, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Original
    original_filename = base_name

    # Viridis full grayscale
    viridis_full = cm.viridis(img_gray / 255.0)
    viridis_full = (viridis_full[:, :, :3] * 255).astype(np.uint8)
    viridis_full_filename = "viridis_full_" + base_name
    cv2.imwrite(os.path.join(MASK_FOLDER, viridis_full_filename), viridis_full)

    # YOLO overlay
    blue_mask = np.zeros_like(img)
    blue_mask[:, :, 0] = mask_uint8
    yolo_overlay = cv2.addWeighted(img, 0.7, blue_mask, 0.3, 0)
    yolo_overlay_filename = "yolo_overlay_" + base_name
    cv2.imwrite(os.path.join(MASK_FOLDER, yolo_overlay_filename), yolo_overlay)

    # Mask only
    mask_only = cv2.bitwise_and(img, img, mask=mask_uint8)
    mask_only_filename = "mask_only_" + base_name
    cv2.imwrite(os.path.join(MASK_FOLDER, mask_only_filename), mask_only)

    # Viridis masked
    masked_gray = cv2.bitwise_and(img_gray, img_gray, mask=mask_uint8)
    viridis_masked = cm.viridis(masked_gray / 255.0)
    viridis_masked = (viridis_masked[:, :, :3] * 255).astype(np.uint8)
    viridis_masked_filename = "viridis_masked_" + base_name
    cv2.imwrite(os.path.join(MASK_FOLDER, viridis_masked_filename), viridis_masked)

    # Combined images
    combined1 = cv2.addWeighted(mask_only, 0.5, viridis_masked, 0.5, 0)
    combined1_filename = "combined1_" + base_name
    cv2.imwrite(os.path.join(MASK_FOLDER, combined1_filename), combined1)

    combined2 = cv2.addWeighted(viridis_full, 0.5, yolo_overlay, 0.5, 0)
    combined2_filename = "combined2_" + base_name
    cv2.imwrite(os.path.join(MASK_FOLDER, combined2_filename), combined2)

    return {
        "original": original_filename,
        "viridis_full": viridis_full_filename,
        "yolo_overlay": yolo_overlay_filename,
        "mask_only": mask_only_filename,
        "viridis_masked": viridis_masked_filename,
        "combined1": combined1_filename,
        "combined2": combined2_filename
    }

# Routes
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/mask_upload/<filename>')
def mask_file(filename):
    return send_from_directory(app.config['MASK_FOLDER'], filename)

# Main route
@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST' and 'image' in request.files:
        file = request.files['image']
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{file.filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # CNN prediction
        processed_img = preprocess_image(cv2.imread(filepath))
        preds = cnn_model.predict(processed_img)
        class_idx = int(np.argmax(preds, axis=1)[0])
        predicted_class = classes[class_idx]
        confidence = float(preds[0][class_idx])

        # Select template
        if predicted_class == "No_tumor":
            # Only original + viridis full
            img = cv2.imread(filepath)
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            viridis_full = cm.viridis(img_gray / 255.0)
            viridis_full = (viridis_full[:, :, :3] * 255).astype(np.uint8)
            viridis_full_filename = "viridis_full_" + os.path.basename(filepath)
            cv2.imwrite(os.path.join(MASK_FOLDER, viridis_full_filename), viridis_full)

            image_filenames = {
                "original": os.path.basename(filepath),
                "viridis_full": viridis_full_filename
            }
            template_name = 'healthy/result.html'
        else:
            image_filenames = generate_visualizations(filepath)
            template_name = 'tumor/result.html'

        return render_template(
            template_name,
            predicted_class=predicted_class,
            description=descriptions.get(predicted_class, ''),
            confidence=confidence,
            image_filenames=image_filenames
        )

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
