# 🧠 Brain Tumor AI Diagnosis

A Streamlit-based AI application to **detect and segment brain tumors** from MRI images. Users can upload an MRI image and choose between **Classification** or **Segmentation** models.

---

## Features

- **Classification:** Detects whether a brain tumor is present in an MRI image.  
- **Segmentation:** Generates a mask overlay highlighting tumor regions.  
- **Overlay Visualization:** View the tumor mask overlayed on the original image.  
- **Easy-to-use GUI:** Fully interactive Streamlit interface.

---

## Folder Structure

brain-tumor-app/
├─ app.py
├─ model/
│ ├─ brain_tumor_classifier_improved_v4.keras
│ └─ brain_tumor_segmentation_unet.keras
├─ README.md

> ⚠️ Make sure the `model` folder contains both `.keras` files. For large model files (>50MB), Git LFS is recommended.

---

## Installation

1. **Clone the repository:**

```bash
git clone <https://github.com/Sant0s3/Brain-Tumor-classification-Segmentation>
cd brain-tumor-app
python -m venv venv
venv\Scripts\activate
source venv/bin/activate
pip install -r requirements.txt
