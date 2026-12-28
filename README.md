# Deep-Learning

# Hi, I'm Ankit Saini

Data Analyst, and Data Scientist exploring computer vision, applied deep learning, and data-centric ML workflows.

## Featured Deep Learning Projects

### 1. Multi-Class Skin Disease Classification (`MobileNetV2`)
An end-to-end TensorFlow/Keras image classification pipeline targeting **Chickenpox**, **Measles**, **Monkeypox**, and **Normal** skin images (`224×224×3`) with data augmentation, class weighting, and model export (`SavedModel` & `.keras`).

* **Architecture:** `MobileNetV2` (ImageNet weights) + `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(4, softmax)`
* **Augmentation:** Horizontal flip, rotation, zoom, and contrast adjustments
* **Export & Serving:** Exported `serving_default` SavedModel artifacts, `.keras` checkpoint, and `class_names.json`
* **Key Takeaway (Debugging & Leakage Check):** Early baseline evaluations surfaced dataset/split mismatches and severe class-imbalance collapse (e.g., validation/test reports showing zero support or `0.242` accuracy before proper stratified splitting and two-stage training).

### 2. Data-Centric Dataset Merging & Two-Stage Fine-Tuning (`Dataset_Gabungan`)
A follow-up iteration focused on fixing data quality, auditing overlap via MD5 hashing, and pairing class-weighted transfer learning with partial backbone fine-tuning.

* **Dataset Audit (MD5 Deduplication):**
  * `Dataset_1`: 659 images (`Chickenpox`: 100, `Measles`: 80, `Monkeypox`: 264, `Normal`: 215)
  * `Dataset_2`: 770 images (`Chickenpox`: 107, `Measles`: 91, `Monkeypox`: 279, `Normal`: 293)
  * `Dataset_Gabungan`: 1,429 images (`Chickenpox`: 207, `Measles`: 171, `Monkeypox`: 543, `Normal`: 508)
  * Measured exact file-hash overlap (`D1 ∩ D2 = 0`; `D1 ∩ Gabungan = 654`; `D2 ∩ Gabungan = 765`)
* **Training Strategy:**
  * **Stage 1 (Frozen Base):** 12 epochs, Adam (`3e-4`), `class_weight`, `EarlyStopping` → up to `87.71%` validation accuracy
  * **Stage 2 (Fine-Tuning):** Unfroze the top 30 layers of `MobileNetV2` (keeping `BatchNormalization` frozen), Adam (`1e-5`), 10 epochs → up to `93.85%` validation accuracy
* **Test Set Results (`n = 179`):** **93.3% accuracy** (Macro F1: `0.923`, Weighted F1: `0.934`)
  * `Chickenpox`: Precision `0.833`, Recall `0.962`, F1 `0.893` (n=26)
  * `Measles`: Precision `0.909`, Recall `0.909`, F1 `0.909` (n=22)
  * `Monkeypox`: Precision `0.955`, Recall `0.941`, F1 `0.948` (n=68)
  * `Normal`: Precision `0.967`, Recall `0.921`, F1 `0.943` (n=63)

## Tech Stack
`Python` · `TensorFlow` · `Keras` · `scikit-learn` · `NumPy` · `Pillow` · `OpenCV` · `Matplotlib`

> **Note:** Research/educational prototype—not intended for clinical diagnosis.
