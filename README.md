# AI Perception Project (Project 4)

This project implements a simple **7-step AI inference pipeline** with two perception paths:

- **Path 1: OCR (Optical Character Recognition)**
  - Uses **pytesseract** (Google Tesseract Engine)
  - Includes a preprocessing pipeline (Grayscale → Blur → Otsu threshold)
  - Filters output words using an **80% confidence gatekeeper**
  - Draws green bounding boxes for words with confidence ≥ threshold

- **Path 2: Object Detection**
  - Uses **OpenCV DNN** with **MobileNet-SSD**
  - Includes preprocessing to build the required **4D blob** input
  - Filters detections using an **80% confidence gatekeeper**
  - Draws colored bounding boxes for accepted detections

---

## Project Files

- `index.html`
  - Interactive web UI for selecting a path, uploading an image, configuring parameters, and running the pipeline.
  - Displays pipeline progress and final OCR/detection results.

- `path1_ocr.py`
  - OCR pipeline implementation.

- `path2_detection.py`
  - Object detection pipeline implementation.

- `project4.py`
  - (If used) additional combined script or entry point (present in the folder).

- `images/` and `models/`
  - Expected for running the Python scripts (sample input images and MobileNet-SSD model files).

- `output/`
  - Output directory for annotated images:
    - `ocr_output.png`
    - `ocr_preprocessed.png`
    - `detection_output.jpg`

---

## How the Pipeline Works (7 Steps)

Both paths follow the same conceptual 7-step structure:

1. **Load Input**
2. **Pre-Process**
3. **Load Model / Engine**
4. **Configure** (task-specific)
5. **Inference**
6. **80% Confidence Gatekeeper**
7. **Output** (render results + annotations)

---

## Path 1 — OCR (run `path1_ocr.py`)

### Inputs / Config
- `IMAGE_PATH = "images/sample_invoice.png"`
- `CONFIDENCE_THRESHOLD = 0.80`
- OCR config uses:
  - `--oem 3 --psm 6`

### Preprocessing
- Convert to grayscale
- Gaussian blur
- Apply Otsu thresholding to force **pure black & white**

### Output
- Saves annotated image to:
  - `output/ocr_output.png`
- Also saves preprocessing view to:
  - `output/ocr_preprocessed.png`

---

## Path 2 — Object Detection (run `path2_detection.py`)

### Inputs / Config
- `IMAGE_PATH = "images/detection_sample.jpg"`
- `PROTO_PATH = "models/deploy.prototxt"`
- `MODEL_PATH = "models/mobilenet_iter_73000.caffemodel"`
- `OUTPUT_PATH = "output/detection_output.jpg"`
- `CONFIDENCE_THRESHOLD = 0.80`

### Preprocessing
- Grayscale conversion (for inspection)
- Gaussian blur
- Build MobileNet-SSD **4D blob** with:
  - input size `(300, 300)`
  - scale factor `1/127.5`
  - mean subtraction `(127.5, 127.5, 127.5)`

### Output
- Saves annotated image to:
  - `output/detection_output.jpg`

---

## Running the Web UI

Open:
- `index.html`

Then:
1. Select **OCR** or **Detection**
2. Upload an image (or load the demo)
3. Adjust confidence threshold / OCR PSM
4. Click **RUN PIPELINE**

---

## Notes

- The Python scripts expect required folders (`images/`, `models/`, `output/`) to exist with correct filenames.
- The UI (`index.html`) shows a simulated pipeline visualization and example outputs.

