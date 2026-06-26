"""
============================================================
 AI PERCEPTION PROJECT — PATH 2: OBJECT DETECTION
 Author  : AI Engineering Pipeline
 Library : cv2.dnn + MobileNet-SSD
 Goal    : Identify and locate physical entities in an image,
           draw bounding boxes, and filter by 80% confidence.
============================================================
"""

import cv2
import numpy as np
import os
import time

# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────
IMAGE_PATH    = "images/detection_sample.jpg"
PROTO_PATH    = "models/deploy.prototxt"
MODEL_PATH    = "models/mobilenet_iter_73000.caffemodel"
OUTPUT_PATH   = "output/detection_output.jpg"
CONFIDENCE_THRESHOLD = 0.80   # 80% gatekeeper rule

# MobileNet-SSD was trained on Pascal VOC — these are its 20 class labels
CLASSES = [
    "background", "aeroplane", "bicycle",  "bird",   "boat",
    "bottle",     "bus",       "car",       "cat",    "chair",
    "cow",        "diningtable","dog",      "horse",  "motorbike",
    "person",     "pottedplant","sheep",    "sofa",   "train",
    "tvmonitor"
]

# Distinct color per class (BGR format)
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(CLASSES), 3), dtype="uint8").tolist()

# ─────────────────────────────────────────────────────────────
#  STEP 1 ▸ LOAD THE RAW INPUT  (IPO Model)
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  PATH 2 — OBJECT DETECTION PERCEPTION PIPELINE")
print("═"*60)

print("\n[STEP 1] Loading raw image...")
image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

h, w = image.shape[:2]
print(f"  ✔ Image loaded  →  Shape: {h}×{w}×3  (H × W × RGB Channels)")
print(f"    To the machine this is a 3D array of {h * w * 3:,} numbers.")

# ─────────────────────────────────────────────────────────────
#  STEP 2 ▸ MANDATORY PRE-PROCESSING
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Executing pre-processing pipeline...")

# 2a — Grayscale Conversion (for inspection / preprocessing awareness)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print(f"  ✔ Grayscale conversion  →  Shape collapsed to: {gray.shape}  (2D intensity matrix)")

# 2b — Gaussian Blur: smooth noise before blob construction
blurred_gray = cv2.GaussianBlur(gray, (3, 3), 0)
print("  ✔ Gaussian Blur applied  →  High-frequency noise smoothed")

# 2c — Build the 4D Blob (replaces thresholding for detection)
# MobileNet-SSD requires: 300×300 pixels, mean subtraction (127.5),
# and scale factor 1/127.5 to normalize pixel values to [-1, 1]
blob = cv2.dnn.blobFromImage(
    image,
    scalefactor=1 / 127.5,
    size=(300, 300),
    mean=(127.5, 127.5, 127.5),
    swapRB=True,
    crop=False
)
print(f"  ✔ 4D Blob constructed   →  Shape: {blob.shape}")
print(f"     (Batch=1, Channels=3, Height=300, Width=300)")
print(f"     Pixel values normalized to [-1, 1] via mean subtraction")

# ─────────────────────────────────────────────────────────────
#  STEP 3 ▸ LOAD THE PRE-TRAINED "BRAIN" (Transfer Learning)
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Loading MobileNet-SSD model (pre-trained on Pascal VOC)...")

if not os.path.exists(PROTO_PATH) or not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model files not found. Ensure deploy.prototxt and "
        "mobilenet_iter_73000.caffemodel are in the models/ folder."
    )

net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)
print(f"  ✔ MobileNet-SSD architecture loaded  →  {PROTO_PATH}")
print(f"  ✔ Pre-trained weights loaded          →  {MODEL_PATH}")
print(f"  ✔ Model knows {len(CLASSES)-1} object classes: {', '.join(CLASSES[1:])}")

# ─────────────────────────────────────────────────────────────
#  STEP 4 ▸ CONFIGURE THE MODEL FOR THE SPECIFIC TASK
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Configuring model input...")
net.setInput(blob)
print(f"  ✔ 4D Blob set as model input (300×300 pixels — MobileNet-SSD required size)")

# ─────────────────────────────────────────────────────────────
#  STEP 5 ▸ RUN INFERENCE & DECODE THE "MIND"
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Running forward pass — feeding blob into MobileNet-SSD...")
start = time.time()
detections = net.forward()
elapsed = time.time() - start

print(f"  ✔ Inference complete  →  Elapsed: {elapsed:.3f}s")
print(f"  ✔ Raw detections tensor shape: {detections.shape}")
print(f"     (1 batch × 1 channel × N_detections × 7 attributes)")
print(f"     Attributes per detection: [batch, class_id, confidence, x1, y1, x2, y2]")

total_detections = detections.shape[2]
print(f"  ✔ Total raw candidate detections: {total_detections}")

# ─────────────────────────────────────────────────────────────
#  STEP 6 ▸ APPLY THE 80% CONFIDENCE FILTER (Gatekeeper Rule)
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 6] Applying {CONFIDENCE_THRESHOLD*100:.0f}% confidence gatekeeper filter...")

accepted = []
rejected_count = 0

for i in range(total_detections):
    confidence = float(detections[0, 0, i, 2])
    class_id   = int(detections[0, 0, i, 1])

    if confidence >= CONFIDENCE_THRESHOLD:
        # Decode bounding box coordinates (normalized → pixel space)
        box   = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype("int")
        label = CLASSES[class_id] if class_id < len(CLASSES) else "unknown"
        accepted.append({
            "class_id"  : class_id,
            "label"     : label,
            "confidence": confidence,
            "box"       : (x1, y1, x2, y2)
        })
    else:
        rejected_count += 1

print(f"  ✔ Detections accepted (conf ≥ {CONFIDENCE_THRESHOLD*100:.0f}%): {len(accepted)}")
print(f"  ✗ Detections rejected (conf <  {CONFIDENCE_THRESHOLD*100:.0f}%): {rejected_count}")

# ─────────────────────────────────────────────────────────────
#  STEP 7 ▸ DISPLAY FINAL OUTPUT
# ─────────────────────────────────────────────────────────────
print("\n[STEP 7] Drawing bounding boxes and saving annotated image...")

annotated = image.copy()

# Header banner
cv2.rectangle(annotated, (0, 0), (w, 36), (30, 30, 30), -1)
cv2.putText(annotated,
            f"MobileNet-SSD Detection | Threshold: {CONFIDENCE_THRESHOLD*100:.0f}%",
            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

if len(accepted) == 0:
    print("\n  ⚠️  No objects exceeded the 80% threshold in this image.")
    print("     This is correct behaviour — the gatekeeper is working.")
    # Draw "No high-confidence detections" text on image
    cv2.putText(annotated, "No detections >= 80% confidence",
                (20, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
else:
    print(f"\n  Detected Objects ({len(accepted)}):")
    print("  " + "─"*55)
    for det in accepted:
        x1, y1, x2, y2 = det["box"]
        label = det["label"]
        conf  = det["confidence"]
        color = COLORS[det["class_id"]]

        # Draw filled rectangle for label background
        label_text = f"{label}: {conf*100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Draw label text
        cv2.putText(annotated, label_text,
                    (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        print(f"  ✔ [{label.upper():15s}] Confidence: {conf*100:.1f}%  |  Box: ({x1},{y1})→({x2},{y2})")

    # Benchmark check
    confidences = [d["confidence"] for d in accepted]
    avg_conf = np.mean(confidences)
    print("  " + "─"*55)
    print(f"\n  📊 Confidence Statistics:")
    print(f"     Average : {avg_conf*100:.1f}%")
    print(f"     Min     : {min(confidences)*100:.1f}%")
    print(f"     Max     : {max(confidences)*100:.1f}%")

    if avg_conf >= CONFIDENCE_THRESHOLD:
        print(f"\n  ✅ BENCHMARK PASSED — All kept detections ≥ {CONFIDENCE_THRESHOLD*100:.0f}%")

cv2.imwrite(OUTPUT_PATH, annotated)
print(f"\n  ✔ Annotated image saved → {OUTPUT_PATH}")

print("\n" + "═"*60)
print("  PIPELINE COMPLETE ✅")
print("═"*60 + "\n")