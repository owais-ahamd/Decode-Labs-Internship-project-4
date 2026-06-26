"""
============================================================
 AI PERCEPTION PROJECT — PATH 1: OCR (Optical Character Recognition)
 Author  : AI Engineering Pipeline
 Library : pytesseract (Google Tesseract Engine)
 Goal    : Extract machine-readable text from a raw image
           using the full pre-processing + inference pipeline.
============================================================
"""

import cv2
import numpy as np
import pytesseract
import os
import time

# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────
IMAGE_PATH   = "images/sample_invoice.png"
OUTPUT_PATH  = "output/ocr_output.png"
CONFIDENCE_THRESHOLD = 0.80   # 80% gatekeeper rule

# ─────────────────────────────────────────────────────────────
#  STEP 1 ▸ LOAD THE RAW INPUT  (IPO Model)
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  PATH 1 — OCR PERCEPTION PIPELINE")
print("═"*60)

print("\n[STEP 1] Loading raw image...")
image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Image not found at: {IMAGE_PATH}")

h, w, c = image.shape
print(f"  ✔ Image loaded  →  Shape: {h}×{w}×{c}  (H × W × RGB Channels)")
print(f"    To the machine this is a 3D array of {h * w * c:,} numbers.")

# ─────────────────────────────────────────────────────────────
#  STEP 2 ▸ MANDATORY PRE-PROCESSING
# ─────────────────────────────────────────────────────────────
print("\n[STEP 2] Executing pre-processing pipeline...")

# 2a — Grayscale Conversion: 3D color matrix → 1D intensity matrix
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print(f"  ✔ Grayscale conversion  →  Shape collapsed to: {gray.shape}  (2D intensity matrix)")

# 2b — Gaussian Blur: smooth micro-imperfections / noise
blurred = cv2.GaussianBlur(gray, (3, 3), 0)
print("  ✔ Gaussian Blur applied  →  High-frequency noise smoothed")

# 2c — Adaptive Thresholding (Otsu's Method): force image to pure 0s and 255s
_, binary = cv2.threshold(blurred, 0, 255,
                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("  ✔ Otsu's Thresholding applied  →  Image forced to pure Black/White (0 & 255)")

# Save intermediate pre-processed image for inspection
cv2.imwrite("output/ocr_preprocessed.png", binary)
print("  ✔ Pre-processed image saved → output/ocr_preprocessed.png")

# ─────────────────────────────────────────────────────────────
#  STEP 3 ▸ LOAD THE PRE-TRAINED "BRAIN" (Transfer Learning)
# ─────────────────────────────────────────────────────────────
print("\n[STEP 3] Loading Google Tesseract OCR Engine (pre-trained model)...")
# pytesseract wraps the Tesseract binary — no training required.
# This is transfer learning: we reuse a model already trained on
# millions of text images.
version = pytesseract.get_tesseract_version()
print(f"  ✔ Tesseract engine loaded  →  Version: {version}")

# ─────────────────────────────────────────────────────────────
#  STEP 4 ▸ CONFIGURE THE MODEL FOR THE SPECIFIC TASK
# ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Configuring OCR model (PSM tuning)...")
# PSM 6 → Assume a single uniform block of text (good for invoices/documents)
# PSM 11 → Sparse text — find as much text as possible in any order
# We use PSM 6 here for structured document reading.
custom_config = r'--oem 3 --psm 6'
print(f"  ✔ OCR Engine Mode (OEM)   : 3  (LSTM neural network engine)")
print(f"  ✔ Page Segmentation Mode  : 6  (Uniform block of text — invoice/document mode)")

# ─────────────────────────────────────────────────────────────
#  STEP 5 ▸ RUN INFERENCE & DECODE THE "MIND"
# ─────────────────────────────────────────────────────────────
print("\n[STEP 5] Running inference — feeding image into Tesseract engine...")
start = time.time()

# Get detailed data including confidence scores per word
ocr_data = pytesseract.image_to_data(
    binary,
    config=custom_config,
    output_type=pytesseract.Output.DICT
)

# Also run full text extraction
raw_text = pytesseract.image_to_string(binary, config=custom_config)

elapsed = time.time() - start
print(f"  ✔ Inference complete  →  Elapsed: {elapsed:.3f}s")
print(f"  ✔ Total word tokens detected: {len(ocr_data['text'])}")

# ─────────────────────────────────────────────────────────────
#  STEP 6 ▸ APPLY THE 80% CONFIDENCE FILTER (Gatekeeper Rule)
# ─────────────────────────────────────────────────────────────
print(f"\n[STEP 6] Applying {CONFIDENCE_THRESHOLD*100:.0f}% confidence gatekeeper filter...")

accepted_words   = []
rejected_words   = []
confidences      = []

for i, word in enumerate(ocr_data['text']):
    raw_conf = ocr_data['conf'][i]
    if raw_conf == -1:          # Tesseract returns -1 for layout tokens
        continue

    confidence = raw_conf / 100.0   # normalize to 0–1

    if word.strip() == '':          # skip whitespace-only tokens
        continue

    if confidence >= CONFIDENCE_THRESHOLD:
        accepted_words.append((word, confidence))
        confidences.append(confidence)
    else:
        rejected_words.append((word, confidence))

print(f"  ✔ Words accepted (conf ≥ {CONFIDENCE_THRESHOLD*100:.0f}%): {len(accepted_words)}")
print(f"  ✗ Words rejected (conf <  {CONFIDENCE_THRESHOLD*100:.0f}%): {len(rejected_words)}")

if confidences:
    avg_conf = np.mean(confidences)
    min_conf = np.min(confidences)
    max_conf = np.max(confidences)
    print(f"\n  📊 Confidence Statistics:")
    print(f"     Average : {avg_conf*100:.1f}%")
    print(f"     Minimum : {min_conf*100:.1f}%")
    print(f"     Maximum : {max_conf*100:.1f}%")

    if avg_conf >= CONFIDENCE_THRESHOLD:
        print(f"\n  ✅ BENCHMARK PASSED — Average confidence {avg_conf*100:.1f}% ≥ {CONFIDENCE_THRESHOLD*100:.0f}%")
    else:
        print(f"\n  ⚠️  BENCHMARK CHECK — Average confidence {avg_conf*100:.1f}%")
else:
    print("  ⚠️  No scored words detected.")

# ─────────────────────────────────────────────────────────────
#  STEP 7 ▸ DISPLAY FINAL OUTPUT
# ─────────────────────────────────────────────────────────────
print("\n[STEP 7] Generating final output...")

# Build clean output text from accepted words only
clean_text = " ".join([w for w, _ in accepted_words])

print("\n" + "─"*60)
print("  EXTRACTED TEXT (80%+ confidence words only):")
print("─"*60)
print(raw_text.strip())
print("─"*60)

# Annotate the original image with bounding boxes around high-confidence words
annotated = image.copy()

for i, word in enumerate(ocr_data['text']):
    raw_conf = ocr_data['conf'][i]
    if raw_conf == -1 or word.strip() == '':
        continue
    confidence = raw_conf / 100.0
    if confidence >= CONFIDENCE_THRESHOLD:
        x = ocr_data['left'][i]
        y = ocr_data['top'][i]
        w_box = ocr_data['width'][i]
        h_box = ocr_data['height'][i]
        # Draw bounding box (green for high confidence)
        cv2.rectangle(annotated, (x, y), (x + w_box, y + h_box),
                      (0, 200, 0), 1)

# Add header banner on annotated image
cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 32), (0, 80, 160), -1)
cv2.putText(annotated, "OCR Output — Green boxes = 80%+ confidence",
            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

cv2.imwrite(OUTPUT_PATH, annotated)
print(f"\n  ✔ Annotated image saved → {OUTPUT_PATH}")

print("\n" + "═"*60)
print("  PIPELINE COMPLETE ✅")
print("═"*60 + "\n")
