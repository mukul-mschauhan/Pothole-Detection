# Pothole-Detection
# 🚗 End-to-End Case Study: Pothole & Road Hazard Detection
### Train YOLOv8 → Export ONNX → Deploy Live Web App

---

## 🎯 What We're Building

A **road hazard detection system** that:
- Detects **potholes, cracks, and road damage** from images
- Users can **upload a photo from any device**
- Returns **bounding boxes + confidence scores**
- Accessible via a **public web link** (no code needed to test)

**Real-world use case:** Self-driving cars use exactly this pipeline to detect road hazards in real-time before a human even notices them.

```
📸 Photo Upload
      │
      ▼
 YOLOv8 Model (ONNX)
      │
      ▼
 Bounding Boxes on Image
      │
      ▼
 🌐 Live at: https://your-app.hf.space
```

---

## 🗂️ Project Structure

```
pothole-detector/
├── 📁 model/
│   ├── train.py              # Train YOLOv8 on dataset
│   ├── export_onnx.py        # Export to ONNX format
│   └── best.onnx             # Your trained model (generated)
│
├── 📁 api/
│   ├── app.py                # FastAPI backend
│   ├── inference.py          # ONNX inference logic
│   └── templates/
│       └── index.html        # Web frontend (drag & drop)
│
├── 📁 deploy/
│   ├── Dockerfile            # For GCP / Docker deployment
│   ├── requirements.txt      # Python dependencies
│   └── app_hf.py            # Hugging Face Spaces version
│
└── README.md
```

---

## 📦 Step 0: Install Everything

```bash
# Core tools
pip install ultralytics          # YOLOv8 (training + inference)
pip install onnxruntime          # Run ONNX models
pip install fastapi uvicorn      # Web server
pip install python-multipart     # File uploads
pip install pillow numpy opencv-python

# For Hugging Face Spaces deployment
pip install gradio               # Simple web UI (1 file deployment!)
```

---

## 🗄️ Step 1: Get the Dataset

We use the **RDD2022 (Road Damage Dataset)** — free, well-labeled, perfect for this.

### Option A: Roboflow (Easiest — 3 lines of code)

```python
# dataset_download.py
from roboflow import Roboflow

# Sign up free at roboflow.com, get your API key
rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("roboflow-universe-projects").project("road-damage-detection-nqmzq")
dataset = project.version(1).download("yolov8")

print("✅ Dataset downloaded!")
print("Structure: dataset/train/, dataset/valid/, dataset/test/")
```

### Option B: Manual Download (No signup needed)

```bash
# Download directly
wget https://github.com/sekilab/RoadDamageDetector/releases/download/dataset3.0/RDD2022_all_countries.tar.gz
tar -xzf RDD2022_all_countries.tar.gz

# The dataset has 4 classes:
# D00 = Longitudinal Crack
# D10 = Transverse Crack  
# D20 = Alligator Crack (worst kind)
# D40 = Pothole
```

### Dataset YAML Config

```yaml
# dataset/data.yaml
path: ./dataset          # Root path
train: train/images      # Training images
val: valid/images        # Validation images
test: test/images        # Test images

nc: 4                    # Number of classes
names:
  0: longitudinal_crack
  1: transverse_crack
  2: alligator_crack
  3: pothole
```

---

## 🏋️ Step 2: Train YOLOv8

This is the simplest part. YOLOv8 handles everything automatically.

```python
# model/train.py
from ultralytics import YOLO

# ─── CHOOSE YOUR MODEL SIZE ───────────────────────────────────
# yolov8n  = nano   (fastest, smallest, good for mobile/edge)
# yolov8s  = small  (good balance)
# yolov8m  = medium (more accurate)
# yolov8l  = large  (best accuracy, needs GPU)
# yolov8x  = xlarge (best of best)

# Start with pre-trained weights on COCO (transfer learning)
model = YOLO("yolov8s.pt")   # Downloads automatically

# ─── TRAIN ────────────────────────────────────────────────────
results = model.train(
    data="dataset/data.yaml",   # Your dataset config
    epochs=50,                   # Number of training rounds
    imgsz=640,                   # Image size (YOLOv8 default)
    batch=16,                    # Images per batch
    name="pothole_detector",     # Run name
    project="runs/train",        # Save location
    patience=10,                 # Stop if no improvement for 10 epochs
    device=0,                    # GPU (0) or 'cpu'
    
    # Data augmentation (makes model more robust)
    flipud=0.1,                  # Flip vertically 10% of the time
    fliplr=0.5,                  # Flip horizontally 50%
    mosaic=1.0,                  # Mosaic augmentation
    degrees=5.0,                 # Random rotation ±5°
)

print("✅ Training complete!")
print(f"Best model saved to: runs/train/pothole_detector/weights/best.pt")
```

### What You'll See During Training

```
Epoch    GPU_mem   box_loss   cls_loss   dfl_loss   Instances   Size
  1/50    2.14G     1.523      2.891      1.432         28       640
  2/50    2.14G     1.412      2.634      1.398         31       640
  ...
 50/50    2.14G     0.891      1.203      1.021         25       640

Results saved to runs/train/pothole_detector/
mAP50: 0.743    ← 74.3% accuracy (good for road detection!)
mAP50-95: 0.412
```

### Evaluate Your Model

```python
# model/evaluate.py
from ultralytics import YOLO

model = YOLO("runs/train/pothole_detector/weights/best.pt")

# Run on test set
metrics = model.val(data="dataset/data.yaml", split="test")

print(f"mAP50:     {metrics.box.map50:.3f}")    # Main accuracy metric
print(f"mAP50-95:  {metrics.box.map:.3f}")      # Stricter metric
print(f"Precision: {metrics.box.p:.3f}")
print(f"Recall:    {metrics.box.r:.3f}")

# Quick visual test on a single image
results = model.predict("test_road.jpg", save=True, conf=0.4)
# Saves to: runs/predict/exp/test_road.jpg (with boxes drawn!)
```

---

## 📤 Step 3: Export to ONNX

```python
# model/export_onnx.py
from ultralytics import YOLO

model = YOLO("runs/train/pothole_detector/weights/best.pt")

# Export to ONNX
model.export(
    format="onnx",
    imgsz=640,
    dynamic=True,        # Allow variable batch sizes
    simplify=True,       # Optimize the graph
    opset=17             # ONNX version
)

# File saved as: runs/train/pothole_detector/weights/best.onnx
print("✅ Exported to ONNX!")

# Verify it works
import onnxruntime as ort
session = ort.InferenceSession("runs/train/pothole_detector/weights/best.onnx")
print(f"Input shape:  {session.get_inputs()[0].shape}")
print(f"Output shape: {session.get_outputs()[0].shape}")
```

---

## ⚙️ Step 4: ONNX Inference Engine

```python
# api/inference.py
import onnxruntime as ort
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

CLASS_NAMES = ["Longitudinal Crack", "Transverse Crack", "Alligator Crack", "Pothole"]

# Color for each class (R, G, B)
CLASS_COLORS = {
    0: (255, 165, 0),    # Orange - Longitudinal
    1: (255, 255, 0),    # Yellow - Transverse
    2: (255, 0, 0),      # Red    - Alligator (dangerous!)
    3: (0, 128, 255),    # Blue   - Pothole
}

class PotholeDetector:
    def __init__(self, model_path: str):
        # Load ONNX model
        self.session = ort.InferenceSession(
            model_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.img_size = 640
        print(f"✅ Model loaded: {model_path}")

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize + normalize image for YOLOv8"""
        # Save original size for scaling boxes back
        self.orig_w, self.orig_h = image.size
        
        # Resize to 640x640
        img = image.resize((self.img_size, self.img_size))
        img = np.array(img).astype(np.float32)
        
        # Normalize 0-255 → 0-1
        img /= 255.0
        
        # HWC → CHW (Height,Width,Channel → Channel,Height,Width)
        img = img.transpose(2, 0, 1)
        
        # Add batch dimension: (C,H,W) → (1,C,H,W)
        img = np.expand_dims(img, axis=0)
        
        return img

    def postprocess(self, outputs: np.ndarray, conf_threshold: float = 0.4):
        """Convert raw ONNX output to list of detections"""
        # YOLOv8 output shape: (1, 8, 8400)
        # 8 = [x_center, y_center, width, height, class0_conf, class1_conf, ...]
        predictions = outputs[0][0].T   # → (8400, 8)
        
        detections = []
        for pred in predictions:
            x_c, y_c, w, h = pred[:4]
            class_scores = pred[4:]
            
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])
            
            if confidence < conf_threshold:
                continue
            
            # Convert from normalized (0-1) to pixel coordinates
            x1 = int((x_c - w/2) * self.orig_w / self.img_size * self.img_size)
            y1 = int((y_c - h/2) * self.orig_h / self.img_size * self.img_size)
            x2 = int((x_c + w/2) * self.orig_w / self.img_size * self.img_size)
            y2 = int((y_c + h/2) * self.orig_h / self.img_size * self.img_size)
            
            # Scale boxes to original image size
            scale_x = self.orig_w / self.img_size
            scale_y = self.orig_h / self.img_size
            x1 = int((x_c - w/2) * self.orig_w)
            y1 = int((y_c - h/2) * self.orig_h)
            x2 = int((x_c + w/2) * self.orig_w)
            y2 = int((y_c + h/2) * self.orig_h)
            
            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "confidence": round(confidence, 3),
                "bbox": [x1, y1, x2, y2]
            })
        
        # Non-Maximum Suppression (remove duplicate boxes)
        detections = self._nms(detections)
        return detections

    def _nms(self, detections: list, iou_threshold: float = 0.5) -> list:
        """Remove overlapping boxes, keep the best one"""
        if not detections:
            return []
        
        # Sort by confidence (highest first)
        detections = sorted(detections, key=lambda x: x["confidence"], reverse=True)
        
        keep = []
        while detections:
            best = detections.pop(0)
            keep.append(best)
            detections = [
                d for d in detections
                if self._iou(best["bbox"], d["bbox"]) < iou_threshold
            ]
        return keep

    def _iou(self, box1, box2) -> float:
        """Calculate Intersection over Union between two boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
        area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0

    def draw_boxes(self, image: Image.Image, detections: list) -> Image.Image:
        """Draw colored bounding boxes on the image"""
        draw = ImageDraw.Draw(image)
        
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = CLASS_COLORS[det["class_id"]]
            label = f"{det['class_name']} {det['confidence']:.0%}"
            
            # Draw box (3px thick)
            for i in range(3):
                draw.rectangle([x1-i, y1-i, x2+i, y2+i], outline=color)
            
            # Draw label background
            draw.rectangle([x1, y1-20, x1+len(label)*7, y1], fill=color)
            draw.text((x1+3, y1-18), label, fill=(255, 255, 255))
        
        return image

    def detect(self, image: Image.Image, conf_threshold: float = 0.4):
        """Full pipeline: image → detections + annotated image"""
        # 1. Preprocess
        input_tensor = self.preprocess(image)
        
        # 2. Run ONNX inference
        outputs = self.session.run(None, {self.input_name: input_tensor})
        
        # 3. Postprocess
        detections = self.postprocess(outputs, conf_threshold)
        
        # 4. Draw boxes
        annotated = self.draw_boxes(image.copy(), detections)
        
        return annotated, detections
```

---

## 🌐 Step 5: FastAPI Backend

```python
# api/app.py
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import io
from PIL import Image
from inference import PotholeDetector

app = FastAPI(title="🚗 Pothole Detector")

# Load model once at startup
detector = PotholeDetector("model/best.onnx")

# Serve the HTML page at the root
@app.get("/", response_class=HTMLResponse)
def home():
    with open("templates/index.html") as f:
        return f.read()

# Health check
@app.get("/health")
def health():
    return {"status": "ok", "model": "pothole_yolov8_onnx"}

# Main detection endpoint
@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = Form(default=0.4)
):
    # Read uploaded image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # Run detection
    annotated_image, detections = detector.detect(image, conf_threshold=confidence)
    
    # Return annotated image as JPEG
    buf = io.BytesIO()
    annotated_image.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    
    return StreamingResponse(
        buf,
        media_type="image/jpeg",
        headers={
            "X-Detections": str(len(detections)),
            "X-Detection-Summary": str([d["class_name"] for d in detections])
        }
    )

# Run with: uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## 🎨 Step 6: Web Frontend (Drag & Drop UI)

```html
<!-- api/templates/index.html -->
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>🚗 Road Hazard Detector</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Segoe UI', sans-serif;
            background: #0f0f1a;
            color: #e0e0ff;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 40px 20px;
        }

        h1 { font-size: 2.2rem; margin-bottom: 8px; }
        .subtitle { color: #888; margin-bottom: 40px; }

        .upload-zone {
            width: 100%;
            max-width: 600px;
            border: 2px dashed #4a4a8a;
            border-radius: 16px;
            padding: 60px 30px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            background: #16162a;
        }
        .upload-zone:hover, .upload-zone.drag-over {
            border-color: #6c63ff;
            background: #1e1e3a;
        }
        .upload-icon { font-size: 3rem; margin-bottom: 12px; }

        .confidence-control {
            margin: 20px 0;
            display: flex;
            align-items: center;
            gap: 12px;
        }
        input[type="range"] { width: 200px; accent-color: #6c63ff; }

        .btn {
            background: #6c63ff;
            color: white;
            border: none;
            padding: 12px 32px;
            border-radius: 8px;
            font-size: 1rem;
            cursor: pointer;
            margin-top: 16px;
            transition: background 0.2s;
        }
        .btn:hover { background: #574fd6; }
        .btn:disabled { background: #444; cursor: default; }

        .result-section {
            margin-top: 40px;
            width: 100%;
            max-width: 800px;
            display: none;
        }
        .result-section.visible { display: block; }

        .result-image { width: 100%; border-radius: 12px; }

        .detections-list {
            margin-top: 16px;
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }

        .badge {
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .badge-0 { background: rgba(255,165,0,0.2); color: #ffa500; border: 1px solid #ffa500; }
        .badge-1 { background: rgba(255,255,0,0.2); color: #ffff00; border: 1px solid #ffff00; }
        .badge-2 { background: rgba(255,0,0,0.2); color: #ff6666; border: 1px solid #ff6666; }
        .badge-3 { background: rgba(0,128,255,0.2); color: #4d9fff; border: 1px solid #4d9fff; }

        .spinner { display: none; font-size: 1.5rem; margin-top: 20px; }
        .spinner.visible { display: block; }
    </style>
</head>
<body>

    <h1>🚗 Road Hazard Detector</h1>
    <p class="subtitle">Upload a road photo. YOLOv8 ONNX will detect potholes & cracks.</p>

    <div class="upload-zone" id="dropZone">
        <div class="upload-icon">📸</div>
        <p>Drag & drop an image, or click to browse</p>
        <input type="file" id="fileInput" accept="image/*" hidden>
    </div>

    <div class="confidence-control">
        <label>Confidence:</label>
        <input type="range" id="confidence" min="10" max="90" value="40">
        <span id="confValue">40%</span>
    </div>

    <button class="btn" id="detectBtn" disabled>🔍 Detect Hazards</button>

    <div class="spinner" id="spinner">⚙️ Running ONNX inference...</div>

    <div class="result-section" id="results">
        <h2>Detection Result</h2>
        <img class="result-image" id="resultImage" alt="Detection result">
        <div class="detections-list" id="detectionsList"></div>
    </div>

    <script>
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        const detectBtn = document.getElementById('detectBtn');
        const spinner = document.getElementById('spinner');
        const results = document.getElementById('results');
        const resultImage = document.getElementById('resultImage');
        const detectionsList = document.getElementById('detectionsList');
        const confSlider = document.getElementById('confidence');
        const confValue = document.getElementById('confValue');

        let selectedFile = null;

        const classNames = ['Longitudinal Crack', 'Transverse Crack', 'Alligator Crack', 'Pothole'];

        // Drag & drop
        dropZone.addEventListener('click', () => fileInput.click());
        dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
        dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
        dropZone.addEventListener('drop', e => {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            handleFile(e.dataTransfer.files[0]);
        });
        fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

        // Confidence slider
        confSlider.addEventListener('input', () => confValue.textContent = confSlider.value + '%');

        function handleFile(file) {
            if (!file) return;
            selectedFile = file;
            detectBtn.disabled = false;
            
            // Show preview in drop zone
            const reader = new FileReader();
            reader.onload = e => {
                dropZone.innerHTML = `<img src="${e.target.result}" style="max-height:200px; border-radius:8px;">`;
            };
            reader.readAsDataURL(file);
        }

        // Run detection
        detectBtn.addEventListener('click', async () => {
            if (!selectedFile) return;

            detectBtn.disabled = true;
            spinner.classList.add('visible');
            results.classList.remove('visible');

            const formData = new FormData();
            formData.append('file', selectedFile);
            formData.append('confidence', confSlider.value / 100);

            try {
                const response = await fetch('/detect', { method: 'POST', body: formData });
                
                // Show annotated image
                const blob = await response.blob();
                resultImage.src = URL.createObjectURL(blob);

                // Show detection badges
                const summary = response.headers.get('X-Detection-Summary') || '[]';
                const count = response.headers.get('X-Detections') || '0';
                
                detectionsList.innerHTML = `<span style="color:#aaa">${count} detections: </span>`;

                // Parse detection names and create badges
                const names = summary.replace(/[\[\]']/g, '').split(',').map(s => s.trim()).filter(Boolean);
                const classMap = {
                    'Longitudinal Crack': 'badge-0',
                    'Transverse Crack': 'badge-1',
                    'Alligator Crack': 'badge-2',
                    'Pothole': 'badge-3'
                };
                names.forEach(name => {
                    const badge = document.createElement('span');
                    badge.className = `badge ${classMap[name] || 'badge-3'}`;
                    badge.textContent = name;
                    detectionsList.appendChild(badge);
                });

                results.classList.add('visible');
            } catch (err) {
                alert('Detection failed: ' + err.message);
            } finally {
                detectBtn.disabled = false;
                spinner.classList.remove('visible');
            }
        });
    </script>
</body>
</html>
```

---

## 🚀 Step 7: Deployment — 3 Options

---

### Option A: Hugging Face Spaces ✅ (RECOMMENDED — Free, 5 mins)

Hugging Face Spaces gives you a **free public URL** instantly. No credit card.

```python
# deploy/app_hf.py  ← This is the ENTIRE deployment, 1 file!
import gradio as gr
import numpy as np
from PIL import Image
import sys
sys.path.append("../api")
from inference import PotholeDetector

# Load model
detector = PotholeDetector("model/best.onnx")

def detect_hazards(image: np.ndarray, confidence: float):
    """Gradio calls this function automatically"""
    pil_image = Image.fromarray(image)
    annotated, detections = detector.detect(pil_image, conf_threshold=confidence)
    
    # Build summary text
    if not detections:
        summary = "✅ No hazards detected — road looks clear!"
    else:
        lines = [f"⚠️ Found {len(detections)} hazard(s):\n"]
        for d in detections:
            lines.append(f"  • {d['class_name']} ({d['confidence']:.0%} confidence)")
        summary = "\n".join(lines)
    
    return np.array(annotated), summary

# Build the UI
demo = gr.Interface(
    fn=detect_hazards,
    inputs=[
        gr.Image(label="📸 Upload Road Photo", type="numpy"),
        gr.Slider(0.1, 0.9, value=0.4, label="Confidence Threshold")
    ],
    outputs=[
        gr.Image(label="🔍 Detection Result"),
        gr.Textbox(label="📋 Summary", lines=6)
    ],
    title="🚗 Road Hazard Detector",
    description="Upload a road photo to detect potholes, cracks, and road damage using YOLOv8 ONNX.",
    examples=[
        ["examples/pothole1.jpg", 0.4],
        ["examples/crack1.jpg", 0.5],
    ],
    theme=gr.themes.Soft()
)

demo.launch()
```

**Deploy in 3 commands:**

```bash
# 1. Create a new Space at huggingface.co/new-space
#    Select: Gradio | Python | Free CPU

# 2. Upload your files
git clone https://huggingface.co/spaces/YOUR_USERNAME/pothole-detector
cp deploy/app_hf.py pothole-detector/app.py
cp model/best.onnx pothole-detector/model/best.onnx
cp api/inference.py pothole-detector/inference.py

# 3. Push
cd pothole-detector
git add . && git commit -m "Deploy pothole detector"
git push

# ✅ Your app is live at:
# https://huggingface.co/spaces/YOUR_USERNAME/pothole-detector
```

**requirements.txt for HF Spaces:**

```
gradio==4.7.1
onnxruntime==1.16.3
Pillow==10.1.0
numpy==1.26.2
```

---

### Option B: GCP Cloud Run (Professional — Pay per use)

```bash
# Step 1: Build Docker image
docker build -t pothole-detector .

# Step 2: Tag for Google Container Registry
docker tag pothole-detector gcr.io/YOUR_PROJECT_ID/pothole-detector:v1

# Step 3: Push to GCR
docker push gcr.io/YOUR_PROJECT_ID/pothole-detector:v1

# Step 4: Deploy to Cloud Run
gcloud run deploy pothole-detector \
  --image gcr.io/YOUR_PROJECT_ID/pothole-detector:v1 \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \   # Public access
  --memory 1Gi \
  --cpu 2

# ✅ Cloud Run gives you a URL like:
# https://pothole-detector-xxxxxxxx-uc.a.run.app
```

**Dockerfile for GCP:**

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api/ .
COPY model/best.onnx model/best.onnx
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
```

---

### Option C: Local Testing (No deployment, instant)

```bash
# Just run locally
cd api
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Open browser: http://localhost:8000
# Share with ngrok for a temporary public URL:
ngrok http 8000
# → https://abc123.ngrok.io  (shareable link!)
```

---

## 🧪 Step 8: Test Your Deployed App

```python
# test_deployed_app.py
import requests

# ─── Test FastAPI version ──────────────────────
API_URL = "https://pothole-detector-xxxxxxxx-uc.a.run.app"  # Your URL

with open("test_road.jpg", "rb") as f:
    response = requests.post(
        f"{API_URL}/detect",
        files={"file": ("road.jpg", f, "image/jpeg")},
        data={"confidence": "0.4"}
    )

# Save the result
with open("result.jpg", "wb") as f:
    f.write(response.content)

print(f"Detections: {response.headers.get('X-Detections')}")
print(f"Classes: {response.headers.get('X-Detection-Summary')}")
print(f"Result saved to result.jpg")
```

---

## 📊 What's Happening Under the Hood

```
User uploads road.jpg (3MB JPEG)
           │
           ▼
    FastAPI receives file
           │
           ▼
    PIL reads image → RGB array
           │
           ▼
    Resize to 640×640
    Normalize pixels 0→1
    Reshape to (1, 3, 640, 640)
           │
           ▼
    ONNX Runtime runs YOLOv8
    (Processes 8400 candidate boxes)
           │
           ▼
    Filter by confidence > 0.4
    Run NMS (remove duplicates)
           │
           ▼
    Draw boxes on original image
           │
           ▼
    Return JPEG to browser
    (Total time: ~150ms on CPU)
```

---

## 🔑 Key Concepts Summary

| Term | What it Means Simply |
|---|---|
| **YOLOv8** | The AI brain — looks at image, finds objects |
| **ONNX** | Converts the brain into a universal format |
| **ONNX Runtime** | Engine that runs the brain very fast |
| **FastAPI** | Receptionist — takes HTTP requests, returns results |
| **Gradio** | One-file web UI wrapper — instant public demo |
| **Docker** | Box that contains everything — runs anywhere |
| **Cloud Run** | Google's service — runs your Docker box, charges per request |
| **HF Spaces** | Free hosting — perfect for demos and sharing |

---

## 🎯 Performance Numbers (Real World)

| Metric | Value |
|---|---|
| Model size (ONNX) | ~22 MB |
| Inference time (CPU) | ~120-180ms |
| Inference time (GPU) | ~15-25ms |
| Supported image formats | JPG, PNG, WEBP, BMP |
| Max recommended image size | 4000×3000px |
| mAP50 on road damage dataset | ~0.72-0.78 |

---

*Built with YOLOv8 (Ultralytics), ONNX Runtime, FastAPI, Gradio | Python 3.10+*
