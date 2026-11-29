# SURP 2026 - Computer Vision Pipeline

A real-time computer vision and multimodal perception pipeline featuring YOLO object detection, local SmolVLM2 scene description generation, voice control/interaction, and a PyQt6 interactive GUI.

---

## Features

- **Real-Time Object Detection**: High-performance detection using `YOLOv8m` and `YOLO26m Access` models with Apple Silicon GPU (`mps`) and Apple Neural Engine (`CoreML .mlpackage`) acceleration.
- **Multimodal VLM Scene Understanding**: Combines live camera frames with YOLO object detections using a local [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) Vision-Language Model (`float16`) to generate concise, grounded natural-language scene descriptions.
- **Interactive PyQt6 GUI & XR Display Support**: Fullscreen HUD designed for VITURE glasses and external monitors, featuring live subtitle banners, on-the-fly dual-model switching, keyboard shortcuts, and hands-free voice command recognition.
- **Audio Feedback & Echo-Safe TTS**: Spoken scene announcements (`say`) to audibly provide information to the user.
- **Telemetry, Benchmarking & Recording**: Live per-stage latency logging (camera read, YOLO, overlays, Qt render), rolling FPS statistics (mean, median, σ, min/max) printed per model session.

---

## Project Structure

```text
├── InferenceScripts/
│   ├── inferenceLLMGUI.py   # Main PyQt6 GUI app (CoreML YOLO + local SmolVLM2 + Voice + Telemetry)
│   ├── inferenceLLM.py      # CLI camera stream with YOLO + Moondream Cloud VLM narration
│   └── inferenceNoLLM.py    # Lightweight CLI YOLO-only detection with object count TTS
├── TestingScripts/
│   ├── models.py            # Downloads and caches SmolVLM2-500M weights to local directory
│   ├── export_model.py      # Exports YOLO PyTorch (.pt) weights to CoreML (.mlpackage)
│   └── test.py              # Standalone SmolVLM2 inference & token/sec latency benchmark
├── models/                  # Cached local model weights (git-ignored)
├── webcams/                 # Recorded annotated webcam sessions (git-ignored)
├── requirements.txt         # Python dependencies
└── .gitignore               # Git ignore rules for virtualenvs, models, recordings, and caches
```
