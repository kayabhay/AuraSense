# 🌟 AuraSense - Real-Time Facial Emotion Detection System

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=00b48a)](https://fastapi.tiangolo.com)
[![YOLOv11](https://img.shields.io/badge/YOLOv11-Ultralytics-FF6C37?style=for-the-badge&logo=yolo&logoColor=white)](https://docs.ultralytics.com)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Docker](https://img.shields.io/badge/Docker-Container-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)

AuraSense is a modern, high-performance facial emotion analytics system powered by a fine-tuned **YOLOv11** object detection model and a asynchronous **FastAPI** web server. The project features a stunning glassmorphic dark-mode dashboard for real-time webcam frame streaming, snapshot classification, and static image analysis.

---

## ✨ Features

- **YOLOv11 Engine**: Real-time facial expression and emotion inference.
- **Asynchronous FastAPI Backend**: Responsive REST endpoints for batch uploads and high-frequency webcam frames.
- **Glassmorphic UI**: High-end user interface utilizing frosted backgrounds, CSS radial gradient orbs, and modern typography (`Outfit` & `Inter`).
- **Interactive Metrics**: Live analytics showing visual confidence percentage bars for each parsed face and label.
- **Local CLI Utility**: Fast validation script to perform local emotion inference directly from the terminal.
- **Docker Ready**: Fully containerized and optimized docker setup for immediate cross-platform deployments.

---

## 📂 Project Architecture

```text
AuraSense/
├── src/
│   ├── __init__.py          # Exposes package interface
│   ├── config.py            # Model parameters and server configurations
│   ├── detector.py          # YOLO model wrapper and frame drawing logic
│   ├── schemas.py           # FastAPI request and response validation schemas
│   └── helper.py            # Image decoding and parsing helpers
├── static/
│   ├── style.css            # Dark mode glassmorphic UI stylesheet
│   └── script.js            # Frontend canvas handling & API requests
├── templates/
│   └── index.html           # Main dashboard template
├── main.py                  # API Server entry point
├── demo_inference.py        # Command-line testing script
├── best.pt                  # Pre-trained YOLOv11 weights
├── AuraSense_Model_Training.ipynb # Jupyter notebook documenting model training
├── Dockerfile               # Production container config
├── setup.py                 # Package setup and editable installation
├── requirements.txt         # Project package requirements
└── README.md                # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisite Setup

Ensure you have **Python 3.10** or higher installed. Create a clean virtual environment and activate it:

```bash
# Create the virtual environment
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\activate

# Activate on macOS/Linux (Bash/zsh)
source venv/bin/activate
```

### 2. Install Dependencies

Install the requirements and set up the local package in editable mode:

```bash
pip install -r requirements.txt
```

---

## 💻 Running the System

### Option A: Launch the Web Dashboard

Start the FastAPI application server:

```bash
python main.py
```

Open your web browser and navigate to:
👉 **[http://localhost:8000](http://localhost:8000)**

### Option B: Local CLI Inference Testing

Run a single-image prediction test through the terminal:

```bash
python demo_inference.py <path_to_your_image.jpg>
```
*This will output the bounding box coordinates, labels, and save a copy of the annotated image to `output_detected.jpg`.*

---

## 🐳 Docker Deployment

To build and run the application inside an isolated Docker container:

```bash
# Build the Docker image
docker build -t aurasense .

# Run the container mapping port 8000
docker run -p 8000:8000 aurasense
```

---

## 🛠️ Tech Stack & Libraries

- **Deep Learning**: PyTorch, Ultralytics YOLOv11
- **Computer Vision**: OpenCV
- **Backend API**: FastAPI, Uvicorn, Pydantic
- **Frontend**: Vanilla JavaScript (ES6+), CSS3 Glassmorphism

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.