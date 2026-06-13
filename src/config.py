import os
from pathlib import Path

# Base Directory of the Project
BASE_DIR = Path(__file__).resolve().parent.parent

# Model Configuration
MODEL_PATH = str(BASE_DIR / "best.pt")
CONFIDENCE_THRESHOLD = 0.25
IMAGE_SIZE = 640

# Server Configuration
HOST = "0.0.0.0"
PORT = 8000
