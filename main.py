import os
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path

from src.config import BASE_DIR, HOST, PORT
from src.schemas import WebcamSnapshotPayload, EmotionDetectionResponse
from src.detector import EmotionDetector
from src.helper import decode_base64_image, decode_file_bytes_image

# Ensure logs directory exists
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)
LOG_FILE_PATH = LOGS_DIR / "aurasense.log"

# Configure basic logging for both standard output (console) and a persistent log file
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(str(LOG_FILE_PATH), encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)

# Initialize the FastAPI application with metadata
logger.info("Initializing AuraSense FastAPI server application...")
app = FastAPI(
    title="AuraSense: Real-Time Facial Emotion Detection",
    description="An enterprise-grade facial emotion detection system using YOLOv11 and FastAPI.",
    version="1.0.0"
)

# Mount the static directory to serve CSS and JS assets
logger.info(f"Mounting static files directory from: {BASE_DIR / 'static'}")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Initialize the template engine to compile index.html
logger.info(f"Configuring Jinja2 templates directory from: {BASE_DIR / 'templates'}")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# Load the core emotion detector module
detector = EmotionDetector()


@app.get("/", response_class=HTMLResponse)
async def render_home_page(request: Request):
    """
    Renders the primary home page interface of the AuraSense system.

    Args:
        request (Request): The incoming client HTTP request object.

    Returns:
        HTMLResponse: The compiled HTML template containing the user interface.
    """
    logger.info("GET / - Serving homepage template.")
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/detect/image", response_model=EmotionDetectionResponse)
async def detect_emotion_from_image(file: UploadFile = File(...)):
    """
    Accepts an uploaded image file, processes it, and detects any facial emotions.

    Args:
        file (UploadFile): The uploaded raw image file (JPEG, PNG, BMP, etc.).

    Returns:
        JSONResponse: A dictionary containing the parsed list of emotions and the base64 annotated image.

    Raises:
        HTTPException: If the file type is unsupported, file decoding fails, or inference errors out.
    """
    logger.info(f"POST /detect/image - Upload request received. Filename: '{file.filename}'")
    # Verify that the uploaded file type is supported by the application
    if not file.filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        logger.warning(f"Rejected unsupported file upload: '{file.filename}'")
        raise HTTPException(status_code=400, detail="Unsupported file format. Please upload JPG, PNG, or BMP.")

    contents = await file.read()
    image = decode_file_bytes_image(contents)
    
    if image is None:
        logger.error(f"Failed to decode uploaded image: '{file.filename}'")
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image file.")

    try:
        result = detector.detect_emotions_in_frame(image)
        logger.info(f"Successfully processed uploaded image '{file.filename}'. Detected {len(result['detections'])} face(s).")
        return JSONResponse(result)
    except Exception as e:
        logger.error(f"Exception raised during image emotion analysis: {e}")
        raise HTTPException(status_code=500, detail=f"Emotion detection failed: {str(e)}")


@app.post("/detect/webcam", response_model=EmotionDetectionResponse)
async def detect_emotion_from_webcam(payload: WebcamSnapshotPayload):
    """
    Accepts a base64-encoded webcam snapshot frame and runs facial emotion detection.

    Args:
        payload (WebcamSnapshotPayload): The JSON payload containing the base64 image data.

    Returns:
        JSONResponse: A dictionary containing the parsed list of emotions and the base64 annotated image.

    Raises:
        HTTPException: If base64 decoding fails or the detector throws an error during inference.
    """
    logger.info("POST /detect/webcam - Webcam snapshot received.")
    image = decode_base64_image(payload.image)
    if image is None:
        logger.error("Webcam frame decoding failed due to malformed base64 input data.")
        raise HTTPException(status_code=400, detail="Invalid webcam image data format.")

    try:
        result = detector.detect_emotions_in_frame(image)
        logger.info(f"Successfully processed webcam frame. Detected {len(result['detections'])} face(s).")
        return JSONResponse(result)
    except Exception as e:
        logger.error(f"Exception raised during webcam snapshot analysis: {e}")
        raise HTTPException(status_code=500, detail=f"Webcam frame processing failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting AuraSense: Facial Emotion Detection server on http://{HOST}:{PORT}")
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)
