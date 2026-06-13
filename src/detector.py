import cv2
import numpy as np
import base64
import logging
from typing import Dict, Any, List
from ultralytics import YOLO
from src.config import MODEL_PATH, CONFIDENCE_THRESHOLD, IMAGE_SIZE

# Initialize package-level logger
logger = logging.getLogger(__name__)

class EmotionDetector:
    """
    A professional class that loads the trained YOLO model and runs 
    real-time inference on input image buffers.
    """

    def __init__(self, model_path: str = MODEL_PATH):
        """
        Initializes the EmotionDetector by loading the trained YOLO model.

        Args:
            model_path (str): The absolute or relative path to the YOLO .pt weight files.
        """
        logger.info(f"Loading YOLO weights from path: {model_path}")
        try:
            self.model = YOLO(model_path)
            logger.info("YOLO model weights successfully loaded.")
        except Exception as e:
            logger.error(f"Failed to load YOLO model weights: {e}")
            raise

    def detect_emotions_in_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Runs inference to detect and classify facial expressions on a given frame.
        Annotates the frame with predicted boxes, classes, and confidence levels.

        Args:
            frame (np.ndarray): The raw OpenCV image frame (numpy array) in BGR format.

        Returns:
            Dict[str, Any]: A dictionary containing:
                - "detections": A list of parsed detection objects.
                - "image_data": A base64-encoded string of the annotated BGR image.

        Raises:
            RuntimeError: If YOLO fails to return results or OpenCV fails to encode the frame.
        """
        height, width, channels = frame.shape
        logger.info(f"Received frame for emotion detection. Dimensions: {width}x{height} (channels: {channels})")

        # Execute prediction on the frame using YOLO
        logger.debug(f"Running inference with confidence threshold: {CONFIDENCE_THRESHOLD}")
        results = self.model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        if not results:
            logger.error("YOLO model predict call returned empty results.")
            raise RuntimeError("YOLO model prediction failed to return results.")

        prediction = results[0]
        detections: List[Dict[str, Any]] = []

        # Extract box coordinates, class indexes, and confidences from results
        if prediction.boxes is not None and len(prediction.boxes) > 0:
            xyxy = prediction.boxes.xyxy.cpu().numpy()
            confs = prediction.boxes.conf.cpu().numpy()
            classes = prediction.boxes.cls.cpu().numpy().astype(int)

            logger.info(f"YOLO detected {len(classes)} face(s) in current frame.")
            for (x_min, y_min, x_max, y_max), confidence, class_id in zip(xyxy, confs, classes):
                label = self.model.names.get(class_id, str(class_id))
                logger.debug(f"Face detected: emotion='{label}', confidence={confidence:.4f}")
                detections.append({
                    "label": label,
                    "confidence": float(confidence),
                    "box": [float(x_min), float(y_min), float(x_max), float(y_max)],
                })
        else:
            logger.info("No faces or emotional boxes detected in the frame.")

        # Draw the predictions onto the output image
        annotated_frame = prediction.plot() if hasattr(prediction, "plot") else frame
        if annotated_frame is None:
            annotated_frame = frame

        # Compress BGR frame to JPEG format buffer
        logger.debug("Compressing annotated frame to JPEG...")
        encoded_successfully, buffer = cv2.imencode('.jpg', annotated_frame)
        if not encoded_successfully:
            logger.error("Failed to compress frame output to JPEG format.")
            raise RuntimeError("Failed to encode annotated image frame to JPEG.")

        # Transform byte buffer to base64 format for frontend rendering
        base64_image_string = base64.b64encode(buffer).decode('utf-8')
        logger.info("Frame annotation and base64 encoding finished successfully.")

        return {
            "detections": detections,
            "image_data": f"data:image/jpeg;base64,{base64_image_string}",
        }
