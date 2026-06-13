from pydantic import BaseModel, Field
from typing import List

class WebcamSnapshotPayload(BaseModel):
    """
    Pydantic schema representing the base64-encoded image input payload 
    sent from the client webcam snapshot.
    """
    image: str = Field(..., description="Base64-encoded string representing the captured webcam image frame.")

class DetectionItem(BaseModel):
    """
    Pydantic schema representing a single emotion detection object.
    """
    label: str = Field(..., description="The predicted facial emotion label.")
    confidence: float = Field(..., description="Confidence score of the prediction (0.0 to 1.0).")
    box: List[float] = Field(..., description="Bounding box coordinates formatted as [x_min, y_min, x_max, y_max].")

class EmotionDetectionResponse(BaseModel):
    """
    Pydantic schema representing the full response structure including 
    detections and base64-encoded annotated image.
    """
    detections: List[DetectionItem] = Field(..., description="List of detected facial emotions.")
    image_data: str = Field(..., description="Base64-encoded JPEG image string with annotated bounding boxes.")
