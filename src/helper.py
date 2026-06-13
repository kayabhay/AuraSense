import cv2
import numpy as np
import base64
import logging
from typing import Optional

# Initialize package-level logger
logger = logging.getLogger(__name__)

def decode_base64_image(base64_str: str) -> Optional[np.ndarray]:
    """
    Decodes a base64-encoded image string into an OpenCV-compatible BGR image array.

    Args:
        base64_str (str): The raw base64 string, which may optionally include a data URI header.

    Returns:
        Optional[np.ndarray]: The decoded BGR image numpy array, or None if decoding fails.
    """
    logger.info("Triggered base64 image decoding.")
    # Strip data URI scheme prefix if present (e.g., 'data:image/jpeg;base64,')
    if "," in base64_str:
        logger.debug("Stripping header prefix from base64 string.")
        base64_str = base64_str.split(",", 1)[1]
    
    try:
        decoded_bytes = base64.b64decode(base64_str)
        nparr = np.frombuffer(decoded_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is not None:
            logger.info(f"Successfully decoded base64 image frame with shape: {image.shape}")
        else:
            logger.warning("Decoded bytes failed to construct a valid OpenCV image array.")
        return image
    except Exception as e:
        logger.error(f"Error encountered during base64 string decoding: {e}")
        return None

def decode_file_bytes_image(file_bytes: bytes) -> Optional[np.ndarray]:
    """
    Decodes raw uploaded file bytes into an OpenCV-compatible BGR image array.

    Args:
        file_bytes (bytes): The raw byte buffer of the uploaded file.

    Returns:
        Optional[np.ndarray]: The decoded BGR image numpy array, or None if decoding fails.
    """
    logger.info(f"Triggered raw file bytes image decoding. Total size: {len(file_bytes)} bytes.")
    try:
        nparr = np.frombuffer(file_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is not None:
            logger.info(f"Successfully decoded image from bytes with shape: {image.shape}")
        else:
            logger.warning("Decoded binary buffer failed to construct a valid OpenCV image array.")
        return image
    except Exception as e:
        logger.error(f"Error encountered during raw byte decoding: {e}")
        return None