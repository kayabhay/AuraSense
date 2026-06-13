import sys
import cv2
import base64
import numpy as np
from src.detector import EmotionDetector

def run_local_demo(image_path: str):
    """
    Loads the emotion detector, runs local inference on an image path,
    saves the annotated output, and prints the result to the console.

    Args:
        image_path (str): The local path to the image to run inference on.
    """
    print("Initializing AuraSense Emotion Detector...")
    detector = EmotionDetector()

    print(f"Loading target image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from '{image_path}'. Verify the file path.")
        sys.exit(1)

    print("Running facial emotion detection...")
    try:
        result = detector.detect_emotions_in_frame(image)
        
        detections = result["detections"]
        if not detections:
            print("No faces or emotions were detected in the image.")
        else:
            print(f"Success! Detected {len(detections)} face(s):")
            for idx, det in enumerate(detections, 1):
                label = det["label"]
                conf = det["confidence"]
                box = det["box"]
                print(f"  {idx}. Emotion: {label} | Confidence: {conf * 100:.1f}% | Box: {box}")

        # Decode base64 representation of annotated image to write to disk
        base64_str = result["image_data"].split(",", 1)[1]
        decoded_bytes = base64.b64decode(base64_str)
        nparr = np.frombuffer(decoded_bytes, np.uint8)
        annotated_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        output_filename = "output_detected.jpg"
        cv2.imwrite(output_filename, annotated_image)
        print(f"Saved annotated image locally to: '{output_filename}'")

    except Exception as e:
        print(f"An error occurred during local demo inference: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python demo_inference.py <path_to_image>")
        print("Example: python demo_inference.py sample.jpg")
    else:
        run_local_demo(sys.argv[1])
