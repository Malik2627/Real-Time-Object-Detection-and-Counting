"""
detector.py
-----------
YOLOv8 object detection engine using Ultralytics and OpenCV.

Provides the ObjectDetector class to:
- Load the pretrained YOLOv8 Nano model once.
- Detect multiple objects in an OpenCV frame.
- Draw readable bounding boxes, class labels, and confidence percentages.
"""

from pathlib import Path

import cv2
from ultralytics import YOLO

import config

# Readable BGR colors assigned by class ID (OpenCV uses Blue, Green, Red order)
BOX_COLORS = [
    (0, 200, 0),     # Green
    (255, 144, 30),  # Dodger Blue
    (0, 165, 255),   # Orange
    (255, 0, 255),   # Magenta
    (0, 255, 255),   # Yellow
    (255, 255, 0),   # Cyan
    (50, 50, 255),   # Red
    (180, 105, 255), # Pink
]


class ObjectDetector:
    """Wrapper around a YOLOv8 model for object detection and visualization."""

    def __init__(self, model_path=None, confidence_threshold=None):
        """Initialize and load the YOLOv8 model once.

        Args:
            model_path: Optional path to the YOLO weights file.
                Defaults to config.RESOLVED_MODEL_PATH (models/yolov8n.pt).
            confidence_threshold: Minimum confidence score (0.0 to 1.0)
                to keep a detection. Defaults to config.CONFIDENCE_THRESHOLD.
        """
        # Resolve the model path so it works from any terminal directory
        if model_path is None:
            self.model_path = Path(config.RESOLVED_MODEL_PATH)
        else:
            candidate = Path(model_path)
            self.model_path = (
                candidate if candidate.is_absolute() else config.BASE_DIR / candidate
            )

        self.confidence_threshold = (
            config.CONFIDENCE_THRESHOLD
            if confidence_threshold is None
            else float(confidence_threshold)
        )

        # Ensure the models directory exists if Ultralytics needs to download weights
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        # Load the YOLO model once and store it on the instance
        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model from '{self.model_path}': {exc}"
            ) from exc

    def detect_objects(self, frame):
        """Detect objects in a single OpenCV frame.

        Args:
            frame: OpenCV image (NumPy BGR array).

        Returns:
            list[dict]: A list of detections, where each dictionary contains:
                - "bbox": (x1, y1, x2, y2) integer pixel coordinates
                - "class_id": integer class ID from the model
                - "class_name": human-readable object name (str)
                - "confidence": confidence score between 0.0 and 1.0 (float)
            Returns an empty list if the frame is invalid, no objects are found,
            or prediction fails.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        try:
            results = self.model.predict(
                source=frame,
                conf=self.confidence_threshold,
                verbose=False,
            )
        except Exception as exc:
            print(f"[ObjectDetector] Prediction error: {exc}")
            return []

        # Safely handle empty prediction output
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        detections = []
        boxes = results[0].boxes
        class_names = self.model.names

        for box in boxes:
            # Bounding box corner coordinates: top-left (x1, y1), bottom-right (x2, y2)
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()

            # Class ID and readable label name
            class_id = int(box.cls[0].item())
            class_name = class_names.get(class_id, f"class_{class_id}")

            # Confidence score (0.0 to 1.0)
            confidence = float(box.conf[0].item())

            detections.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                }
            )

        return detections

    def draw_detections(self, frame, detections):
        """Draw bounding boxes, labels, and confidence percentages on a frame.

        Args:
            frame: OpenCV image (NumPy BGR array).
            detections: List of detection dictionaries from detect_objects().

        Returns:
            A copy of the frame with detections drawn on it.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return frame

        # Draw on a copy so the caller's original frame is not modified
        annotated_frame = frame.copy()

        if not detections:
            return annotated_frame

        frame_height = annotated_frame.shape[0]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        text_thickness = 2

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            class_id = det["class_id"]
            class_name = det["class_name"]
            confidence = det["confidence"]

            # Choose a consistent, readable color for each object class
            color = BOX_COLORS[class_id % len(BOX_COLORS)]

            # Draw the bounding box rectangle
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # Format label text with confidence percentage (e.g., "person 87.3%")
            label = f"{class_name} {confidence * 100:.1f}%"
            (text_width, text_height), baseline = cv2.getTextSize(
                label, font, font_scale, text_thickness
            )

            # Place label above the box; if too close to the top edge, place it inside
            label_top = y1 - text_height - baseline - 6
            if label_top < 0:
                label_top = min(y1 + 2, max(0, frame_height - text_height - baseline - 6))
            label_bottom = label_top + text_height + baseline + 6
            label_right = x1 + text_width + 8

            # Filled background box behind text for readability
            cv2.rectangle(
                annotated_frame,
                (x1, label_top),
                (label_right, label_bottom),
                color,
                cv2.FILLED,
            )

            # Choose black or white text based on background brightness
            brightness = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            text_color = (0, 0, 0) if brightness > 150 else (255, 255, 255)

            cv2.putText(
                annotated_frame,
                label,
                (x1 + 4, label_bottom - baseline - 3),
                font,
                font_scale,
                text_color,
                text_thickness,
                cv2.LINE_AA,
            )

        return annotated_frame
