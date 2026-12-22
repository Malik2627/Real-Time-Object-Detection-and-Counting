"""
config.py
---------
Central configuration settings for the Real-Time Object Detection
and Counting System.

Using pathlib ensures all project paths work correctly regardless of
the terminal's current working directory.
"""

from pathlib import Path

# Project root folder (the folder containing this config.py file)
BASE_DIR = Path(__file__).resolve().parent

# Project folders (independent of the terminal's working directory)
MODELS_DIR = BASE_DIR / "models"
SAMPLE_VIDEOS_DIR = BASE_DIR / "sample_videos"
OUTPUTS_DIR = BASE_DIR / "outputs"

# YOLO model settings
# MODEL_PATH is the relative path inside the project.
# RESOLVED_MODEL_PATH is the full absolute path used at runtime so the
# model is always saved to and reused from the project's models/ folder.
MODEL_PATH = "models/yolov8n.pt"
RESOLVED_MODEL_PATH = BASE_DIR / MODEL_PATH

# Detection settings
CONFIDENCE_THRESHOLD = 0.40

# Webcam settings (0 is usually the built-in laptop webcam)
WEBCAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Display settings
WINDOW_NAME = "Real-Time Object Detection and Counting"
