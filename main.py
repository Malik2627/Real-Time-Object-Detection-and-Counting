"""
main.py
-------
Main application entry point for the Real-Time Object Detection
and Counting System using YOLO and OpenCV.

Captures live video from the laptop webcam, runs YOLOv8 object detection
using ObjectDetector (from detector.py), computes per-frame class counts
using ObjectCounter (from counter.py), displays a clean side panel with
counts and FPS (without overlapping the video), and exits cleanly when
the user presses Q or ESC.

Note: Displayed counts are per-frame detection counts, NOT unique object
tracking counts across frames.
"""

import time

import cv2
import numpy as np

import config
from counter import ObjectCounter
from detector import ObjectDetector

# Keyboard codes for exiting the application
ESC_KEY = 27

# Side panel styling (BGR colors)
PANEL_WIDTH = 310
PANEL_BG_COLOR = (28, 30, 34)
DIVIDER_COLOR = (70, 75, 82)
TOTAL_CARD_COLOR = (40, 72, 52)
TOTAL_ACCENT_COLOR = (100, 255, 150)
WHITE_COLOR = (255, 255, 255)
MUTED_COLOR = (180, 185, 195)
FPS_COLOR = (0, 230, 180)


def create_count_panel(frame_height, class_counts, total_count, fps):
    """Build a dark side panel showing counts and FPS without covering the video.

    Args:
        frame_height: Height in pixels to match the webcam frame.
        class_counts: Dictionary of {class_name: count} for the current frame.
        total_count: Total number of detected objects in the current frame.
        fps: Current smoothed frames-per-second value.

    Returns:
        NumPy BGR image of shape (frame_height, PANEL_WIDTH, 3).
    """
    panel = np.full((frame_height, PANEL_WIDTH, 3), PANEL_BG_COLOR, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad_x = 18

    # Subtle vertical border separating video and panel
    cv2.line(panel, (0, 0), (0, frame_height), DIVIDER_COLOR, 2)

    # Header title
    cv2.putText(
        panel,
        "REAL-TIME OBJECT DETECTION",
        (pad_x, 34),
        font,
        0.54,
        WHITE_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.line(panel, (pad_x, 48), (PANEL_WIDTH - pad_x, 48), DIVIDER_COLOR, 1)

    # Highlighted Total Objects card
    card_top = 66
    card_bottom = 114
    cv2.rectangle(
        panel,
        (pad_x, card_top),
        (PANEL_WIDTH - pad_x, card_bottom),
        TOTAL_CARD_COLOR,
        cv2.FILLED,
    )
    cv2.rectangle(
        panel,
        (pad_x, card_top),
        (PANEL_WIDTH - pad_x, card_bottom),
        TOTAL_ACCENT_COLOR,
        1,
    )
    cv2.putText(
        panel,
        f"Total Objects: {total_count}",
        (pad_x + 12, card_top + 32),
        font,
        0.72,
        TOTAL_ACCENT_COLOR,
        2,
        cv2.LINE_AA,
    )

    # Reserve space at the bottom for FPS and keyboard hint
    footer_top = frame_height - 76
    y_pos = 148
    line_height = 28

    if not class_counts:
        cv2.putText(
            panel,
            "No objects detected",
            (pad_x, y_pos),
            font,
            0.55,
            MUTED_COLOR,
            1,
            cv2.LINE_AA,
        )
    else:
        items = list(class_counts.items())
        max_rows = max(1, (footer_top - 16 - y_pos) // line_height)
        overflow = len(items) - max_rows
        visible_items = items if overflow <= 0 else items[: max_rows - 1]

        for class_name, count in visible_items:
            display_name = class_name.title()
            cv2.putText(
                panel,
                f"{display_name}: {count}",
                (pad_x, y_pos),
                font,
                0.60,
                WHITE_COLOR,
                1,
                cv2.LINE_AA,
            )
            y_pos += line_height

        if overflow > 0:
            cv2.putText(
                panel,
                f"+{overflow + 1} more classes",
                (pad_x, y_pos),
                font,
                0.52,
                MUTED_COLOR,
                1,
                cv2.LINE_AA,
            )

    # Footer: FPS and exit controls
    cv2.line(
        panel,
        (pad_x, footer_top),
        (PANEL_WIDTH - pad_x, footer_top),
        DIVIDER_COLOR,
        1,
    )
    cv2.putText(
        panel,
        f"FPS: {fps:.1f}",
        (pad_x, footer_top + 30),
        font,
        0.65,
        FPS_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "Per-frame counts | Q / ESC to quit",
        (pad_x, footer_top + 56),
        font,
        0.44,
        MUTED_COLOR,
        1,
        cv2.LINE_AA,
    )

    return panel


def start_webcam():
    """Open the webcam and run real-time object detection and counting."""
    cap = None

    try:
        # Load the YOLOv8 detector and object counter ONCE before the loop
        print(f"Loading YOLO model from: {config.RESOLVED_MODEL_PATH}")
        try:
            detector = ObjectDetector()
        except RuntimeError as exc:
            print(f"Error: {exc}")
            return

        counter = ObjectCounter()

        # Open the webcam using the configured camera index
        print(f"Opening webcam (index {config.WEBCAM_INDEX})...")
        cap = cv2.VideoCapture(config.WEBCAM_INDEX)

        if not cap.isOpened():
            print(
                f"Error: Could not open webcam at index {config.WEBCAM_INDEX}. "
                "Please check that your camera is connected, not used by another app, "
                "and allowed in Windows Privacy settings."
            )
            return

        # Configure the requested webcam frame resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

        print("Webcam started successfully. Press 'Q' or 'ESC' to quit.")

        prev_time = time.perf_counter()
        fps = 0.0
        failed_reads = 0
        max_failed_reads = 5

        while True:
            try:
                ret, frame = cap.read()
            except cv2.error as exc:
                print(f"Error reading frame from webcam: {exc}")
                break

            # Handle disconnected camera or temporary capture failures
            if not ret or frame is None or frame.size == 0:
                failed_reads += 1
                print(
                    f"Warning: Failed to grab frame ({failed_reads}/{max_failed_reads})."
                )
                if failed_reads >= max_failed_reads:
                    print("Error: Webcam appears disconnected. Stopping safely.")
                    break
                continue

            failed_reads = 0

            # Resize the frame if the webcam returned a different resolution
            height, width = frame.shape[:2]
            if width != config.FRAME_WIDTH or height != config.FRAME_HEIGHT:
                frame = cv2.resize(
                    frame,
                    (config.FRAME_WIDTH, config.FRAME_HEIGHT),
                )

            # 1. Detect objects in the current frame
            detections = detector.detect_objects(frame)

            # 2. Count detected objects by class (per-frame counts)
            class_counts = counter.count_objects(detections)
            total_count = counter.get_total_count(class_counts)

            # 3. Draw bounding boxes, labels, and confidence scores on the video
            annotated_frame = detector.draw_detections(frame, detections)

            # 4. Calculate and smooth FPS for a steadier readout
            current_time = time.perf_counter()
            elapsed = current_time - prev_time
            prev_time = current_time
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

            # 5. Build the dark side panel and place it next to the video frame
            #    so counts and FPS never overlap bounding boxes or labels
            panel = create_count_panel(
                annotated_frame.shape[0],
                class_counts,
                total_count,
                fps,
            )
            display_frame = np.hstack((annotated_frame, panel))

            # Display the combined video + count dashboard
            cv2.imshow(config.WINDOW_NAME, display_frame)

            # Check for quit keys: Q (uppercase/lowercase) or ESC
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), ESC_KEY):
                print("Quit key pressed. Closing webcam...")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C). Closing webcam...")
    except Exception as exc:
        print(f"Unexpected error: {exc}")
    finally:
        # Always release the webcam and close all OpenCV windows safely
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("Webcam released and OpenCV windows closed.")


def main():
    """Application entry point."""
    start_webcam()


if __name__ == "__main__":
    main()
