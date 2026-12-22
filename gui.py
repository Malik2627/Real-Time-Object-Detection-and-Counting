"""
gui.py
------
Desktop GUI for the Real-Time Object Detection and Counting System
built with Python Tkinter.

Architecture:
- VideoDetectionWorker: Runs webcam/video capture, YOLOv8 detection
  (ObjectDetector from detector.py), and per-frame object counting
  (ObjectCounter from counter.py) inside a background worker thread.
- ObjectDetectionGUI: Displays frames, per-frame counts, FPS, status,
  and control buttons on the main Tkinter thread using thread-safe queues.

Note: Counts shown are per-frame detection counts, NOT unique object
tracking counts across frames.
"""

import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageTk

import config
from counter import ObjectCounter
from detector import ObjectDetector

# Color palette for a clean dark desktop theme
BG_MAIN = "#181A1E"
BG_PANEL = "#22252B"
BG_VIDEO = "#101215"
BG_TOTAL = "#1E3A2F"
BORDER_COLOR = "#343942"

TEXT_PRIMARY = "#F3F4F6"
TEXT_MUTED = "#9CA3AF"
ACCENT_GREEN = "#4ADE80"
ACCENT_BLUE = "#3B82F6"
ACCENT_TEAL = "#14B8A6"
ACCENT_RED = "#EF4444"
ACCENT_AMBER = "#FBBF24"
BTN_DISABLED_BG = "#2E323A"
BTN_DISABLED_FG = "#B0B7C3"

FONT_FAMILY = "Segoe UI"


def resize_with_aspect_ratio(image, max_width, max_height):
    """Resize a PIL Image to fit inside (max_width, max_height) without distortion."""
    img_width, img_height = image.size
    if img_width <= 0 or img_height <= 0 or max_width <= 0 or max_height <= 0:
        return image

    scale = min(max_width / img_width, max_height / img_height)
    new_width = max(1, int(img_width * scale))
    new_height = max(1, int(img_height * scale))
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


class VideoDetectionWorker:
    """Handles video capture, YOLO detection, and counting off the GUI thread."""

    def __init__(self, frame_queue, event_queue, stop_event, detector_holder):
        """Initialize the worker references.

        Args:
            frame_queue: Bounded queue holding only the freshest processed frame.
            event_queue: Unbounded queue for status, finished, and error events.
            stop_event: threading.Event signaled when the GUI asks to stop.
            detector_holder: Dict used to load and cache ObjectDetector once.
        """
        self.frame_queue = frame_queue
        self.event_queue = event_queue
        self.stop_event = stop_event
        self.detector_holder = detector_holder
        self.counter = ObjectCounter()

    def _push_latest_frame(self, payload):
        """Place the newest frame into frame_queue, dropping any older frame."""
        while True:
            try:
                self.frame_queue.put_nowait(payload)
                return
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    return

    def _send_event(self, event_type, message=""):
        """Send a control/status message back to the main GUI thread."""
        self.event_queue.put((event_type, message))

    def _ensure_detector(self):
        """Load ObjectDetector once and reuse it across sessions."""
        if self.detector_holder.get("detector") is None:
            self._send_event("status", ("Loading YOLOv8n model...", ACCENT_AMBER))
            self.detector_holder["detector"] = ObjectDetector()
        return self.detector_holder["detector"]

    def run(self, source, source_type):
        """Run detection on either the webcam or a video file.

        Args:
            source: Camera index (int) for webcam, or file path (str) for video.
            source_type: Either "webcam" or "video".
        """
        cap = None
        end_reason = "Stopped"

        try:
            detector = self._ensure_detector()
            if self.stop_event.is_set():
                return

            if source_type == "webcam":
                self._send_event("status", ("Opening Webcam...", ACCENT_AMBER))
                # DirectShow opens significantly faster on Windows than the default MSMF backend
                if sys.platform.startswith("win"):
                    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
                    if not cap.isOpened():
                        cap.release()
                        cap = cv2.VideoCapture(source)
                else:
                    cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    self._send_event(
                        "error",
                        f"Could not open webcam at index {source}.\n"
                        "Check that your camera is connected, not in use by another "
                        "app, and allowed in Windows Privacy settings.",
                    )
                    end_reason = "Error: Webcam unavailable"
                    return
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                self._send_event("status", ("Webcam Active", ACCENT_GREEN))
                target_frame_time = 0.0
            else:
                video_name = Path(source).name
                video_path = Path(source)
                if not video_path.exists() or not video_path.is_file():
                    self._send_event(
                        "error",
                        f"Video file not found:\n{source}",
                    )
                    end_reason = "Error: Video not found"
                    return
                self._send_event(
                    "status", (f"Opening Sample Video: {video_name}...", ACCENT_AMBER)
                )
                cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    self._send_event(
                        "error",
                        f"Could not open video file:\n{source}\n\n"
                        "The file may be invalid, corrupted, or use an unsupported format.",
                    )
                    end_reason = "Error: Invalid video"
                    return
                video_fps = cap.get(cv2.CAP_PROP_FPS)
                target_frame_time = (
                    1.0 / video_fps if video_fps and video_fps > 1.0 else 0.0
                )
                self._send_event(
                    "status", (f"Sample Video: {video_name}", ACCENT_TEAL)
                )

            prev_time = time.perf_counter()
            fps = 0.0
            frames_read = 0
            failed_reads = 0
            max_failed_reads = 5

            while not self.stop_event.is_set():
                loop_start = time.perf_counter()

                try:
                    ret, frame = cap.read()
                except cv2.error as exc:
                    self._send_event("error", f"Video capture error:\n{exc}")
                    end_reason = "Error: Capture failed"
                    break

                if not ret or frame is None or frame.size == 0:
                    if source_type == "video":
                        if frames_read == 0:
                            # File opened but contained no readable frames (corrupted/unsupported)
                            self._send_event(
                                "error",
                                f"Could not read frames from video file:\n{source}\n\n"
                                "The file may be empty, corrupted, or use an unsupported codec.",
                            )
                            end_reason = "Error: Corrupted video"
                        else:
                            # Normal end of sample video file
                            end_reason = "Stopped (Video Finished)"
                        break
                    failed_reads += 1
                    if failed_reads >= max_failed_reads:
                        self._send_event(
                            "error",
                            "Webcam appears disconnected or stopped returning frames.",
                        )
                        end_reason = "Error: Webcam disconnected"
                        break
                    continue

                frames_read += 1
                failed_reads = 0

                # Resize webcam frames to configured resolution for consistent speed
                if source_type == "webcam":
                    height, width = frame.shape[:2]
                    if width != config.FRAME_WIDTH or height != config.FRAME_HEIGHT:
                        frame = cv2.resize(
                            frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT)
                        )

                # Reuse existing detection and counting modules
                detections = detector.detect_objects(frame)
                class_counts = self.counter.count_objects(detections)
                total_count = self.counter.get_total_count(class_counts)
                annotated_bgr = detector.draw_detections(frame, detections)

                # Convert BGR (OpenCV) to RGB (Tkinter / Pillow)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                # Smooth FPS calculation
                now = time.perf_counter()
                elapsed = now - prev_time
                prev_time = now
                if elapsed > 0:
                    instant_fps = 1.0 / elapsed
                    fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

                self._push_latest_frame(
                    {
                        "rgb_frame": annotated_rgb,
                        "class_counts": class_counts,
                        "total_count": total_count,
                        "fps": fps,
                    }
                )

                # Gently pace fast sample videos so playback feels natural
                if source_type == "video" and target_frame_time > 0:
                    spent = time.perf_counter() - loop_start
                    remaining = target_frame_time - spent
                    if remaining > 0:
                        self.stop_event.wait(min(remaining, 0.05))

        except RuntimeError as exc:
            self._send_event("error", str(exc))
            end_reason = "Error: Model load failed"
        except Exception as exc:
            self._send_event("error", f"Unexpected error:\n{exc}")
            end_reason = "Error: Unexpected failure"
        finally:
            if cap is not None:
                cap.release()
            self._send_event("stopped", end_reason)


class ObjectDetectionGUI:
    """Main Tkinter desktop application for real-time detection and counting."""

    def __init__(self, root):
        self.root = root
        self.root.title("Real-Time Object Detection and Counting System")
        self.root.geometry("1100x680")
        self.root.minsize(920, 580)
        self.root.configure(bg=BG_MAIN)

        # Threading and shared detector state
        self.frame_queue = queue.Queue(maxsize=2)
        self.event_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread = None
        self.detector_holder = {"detector": None}
        self.is_running = False
        self.is_closing = False

        # Keep a reference to the current PhotoImage so Python doesn't GC it
        self.current_photo = None
        self.last_rgb_frame = None
        self.last_displayed_counts = None
        self.poll_after_id = None

        self._build_ui()

        # Safely stop background work if user clicks the window X button
        self.root.protocol("WM_DELETE_WINDOW", self.exit_app)

        # Begin periodic thread-safe UI polling
        self._poll_queues()

    def _build_ui(self):
        """Construct the header, video display, controls, and count panel."""
        # ---------------- HEADER ----------------
        header = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=20,
            pady=14,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        header.pack(fill=tk.X, padx=14, pady=(14, 10))

        title_frame = tk.Frame(header, bg=BG_PANEL)
        title_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(
            title_frame,
            text="Real-Time Object Detection and Counting System",
            font=(FONT_FAMILY, 16, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL,
        ).pack(anchor=tk.W)

        tk.Label(
            title_frame,
            text="Powered by YOLOv8 Nano and OpenCV",
            font=(FONT_FAMILY, 10),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(anchor=tk.W, pady=(2, 0))

        # Status badge on the right side of the header
        status_box = tk.Frame(
            header,
            bg=BG_MAIN,
            padx=12,
            pady=6,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        status_box.pack(side=tk.RIGHT, anchor=tk.CENTER)

        self.status_dot = tk.Canvas(
            status_box, width=12, height=12, bg=BG_MAIN, highlightthickness=0
        )
        self.status_dot.pack(side=tk.LEFT, padx=(0, 8))
        self.status_circle = self.status_dot.create_oval(
            2, 2, 10, 10, fill=TEXT_MUTED, outline=""
        )

        self.status_label = tk.Label(
            status_box,
            text="Ready",
            font=(FONT_FAMILY, 10, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_MAIN,
        )
        self.status_label.pack(side=tk.LEFT)

        # ---------------- MAIN CONTENT ----------------
        content = tk.Frame(self.root, bg=BG_MAIN)
        content.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))

        # Video display area (left, expands to fill available space)
        video_container = tk.Frame(
            content,
            bg=BG_VIDEO,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        video_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))
        video_container.pack_propagate(False)

        self.video_label = tk.Label(
            video_container,
            text="No video source active\n\nClick 'Start Webcam' or 'Start Sample Video' to begin.",
            font=(FONT_FAMILY, 12),
            fg=TEXT_MUTED,
            bg=BG_VIDEO,
            justify=tk.CENTER,
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)
        self.video_container = video_container

        # Re-render last frame cleanly if the window is resized
        video_container.bind("<Configure>", self._on_video_area_resize)

        # Object count panel (right side, fixed width)
        count_panel = tk.Frame(
            content,
            bg=BG_PANEL,
            width=280,
            padx=16,
            pady=16,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        count_panel.pack(side=tk.RIGHT, fill=tk.Y)
        count_panel.pack_propagate(False)

        tk.Label(
            count_panel,
            text="OBJECT COUNTS",
            font=(FONT_FAMILY, 11, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_PANEL,
        ).pack(anchor=tk.W)

        tk.Frame(count_panel, bg=BORDER_COLOR, height=1).pack(fill=tk.X, pady=(8, 12))

        # Highlighted Total Objects card
        total_card = tk.Frame(
            count_panel,
            bg=BG_TOTAL,
            padx=12,
            pady=10,
            highlightthickness=1,
            highlightbackground=ACCENT_GREEN,
        )
        total_card.pack(fill=tk.X, pady=(0, 14))

        tk.Label(
            total_card,
            text="TOTAL OBJECTS",
            font=(FONT_FAMILY, 9, "bold"),
            fg=ACCENT_GREEN,
            bg=BG_TOTAL,
        ).pack(anchor=tk.W)

        self.total_count_var = tk.StringVar(value="0")
        tk.Label(
            total_card,
            textvariable=self.total_count_var,
            font=(FONT_FAMILY, 24, "bold"),
            fg=ACCENT_GREEN,
            bg=BG_TOTAL,
        ).pack(anchor=tk.W)

        # Class-wise count list
        tk.Label(
            count_panel,
            text="Detected Classes (Current Frame)",
            font=(FONT_FAMILY, 9),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(anchor=tk.W, pady=(0, 6))

        self.classes_frame = tk.Frame(count_panel, bg=BG_MAIN, padx=10, pady=8)
        self.classes_frame.pack(fill=tk.BOTH, expand=True)
        self._update_class_list({})

        # FPS footer inside count panel
        tk.Frame(count_panel, bg=BORDER_COLOR, height=1).pack(fill=tk.X, pady=(12, 10))

        fps_row = tk.Frame(count_panel, bg=BG_PANEL)
        fps_row.pack(fill=tk.X)

        tk.Label(
            fps_row,
            text="FPS:",
            font=(FONT_FAMILY, 11, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(side=tk.LEFT)

        self.fps_var = tk.StringVar(value="0.0")
        tk.Label(
            fps_row,
            textvariable=self.fps_var,
            font=(FONT_FAMILY, 14, "bold"),
            fg=ACCENT_TEAL,
            bg=BG_PANEL,
        ).pack(side=tk.RIGHT)

        tk.Label(
            count_panel,
            text="Per-frame detection counts",
            font=(FONT_FAMILY, 8),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        ).pack(anchor=tk.W, pady=(6, 0))

        # ---------------- CONTROL PANEL ----------------
        controls = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=16,
            pady=12,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        controls.pack(fill=tk.X, padx=14, pady=(0, 14))

        self.btn_webcam = self._make_button(
            controls, "Start Webcam", ACCENT_BLUE, self.start_webcam
        )
        self.btn_webcam.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_video = self._make_button(
            controls, "Start Sample Video", ACCENT_TEAL, self.start_sample_video
        )
        self.btn_video.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_stop = self._make_button(
            controls, "Stop Detection", BTN_DISABLED_BG, self.stop_detection
        )
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 10))
        self.btn_stop.config(
            state=tk.DISABLED,
            disabledforeground=BTN_DISABLED_FG,
            cursor="arrow",
        )

        self.btn_exit = self._make_button(
            controls, "Exit", "#374151", self.exit_app
        )
        self.btn_exit.pack(side=tk.RIGHT)

    def _make_button(self, parent, text, color, command):
        """Create a consistently styled flat Tkinter button."""
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=(FONT_FAMILY, 10, "bold"),
            fg="#FFFFFF",
            bg=color,
            activebackground=color,
            activeforeground="#FFFFFF",
            disabledforeground="#9CA3AF",
            relief=tk.FLAT,
            bd=0,
            padx=18,
            pady=9,
            cursor="hand2",
        )

    def _set_status(self, text, color=TEXT_MUTED):
        """Update header status text and indicator dot (main thread only)."""
        self.status_label.config(text=text)
        self.status_dot.itemconfig(self.status_circle, fill=color)

    def _set_running_buttons(self, running):
        """Prevent multiple workers by toggling control button states."""
        if running:
            self.btn_webcam.config(state=tk.DISABLED)
            self.btn_video.config(state=tk.DISABLED)
            self.btn_stop.config(
                state=tk.NORMAL,
                bg=ACCENT_RED,
                activebackground=ACCENT_RED,
                fg="#FFFFFF",
                cursor="hand2",
            )
        else:
            self.btn_webcam.config(state=tk.NORMAL)
            self.btn_video.config(state=tk.NORMAL)
            self.btn_stop.config(
                state=tk.DISABLED,
                bg=BTN_DISABLED_BG,
                disabledforeground=BTN_DISABLED_FG,
                cursor="arrow",
            )

    def _clear_queues(self):
        """Discard stale queued frames before starting a new session."""
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def _is_worker_active(self):
        """Return True if a background detection thread is currently alive."""
        return self.worker_thread is not None and self.worker_thread.is_alive()

    def _reset_metrics(self):
        """Reset displayed counts, FPS, and preview when starting a new source."""
        self.total_count_var.set("0")
        self.fps_var.set("0.0")
        self.last_displayed_counts = None
        self._update_class_list({})
        self.last_rgb_frame = None
        self.current_photo = None
        self.video_label.config(
            image="",
            text="Loading video source...",
        )

    def _launch_worker(self, source, source_type):
        """Start a single background detection worker if none is running."""
        if self._is_worker_active():
            return False

        self._clear_queues()
        self._reset_metrics()
        self.stop_event.clear()
        self.is_running = True
        self._set_running_buttons(True)

        worker = VideoDetectionWorker(
            frame_queue=self.frame_queue,
            event_queue=self.event_queue,
            stop_event=self.stop_event,
            detector_holder=self.detector_holder,
        )
        self.worker_thread = threading.Thread(
            target=worker.run,
            args=(source, source_type),
            daemon=True,
        )
        self.worker_thread.start()
        return True

    def start_webcam(self):
        """Start real-time object detection using the configured webcam."""
        if self._is_worker_active():
            return
        self._set_status("Starting Webcam...", ACCENT_AMBER)
        self._launch_worker(config.WEBCAM_INDEX, "webcam")

    def start_sample_video(self):
        """Open a file picker for an MP4/AVI/MOV/MKV video and start detection."""
        if self._is_worker_active():
            return

        initial_dir = (
            str(config.SAMPLE_VIDEOS_DIR)
            if config.SAMPLE_VIDEOS_DIR.exists()
            else str(config.BASE_DIR)
        )
        file_path = filedialog.askopenfilename(
            parent=self.root,
            title="Select a Sample Video",
            initialdir=initial_dir,
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
                ("MP4 Files", "*.mp4"),
                ("AVI Files", "*.avi"),
                ("MOV Files", "*.mov"),
                ("MKV Files", "*.mkv"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return

        self._set_status("Starting Sample Video...", ACCENT_AMBER)
        self._launch_worker(file_path, "video")

    def stop_detection(self):
        """Signal the active worker to stop and keep the GUI window open."""
        if not self._is_worker_active():
            self._set_running_buttons(False)
            self._set_status("Stopped", TEXT_MUTED)
            return

        self.stop_event.set()
        self.btn_stop.config(
            state=tk.DISABLED,
            bg=BTN_DISABLED_BG,
            disabledforeground=BTN_DISABLED_FG,
            cursor="arrow",
        )
        self._set_status("Stopping...", ACCENT_AMBER)

    def _update_class_list(self, class_counts):
        """Refresh the individual class count rows only when counts change."""
        if class_counts == self.last_displayed_counts:
            return
        self.last_displayed_counts = dict(class_counts)

        for widget in self.classes_frame.winfo_children():
            widget.destroy()

        if not class_counts:
            tk.Label(
                self.classes_frame,
                text="No objects detected",
                font=(FONT_FAMILY, 10),
                fg=TEXT_MUTED,
                bg=BG_MAIN,
            ).pack(anchor=tk.W, pady=4)
            return

        for class_name, count in class_counts.items():
            row = tk.Frame(self.classes_frame, bg=BG_MAIN)
            row.pack(fill=tk.X, pady=3)

            tk.Label(
                row,
                text=class_name.title(),
                font=(FONT_FAMILY, 11),
                fg=TEXT_PRIMARY,
                bg=BG_MAIN,
            ).pack(side=tk.LEFT)

            tk.Label(
                row,
                text=str(count),
                font=(FONT_FAMILY, 11, "bold"),
                fg=ACCENT_GREEN,
                bg=BG_MAIN,
            ).pack(side=tk.RIGHT)

    def _render_frame(self, rgb_frame):
        """Convert an RGB NumPy frame to a Tkinter image keeping aspect ratio."""
        self.last_rgb_frame = rgb_frame
        area_w = self.video_container.winfo_width() - 8
        area_h = self.video_container.winfo_height() - 8
        if area_w < 10 or area_h < 10:
            area_w, area_h = config.FRAME_WIDTH, config.FRAME_HEIGHT

        pil_img = Image.fromarray(rgb_frame)
        resized = resize_with_aspect_ratio(pil_img, area_w, area_h)
        self.current_photo = ImageTk.PhotoImage(image=resized)
        self.video_label.config(image=self.current_photo, text="")

    def _on_video_area_resize(self, _event):
        """Keep the displayed frame crisp and scaled when the window resizes."""
        if self.last_rgb_frame is not None:
            self._render_frame(self.last_rgb_frame)

    def _poll_queues(self):
        """Read updates from the background worker on the main GUI thread."""
        if self.is_closing:
            return
        try:
            if not self.root.winfo_exists():
                return
        except tk.TclError:
            return

        # 1. Process all status/control events first
        while True:
            try:
                event_type, payload = self.event_queue.get_nowait()
            except queue.Empty:
                break

            if event_type == "status":
                text, color = payload
                self._set_status(text, color)
            elif event_type == "error":
                messagebox.showerror("Detection Error", payload, parent=self.root)
            elif event_type == "stopped":
                self.is_running = False
                self._set_running_buttons(False)
                status_text = payload or "Stopped"
                status_color = (
                    ACCENT_RED if status_text.startswith("Error") else TEXT_MUTED
                )
                self._set_status(status_text, status_color)
                self.fps_var.set("0.0")

        # 2. Display only the latest processed frame for smooth responsiveness
        latest_frame = None
        while True:
            try:
                latest_frame = self.frame_queue.get_nowait()
            except queue.Empty:
                break

        if latest_frame is not None:
            self._render_frame(latest_frame["rgb_frame"])
            self.total_count_var.set(str(latest_frame["total_count"]))
            self._update_class_list(latest_frame["class_counts"])
            self.fps_var.set(f"{latest_frame['fps']:.1f}")

        # Schedule the next poll (~50 times per second)
        self.poll_after_id = self.root.after(20, self._poll_queues)

    def exit_app(self):
        """Stop background work, release resources, and close the GUI safely."""
        if self.is_closing:
            return
        self.is_closing = True
        self.stop_event.set()

        if self.poll_after_id is not None:
            try:
                self.root.after_cancel(self.poll_after_id)
            except tk.TclError:
                pass
            self.poll_after_id = None

        # Wait briefly for the worker thread to release the camera/video cleanly
        if self._is_worker_active():
            self.worker_thread.join(timeout=5.0)

        self.root.destroy()


def main():
    """Launch the Tkinter desktop application."""
    root = tk.Tk()
    ObjectDetectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
