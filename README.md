# Real-Time Object Detection and Counting System using YOLO and OpenCV

A beginner-friendly Python desktop application that uses a pretrained **YOLOv8 Nano** model and **OpenCV** to detect and count multiple objects in real time from a laptop webcam or sample video files.

---

## Project Overview

This project turns your webcam or a local video file into a live object detection and counting tool:

1. **Video Capture:** OpenCV reads video frames one by one from either your webcam or a chosen video file (`MP4`, `AVI`, `MOV`, or `MKV`).
2. **Object Detection:** Each frame is passed to the pretrained **YOLOv8 Nano** model (`yolov8n.pt`), which locates objects and predicts their class names and confidence scores (e.g., `person 87.3%`).
3. **Drawing & Labeling:** OpenCV draws color-coded bounding boxes and readable labels on the frame.
4. **Object Counting:** `ObjectCounter` groups the current frame's detections by class name and calculates the total number of detected objects.
5. **Live Display:** The Tkinter desktop GUI (`gui.py`) displays the annotated video, per-class counts, total count, live FPS, and status updates smoothly using a background worker thread so the window stays responsive.

> A standalone OpenCV window mode (`main.py`) is also included if you prefer running webcam detection directly from the terminal without the desktop GUI.

---

## Features

- **Real-time webcam object detection** using your laptop webcam (with fast DirectShow capture on Windows).
- **Multiple object detection** across the 80 pretrained COCO object classes supported by YOLOv8 Nano.
- **Color-coded bounding boxes** around every detected object.
- **Readable object labels** with automatic black/white text contrast.
- **Confidence scores** displayed as percentages (e.g., `person 86.6%`).
- **Class-wise object counting** showing only classes detected in the current frame.
- **Total object count** highlighted in a summary card.
- **Live FPS display** to monitor detection performance.
- **Start and Stop controls** (plus `Exit`), with single-worker protection so two video sources cannot run simultaneously.
- **Sample video support** via a file picker supporting `.mp4`, `.avi`, `.mov`, and `.mkv` files from any folder.
- **Error handling** for unavailable webcams, camera disconnects, missing/corrupted/unsupported video files, and prediction errors.
- **Responsive threaded GUI** that keeps Tkinter responsive during YOLO inference and resets counts automatically when switching sources.
- **Single model load per session** — YOLOv8 Nano is loaded once and reused when switching between webcam and sample videos.

---

## Technologies Used

- **Python** (`3.10+`)
- **YOLOv8 Nano** (`yolov8n.pt` pretrained model)
- **Ultralytics** (YOLO model loading and inference)
- **OpenCV** (`opencv-python` for video capture, image processing, and drawing)
- **NumPy** (frame array handling)
- **Tkinter** (built-in Python desktop GUI framework)
- **Pillow** (`ImageTk` for displaying OpenCV frames inside Tkinter)

---

## System Architecture

```mermaid
flowchart TD
    A["Webcam / Sample Video"] --> B["OpenCV"]
    B --> C["YOLOv8 Nano"]
    C --> D["Object Detection"]
    D --> E["Object Counter"]
    E --> F["Display Results in GUI"]
```

---

## Project Structure

```text
Real-Time Object Detection/
├── gui.py                 # Tkinter desktop GUI and background worker thread
├── main.py                # Standalone OpenCV webcam mode (side-panel overlay)
├── detector.py            # ObjectDetector class (YOLOv8 Nano inference & drawing)
├── counter.py             # ObjectCounter class (per-frame class & total counts)
├── config.py              # Central configuration and CWD-independent paths
├── requirements.txt       # Direct Python dependencies with version constraints
├── .gitignore             # Excludes .venv, cache, downloaded weights, and temp files
├── README.md              # Project documentation
├── models/
│   ├── .gitkeep
│   └── yolov8n.pt         # Auto-downloaded on first run (ignored by Git)
├── outputs/
│   ├── .gitkeep
│   └── bus_detected.jpg   # Sample output image from detector testing
├── sample_videos/
│   └── .gitkeep           # Optional folder for local test videos
└── tests/
    └── test_system.py     # Lightweight automated unit & error-handling tests
```

---

## Installation Guide

### 1. Install Python
Install **Python 3.10 or newer** (64-bit) from [python.org](https://www.python.org/downloads/).  
On Windows, make sure to check **"Add Python to PATH"** during installation.

### 2. Create a Virtual Environment
Open a terminal inside the project folder and create `.venv`:

```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment
**Windows PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt (CMD):**
```cmd
.venv\Scripts\activate.bat
```

> If PowerShell blocks `Activate.ps1`, see **PowerShell Activation Troubleshooting** below — or skip activation and run Python directly using `.\.venv\Scripts\python.exe`.

### 4. Upgrade pip and Install Dependencies
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

This installs `ultralytics`, `opencv-python`, `numpy`, and `Pillow` (along with required sub-dependencies such as PyTorch).

### 5. Automatic YOLO Model Download
You do **not** need to download `yolov8n.pt` manually. The first time you start detection, Ultralytics automatically downloads `yolov8n.pt` into `models/yolov8n.pt` and reuses that local file on every future run.

---

## Running the Project

### Desktop GUI (Recommended)
Run from the project folder in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe gui.py
```

#### Using Webcam Mode
1. Click **Start Webcam**.
2. Wait briefly while YOLOv8 Nano loads (first run only) and the camera initializes.
3. View live bounding boxes, labels, confidence percentages, per-class counts, total count, and FPS.
4. Click **Stop Detection** to release the webcam while keeping the app open.

#### Using Sample Video Mode
1. Click **Start Sample Video**.
2. Select an **MP4, AVI, MOV, or MKV** video file from any folder.
3. Detection runs continuously until the video ends naturally (`Stopped (Video Finished)`) or you click **Stop Detection**.
4. You can switch freely between **Webcam** and **Sample Video** after stopping the active source. Click **Exit** (or close the window) to stop processing and release resources safely.

### Standalone OpenCV Mode (Optional)
To run webcam detection without the Tkinter GUI:

```powershell
.\.venv\Scripts\python.exe main.py
```

Press **`Q`** or **`ESC`** to quit.

### Running Automated Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Configuration (`config.py`)

Edit [config.py](config.py) to customize the application without changing other code:

| Setting | Default Value | Description |
|---|---|---|
| `MODEL_PATH` | `"models/yolov8n.pt"` | Relative path to the YOLOv8 weights inside the project |
| `RESOLVED_MODEL_PATH` | `BASE_DIR / MODEL_PATH` | Full absolute path so the app works from any terminal directory |
| `CONFIDENCE_THRESHOLD` | `0.40` | Minimum confidence (`0.0`–`1.0`) required to display and count a detection |
| `WEBCAM_INDEX` | `0` | Camera index (`0` is usually the built-in laptop webcam) |
| `FRAME_WIDTH` | `640` | Target webcam frame width in pixels |
| `FRAME_HEIGHT` | `480` | Target webcam frame height in pixels |
| `WINDOW_NAME` | `"Real-Time Object Detection and Counting"` | Title used by the standalone OpenCV window (`main.py`) |

---

## Sample Output

Below is an actual detection output generated by `ObjectDetector` on Ultralytics' bundled `bus.jpg` sample image (`conf=0.40`), detecting **1 bus** and **3 persons** (**4 total objects**):

![Sample YOLOv8 detection output on bus.jpg](outputs/bus_detected.jpg)

Actual saved test/output images are stored in the `outputs/` folder.

---

## Troubleshooting

### PowerShell Activation Troubleshooting
If running `.\.venv\Scripts\Activate.ps1` shows *"running scripts is disabled on this system"*, Windows' default PowerShell execution policy is blocking local scripts. You have three safe options:

1. **Recommended (no system change needed):** Run commands directly with `.\.venv\Scripts\python.exe gui.py`.
2. **Use Command Prompt:** Run `.venv\Scripts\activate.bat`.
3. **Allow local scripts for your user only:**
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```

### Webcam Will Not Open
- Close other apps using the camera (Zoom, Teams, browser tabs, Camera app).
- Check **Windows Settings → Privacy & security → Camera** and ensure desktop apps are allowed to access the camera.
- If using an external USB webcam, try changing `WEBCAM_INDEX` in `config.py` from `0` to `1`.

### Sample Video Error
- Confirm the file exists, is not empty or corrupted, and uses a codec supported by your OpenCV/FFmpeg build.
- Supported file dialog formats are `.mp4`, `.avi`, `.mov`, and `.mkv`.

### Low FPS on CPU
- By default, `pip install -r requirements.txt` installs the CPU build of PyTorch. Closing heavy background apps helps, and lowering `FRAME_WIDTH`/`FRAME_HEIGHT` in `config.py` can improve speed.

---

## Project Limitations

- **Frame-based counting only:** Displayed counts represent objects detected in the **current video frame**. The system does **not** track unique objects across frames, so the same person or object moving across multiple frames is counted in each frame where it appears.
- **Pretrained classes only:** YOLOv8 Nano recognizes the 80 standard COCO object classes out of the box.
- **CPU inference by default:** Real-time frame rate depends on your CPU unless CUDA-enabled PyTorch is installed manually.
- **Cosmetic label edge clipping:** Bounding-box labels right against the far-right border of a frame may clip slightly at the edge of the video area.

---

## Future Enhancements

- Object tracking with persistent IDs (e.g., ByteTrack / BoT-SORT)
- Unique object counting across video frames or crossing lines
- Optional GPU acceleration using CUDA-enabled PyTorch
- Recording annotated video output to `outputs/`
- Exporting detection summaries and count reports (CSV / JSON)

---

## Author

- **Name:** Jaffar Malik
- **GitHub:** [https://github.com/Malik2627](https://github.com/Malik2627)
