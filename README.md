# Real-Time Driver Drowsiness & Distraction Detection System

A production-quality, modular, and extensible AI-powered safety platform. The system uses computer vision and machine learning (SVM) to analyze driver facial landmarks in real-time, detecting drowsiness (eyes closed, yawning) and distraction (looking down, head turned away). It logs safety incidents to an SQLite database, exposes a REST API, and displays live metrics on an interactive Streamlit dashboard.

---

## Key Features
* **Non-Blocking Multithreaded Capture:** Camera acquisition runs on a separate thread to prevent API network requests from freezing the live stream.
* **Feature Engineering:** Real-time computation of Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), Blinking frequency, Eye closure duration, PERCLOS, and Head Pose (Yaw, Pitch, Roll).
* **Machine Learning Pipeline:** SVM model trained with Scikit-Learn to categorize ALERT, DROWSY, and DISTRACTED states.
* **Temporal Decision Smoothing:** Prevents false alarms from single bad frames using rolling probability smoothing, consecutive frame counters, and alarm cooldown periods.
* **Multi-Channel Alerting:** Local auditory alarms fall back to text logs in headless states, with optional twilio SMS notifications and SMTP email alerts.
* **Incident Event Logging:** Multi-process SQLite database repository stores detailed event statistics.
* **REST API Server:** FastAPI backend provides endpoints for health checks, live telemetry status, historical queries, and manually triggered test notifications.
* **Streamlit Dashboard UI:** Clean web interface showing live webcam streams, real-time signal line charts, event tables, and aggregate analytics histograms.

---

## System Architecture

```mermaid
flowchart TD
    A[Webcam / Video Source] -->|OpenCV Thread| B[MediaPipe Face Mesh]
    B -->|468 Landmarks| C[Landmark Extractor]
    C -->|Pixel Coordinates| D[Feature Extractor]
    D -->|EAR, MAR, Head Pose| E[Predictor Engine]
    E -->|SVM Class Probs| F[Temporal Decision Engine]
    
    F -->|If Triggered & Cooldown OK| G[Alert Manager]
    F -->|State Transitions| H[SQLite Database]
    
    G -->|Threaded| I[Local Sound Alarm]
    G -->|Threaded SMS| J[Twilio Alert Provider]
    G -->|Threaded Email| K[SMTP Email Provider]
    
    H -->|Query Logs| L[FastAPI Backend]
    H -->|Live Telemetry IPC| M[Streamlit Dashboard]
    L -->|Fetch API Stats| M
```

---

## Installation & Setup

### 1. Clone & Set Up Virtual Environment
```bash
# Clone the repository
git clone https://github.com/your-username/driver-safety-monitor.git
cd driver-safety-monitor

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install requirements using pip
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy the template and fill in your Twilio/SMTP credentials if you want to test SMS/email alerts.
```bash
cp .env.example .env
```

---

## Running the Machine Learning Pipeline

Before running the application, generate simulated features and train the SVM classifier:

```bash
# 1. Generate realistic synthetic driver feature datasets
python scripts/generate_features.py

# 2. Train candidate models, select best, and serialize artifacts
python scripts/train_model.py

# 3. Evaluate the best model and export diagnostic charts
python scripts/evaluate_model.py
```
This writes the model, scaler, and metadata to the `models/` directory, and outputs evaluation charts (`models/confusion_matrix.png`, `models/roc_curve.png`).

---

## Execution Guide

To run the full platform locally, launch the following three services:

### 1. Real-Time Detection Loop
Start the main OpenCV monitoring loop. It reads frames, estimates state, updates database logs, and writes IPC state variables.
```bash
# Run using default webcam (camera index 0)
python -m src.main

# Run in Headless mode (no local GUI windows - great for Docker)
python -m src.main --headless

# Run in Demo Simulation mode (mocks Twilio/SMTP notifications)
python -m src.main --demo

# View available arguments
python -m src.main --help
```

### 2. FastAPI REST Backend
Start the FastAPI server. It hosts the endpoints at `http://127.0.0.1:8000`.
```bash
uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Streamlit Analytics Dashboard
Run the Streamlit frontend. It opens automatically in your web browser at `http://localhost:8501`.
```bash
streamlit run dashboard/streamlit_app.py
```

---

## Deployment (Docker)

To run the FastAPI and Streamlit dashboard together inside Docker containers:

```bash
# Build and start services using Docker Compose
docker-compose up --build
```
* **FastAPI Docs:** `http://localhost:8000/docs`
* **Streamlit UI:** `http://localhost:8501`

> [!WARNING]
> **Docker Camera Limitations**
> The webcam capture pipeline (`cv2.VideoCapture`) runs on the host OS. Running video stream acquisition inside Docker containers is OS-dependent and restricted by default on Windows/macOS. For containerized deployments, run the camera loop `python -m src.main --headless` directly on the host machine, while Docker handles the database, FastAPI, and Streamlit dashboard.

---

## Project Structure
```text
driver-drowsiness-detection/
├── config/
│   └── config.yaml               # Feature thresholds, temporal, and camera settings
├── src/
│   ├── camera/
│   │   └── webcam.py             # Threaded OpenCV camera stream reader
│   ├── detection/
│   │   ├── face_detector.py      # MediaPipe Face Mesh detector wrapper
│   │   └── landmark_detector.py  # Mappings to pixel coordinates
│   ├── features/
│   │   ├── eye_features.py       # EAR calculations
│   │   ├── mouth_features.py     # MAR calculations
│   │   ├── head_pose.py          # solvePnP pose estimator (Yaw, Pitch, Roll)
│   │   └── feature_extractor.py  # Spatial-temporal metrics aggregator
│   ├── inference/
│   │   ├── predictor.py          # Serialized classifier inference
│   │   └── temporal_filter.py    # Timelines and Risk-scoring logic
│   ├── alerts/
│   │   ├── alert_manager.py      # Alert dispatcher (local, SMS, email)
│   │   ├── local_alarm.py        # winsound beep alert trigger
│   │   ├── twilio_alert.py       # Twilio SMS provider
│   │   └── email_alert.py        # SMTP email provider
│   ├── logging/
│   │   └── event_logger.py       # SQLite database logging interface
│   ├── services/
│   │   └── monitoring_service.py # Core orchestrator service
│   └── main.py                   # System CLI entrypoint
├── api/
│   ├── app.py                    # FastAPI server
│   └── schemas.py                # Pydantic validation schemas
├── dashboard/
│   └── streamlit_app.py          # Streamlit user interface
├── tests/                        # Pytest test modules
├── scripts/                      # ML pipeline scripts (Train, Eval, notebooks gen)
└── models/                       # Model artifacts and model card
```
