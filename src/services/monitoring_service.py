import os
import cv2
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional

from src.utils.config import AppConfig
from src.camera.webcam import WebcamStream
from src.detection.face_detector import MediaPipeFaceDetector
from src.features.feature_extractor import FeatureExtractor
from src.inference.predictor import Predictor
from src.inference.temporal_filter import TemporalFilter
from src.alerts.alert_manager import AlertManager
from src.logging.event_logger import EventLogger

LIVE_STATUS_PATH = "data/live_status.json"
LIVE_FRAME_PATH = "data/live_frame.jpg"

class MonitoringService:
    """The central pipeline coordinator that runs the camera capture, detection, feature engineering,
    ML prediction, temporal filtering, alerts, database event logging, and dashboard updates.
    """
    def __init__(self, config_path: Optional[str] = None):
        self.config = AppConfig(config_path)
        
        # Initialize pipeline modules
        self.db = EventLogger(self.config.database["db_path"])
        self.face_detector = MediaPipeFaceDetector(
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.feature_extractor = FeatureExtractor(self.config)
        self.predictor = Predictor()
        self.temporal_filter = TemporalFilter(self.config)
        self.alert_manager = AlertManager(self.config)

        # State transition logger control
        self.last_logged_state = "ALERT"
        self.last_logged_risk = "LOW"
        
        # Directory initialization
        os.makedirs("data", exist_ok=True)

    def run(self, camera_src: Optional[Any] = None, headless: bool = False, demo_mode: bool = False):
        """Starts and runs the real-time processing loop."""
        # 1. Resolve camera source (priority: argument > config > default 0)
        if camera_src is None:
            camera_src = self.config.camera["index"]
            
        print(f"[INFO] Initializing Camera Source: {camera_src}")
        camera = WebcamStream(
            src=camera_src,
            width=self.config.camera["width"],
            height=self.config.camera["height"],
            fps=self.config.camera["fps"]
        )
        
        try:
            camera.start()
        except Exception as e:
            print(f"[ERROR] Could not start webcam stream: {e}")
            self.write_status_json({
                "state": "OFFLINE", "risk_level": "LOW", "confidence": 0.0,
                "error": str(e), "timestamp": datetime.now().isoformat()
            })
            return

        print("[INFO] Safety Monitoring Pipeline Started. Press 'q' in the window to quit.")
        
        prev_time = time.time()
        fps = 0
        frame_count = 0
        
        try:
            while camera.started:
                start_time = time.time()
                grabbed, frame = camera.read()
                
                if not grabbed or frame is None:
                    time.sleep(0.01)
                    continue
                    
                frame_count += 1
                h, w, _ = frame.shape
                
                # 2. Calculate FPS every 15 frames
                if frame_count % 15 == 0:
                    curr_time = time.time()
                    fps = int(15 / (curr_time - prev_time))
                    prev_time = curr_time

                # 3. Detect faces
                faces = self.face_detector.detect_faces(frame)
                num_faces = len(faces)
                
                # Default current state variables
                state = "ALERT"
                risk_level = "LOW"
                confidence = 1.0
                prob_dict = {"ALERT": 1.0, "DROWSY": 0.0, "DISTRACTED": 0.0}
                features = {}
                
                # 4. Process based on face count
                if num_faces == 0:
                    state = "NO_FACE"
                    prob_dict = {"ALERT": 0.0, "DROWSY": 0.0, "DISTRACTED": 1.0}  # treat face missing as alert threat
                    confidence = 1.0
                    self.feature_extractor.reset()
                elif num_faces > 1:
                    state = "MULTIPLE_FACES"
                    confidence = 1.0
                    # Standard warning overlay
                    cv2.putText(frame, "WARNING: MULTIPLE FACES DETECTED", (30, h - 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                    # Process the first face
                    face = faces[0]
                    features = self.feature_extractor.extract_features(face["landmarks"], w, h)
                else:
                    # Exactly one face - normal feature extraction and prediction
                    face = faces[0]
                    
                    # Draw Bounding Box
                    x, y, fw, fh = face["bbox"]
                    cv2.rectangle(frame, (x, y), (x + fw, y + fh), (255, 255, 255), 2)
                    
                    # Extract EAR, MAR, Head Pose, Blinks, etc.
                    features = self.feature_extractor.extract_features(face["landmarks"], w, h)
                    
                    # Predict state from features
                    state, confidence, prob_dict = self.predictor.predict(features)

                # 5. Temporal Filtering & Decisions
                decision = self.temporal_filter.process(state, prob_dict, timestamp=start_time)
                smoothed_state = decision["smoothed_state"]
                smoothed_confidence = decision["confidence"]
                risk_level = decision["risk_level"]
                should_send_alert = decision["should_send_alert"]
                alert_type = decision["alert_type"]
                
                # Replace active states with smoothed ones
                if num_faces == 1:
                    state = smoothed_state
                    confidence = smoothed_confidence
                elif num_faces == 0:
                    state = "NO_FACE"
                    # If face missing for a sustained duration (e.g. >3.0s), evaluate as high risk distraction
                    if decision["distracted_duration"] > 3.0:
                        risk_level = "HIGH"

                # 6. Database Logging & External Alert dispatch
                # We log to DB when a transition occurs to DROWSY/DISTRACTED or when an alert notification is sent
                is_transition = (smoothed_state != self.last_logged_state) or (risk_level != self.last_logged_risk)
                should_log_db = should_send_alert or (is_transition and smoothed_state in ["DROWSY", "DISTRACTED"])
                
                alert_channels = []
                if should_send_alert:
                    if self.config.alerts["twilio_enabled"]:
                        alert_channels.append("sms")
                    if self.config.alerts["email_enabled"]:
                        alert_channels.append("email")
                    alert_channels.append("local_alarm")

                if should_log_db:
                    event_record = {
                        "timestamp": datetime.now().isoformat(),
                        "state": state,
                        "risk_level": risk_level,
                        "confidence": confidence,
                        "ear": features.get("avg_ear", 0.0),
                        "mar": features.get("mar", 0.0),
                        "yaw": features.get("yaw", 0.0),
                        "pitch": features.get("pitch", 0.0),
                        "roll": features.get("roll", 0.0),
                        "duration_seconds": max(decision["drowsy_duration"], decision["distracted_duration"]),
                        "alert_sent": 1 if should_send_alert else 0,
                        "alert_channel": ",".join(alert_channels) if alert_channels else None,
                        "evidence_path": str(LIVE_FRAME_PATH) if self.config.privacy["save_evidence_frames"] else None
                    }
                    self.db.log_event(event_record)
                    self.last_logged_state = smoothed_state
                    self.last_logged_risk = risk_level

                # 7. Dispatch Warning Alarms (Local synchronously, external asynchronously)
                self.alert_manager.trigger_alerts(
                    state=state,
                    risk_level=risk_level,
                    confidence=confidence,
                    details=features,
                    send_external=should_send_alert,
                    is_demo=demo_mode
                )

                # 8. Render Visual Text Overlay on the frame
                self.overlay_hud(frame, state, risk_level, confidence, features, fps)

                # 9. Save status files for Inter-Process Communication with Streamlit
                self.write_status_json({
                    "state": state,
                    "risk_level": risk_level,
                    "confidence": confidence,
                    "ear": features.get("avg_ear", 0.0),
                    "mar": features.get("mar", 0.0),
                    "yaw": features.get("yaw", 0.0),
                    "pitch": features.get("pitch", 0.0),
                    "roll": features.get("roll", 0.0),
                    "blinks": features.get("blink_count", 0),
                    "perclos": features.get("perclos", 0.0),
                    "fps": fps,
                    "timestamp": datetime.now().isoformat()
                })
                # Save annotated frame for streamlit refresh
                cv2.imwrite(LIVE_FRAME_PATH, frame)

                # 10. Draw GUI window (if not headless)
                if not headless:
                    cv2.imshow("AI Driver Safety Monitor", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                        
                # Yield processing power
                elapsed = time.time() - start_time
                delay = max(0.001, (1.0 / self.config.camera["fps"]) - elapsed)
                time.sleep(delay)

        finally:
            print("[INFO] Cleaning up camera and detectors...")
            camera.stop()
            self.face_detector.close()
            cv2.destroyAllWindows()

    def write_status_json(self, status: Dict[str, Any]):
        """Writes real-time diagnostic indicators to live_status.json safely."""
        try:
            # Atomic write to avoid file read race-conditions
            temp_path = f"{LIVE_STATUS_PATH}.tmp"
            with open(temp_path, "w") as f:
                json.dump(status, f, indent=2)
            os.replace(temp_path, LIVE_STATUS_PATH)
        except Exception as e:
            print(f"[WARNING] Failed to write live status JSON: {e}")

    def overlay_hud(self, frame: Any, state: str, risk: str, conf: float, features: Dict[str, Any], fps: int):
        """Draws telemetry status overlays onto the OpenCV display frame."""
        h, w, _ = frame.shape
        
        # Color coding: Green (Alert), Red (Drowsy), Orange (Distracted), Gray (Unknown)
        color = (0, 213, 115)  # Green
        if state == "DROWSY":
            color = (75, 75, 255)  # Red
        elif state == "DISTRACTED":
            color = (26, 159, 255)  # Orange (BGR)
        elif state in ["NO_FACE", "UNKNOWN"]:
            color = (140, 125, 116)  # Gray BGR

        # Semi-transparent sidebar overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (280, 360), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

        # Telemetry Text
        cv2.putText(frame, "DRIVER MONITOR", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.line(frame, (20, 45), (270, 45), (100, 100, 100), 1)

        cv2.putText(frame, f"STATUS      : {state}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(frame, f"RISK        : {risk}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(frame, f"CONFIDENCE  : {conf * 100:.1f}%", (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.putText(frame, f"EAR         : {features.get('avg_ear', 0.0):.2f}", (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"MAR         : {features.get('mar', 0.0):.2f}", (20, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        
        yaw = features.get('yaw', 0.0)
        pitch = features.get('pitch', 0.0)
        roll = features.get('roll', 0.0)
        cv2.putText(frame, f"YAW         : {yaw:.1f}", (20, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"PITCH       : {pitch:.1f}", (20, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"ROLL        : {roll:.1f}", (20, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        blinks = features.get('blink_count', 0)
        perclos = features.get('perclos', 0.0)
        cv2.putText(frame, f"BLINKS (PC) : {blinks} ({perclos * 100:.1f}%)", (20, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS         : {fps}", (20, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Red corner flashing indicator during HIGH/CRITICAL alert state
        if risk in ["HIGH", "CRITICAL"]:
            pulse = int((time.time() * 5) % 2)
            if pulse == 0:
                cv2.circle(frame, (w - 30, 30), 15, (0, 0, 255), -1)
                cv2.putText(frame, "DANGER", (w - 110, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
