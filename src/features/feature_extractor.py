import time
from collections import deque
from typing import Dict, Any, Optional
import numpy as np

from src.detection.landmark_detector import LandmarkExtractor
from src.features.eye_features import calculate_ear
from src.features.mouth_features import calculate_mar
from src.features.head_pose import estimate_head_pose

class FeatureExtractor:
    """Combines facial landmarks extraction and computes both spatial features 
    (EAR, MAR, Head Pose) and temporal features (Blinks, PERCLOS, blink rate).
    """
    def __init__(self, config: Any):
        self.config = config
        self.ear_threshold = config.features["ear_threshold"]
        self.blink_window = config.features["blink_window_seconds"]
        self.perclos_window = config.features["perclos_window_seconds"]
        
        # Temporal state tracking
        self.eye_state_history = deque()  # stores (timestamp, is_closed)
        self.blink_history = deque()      # stores timestamps of blink events
        self.blink_count = 0
        
        self.is_eye_closed = False
        self.eye_closed_start_time = 0.0
        self.last_blink_duration = 0.0

    def extract_features(self, face_landmarks: Any, img_w: int, img_h: int) -> Dict[str, Any]:
        """Calculates features for a single face landmarks object.
        
        Returns a dict containing:
        left_ear, right_ear, avg_ear, mar, yaw, pitch, roll
        """
        # 1. Eye features
        left_eye_pts, right_eye_pts = LandmarkExtractor.get_eye_points(face_landmarks, img_w, img_h)
        left_ear = calculate_ear(left_eye_pts)
        right_ear = calculate_ear(right_eye_pts)
        avg_ear = (left_ear + right_ear) / 2.0

        # 2. Mouth features
        mouth_pts = LandmarkExtractor.get_mouth_points(face_landmarks, img_w, img_h)
        mar = calculate_mar(mouth_pts["corners"], mouth_pts["centers"])

        # 3. Head pose features
        head_pose_pts = LandmarkExtractor.get_head_pose_points(face_landmarks, img_w, img_h)
        yaw, pitch, roll = estimate_head_pose(head_pose_pts, img_w, img_h)

        # 4. Compile spatial dict
        features = {
            "left_ear": left_ear,
            "right_ear": right_ear,
            "avg_ear": avg_ear,
            "mar": mar,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll
        }

        # 5. Add temporal calculations
        now = time.time()
        temporal_metrics = self.update_temporal_features(avg_ear, now)
        features.update(temporal_metrics)

        return features

    def update_temporal_features(self, avg_ear: float, now: float) -> Dict[str, Any]:
        """Updates internal eye closed queues to count blinks and compute PERCLOS."""
        is_closed = avg_ear < self.ear_threshold
        self.eye_state_history.append((now, is_closed))

        # Clean up old eye state history
        while self.eye_state_history and self.eye_state_history[0][0] < (now - self.perclos_window):
            self.eye_state_history.popleft()

        # Compute PERCLOS (percentage of time eyes are closed over the window)
        closed_frames = sum(1 for _, closed in self.eye_state_history if closed)
        total_frames = len(self.eye_state_history)
        perclos = (closed_frames / total_frames) if total_frames > 0 else 0.0

        # Blink event detection logic
        eye_closure_time = 0.0
        if is_closed:
            if not self.is_eye_closed:
                self.is_eye_closed = True
                self.eye_closed_start_time = now
            else:
                eye_closure_time = now - self.eye_closed_start_time
        else:
            if self.is_eye_closed:
                self.is_eye_closed = False
                self.last_blink_duration = now - self.eye_closed_start_time
                
                # A normal blink lasts between 0.08 and 0.4 seconds.
                # If the eye closure was too long (e.g. micro-sleep > 1.5s), it's not a normal blink,
                # but we still count it or clean it up. Let's record blinks that are under 1.5s.
                if 0.05 <= self.last_blink_duration <= 1.5:
                    self.blink_history.append(now)
                    self.blink_count += 1

        # Clean up old blinks
        while self.blink_history and self.blink_history[0] < (now - self.blink_window):
            self.blink_history.popleft()

        # Blink frequency: blinks per minute
        blink_freq = len(self.blink_history)
        # If the monitoring session is shorter than the window, normalize it
        if self.eye_state_history:
            elapsed = now - self.eye_state_history[0][0]
            if 0 < elapsed < self.blink_window:
                blink_freq = len(self.blink_history) * (60.0 / elapsed)
            elif elapsed >= self.blink_window:
                blink_freq = len(self.blink_history) * (60.0 / self.blink_window)

        return {
            "blink_count": self.blink_count,
            "blink_frequency": blink_freq,
            "blink_duration": self.last_blink_duration if not is_closed else 0.0,
            "eye_closure_duration": eye_closure_time,
            "perclos": perclos
        }

    def reset(self):
        """Resets the history tracking states."""
        self.eye_state_history.clear()
        self.blink_history.clear()
        self.blink_count = 0
        self.is_eye_closed = False
        self.eye_closed_start_time = 0.0
        self.last_blink_duration = 0.0
