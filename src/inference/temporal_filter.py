import time
from collections import deque
from typing import Dict, Any, Tuple, Optional

class TemporalFilter:
    """Smoothes single-frame classifications over a temporal window and evaluates risk levels."""
    def __init__(self, config: Any):
        self.config = config
        self.smoothing_window_size = config.temporal["smoothing_window"]
        self.drowsy_threshold = config.temporal["drowsy_duration"]
        self.distracted_threshold = config.temporal["distracted_duration"]
        self.cooldown_period = config.alerts["cooldown_seconds"]

        # Queues for temporal smoothing
        self.probability_history = deque(maxlen=self.smoothing_window_size)
        self.prediction_history = deque(maxlen=self.smoothing_window_size)

        # Durations and state timelines
        self.drowsy_start_time = None
        self.distracted_start_time = None
        
        # Cooldown state
        self.last_alert_time = 0.0

    def process(self, raw_state: str, probabilities: Dict[str, float], timestamp: float = None) -> Dict[str, Any]:
        """Processes single-frame classification and outputs a temporally filtered decision.
        
        raw_state: raw class prediction from predictor
        probabilities: raw class probabilities dict from predictor
        timestamp: current epoch time in seconds
        
        Returns:
        dictionary containing: smoothed_state, confidence, drowsy_duration, distracted_duration, 
                              risk_level, should_send_alert, alert_type
        """
        if timestamp is None:
            timestamp = time.time()

        self.prediction_history.append(raw_state)
        self.probability_history.append(probabilities)

        # 1. Calculate smoothed probabilities by averaging over the rolling queue
        classes = list(probabilities.keys())
        avg_probs = {}
        for c in classes:
            avg_probs[c] = sum(p[c] for p in self.probability_history) / len(self.probability_history)
        
        smoothed_state = max(avg_probs, key=avg_probs.get)
        smoothed_confidence = avg_probs[smoothed_state]

        # 2. Check sustained drowsiness
        drowsy_duration = 0.0
        drowsy_sustained = False
        if smoothed_state == "DROWSY":
            if self.drowsy_start_time is None:
                self.drowsy_start_time = timestamp
            else:
                drowsy_duration = timestamp - self.drowsy_start_time
                if drowsy_duration >= self.drowsy_threshold:
                    drowsy_sustained = True
        else:
            self.drowsy_start_time = None

        # 3. Check sustained distraction
        distracted_duration = 0.0
        distracted_sustained = False
        if smoothed_state == "DISTRACTED":
            if self.distracted_start_time is None:
                self.distracted_start_time = timestamp
            else:
                distracted_duration = timestamp - self.distracted_start_time
                if distracted_duration >= self.distracted_threshold:
                    distracted_sustained = True
        else:
            self.distracted_start_time = None

        # 4. Determine risk level scoring
        # LOW -> Normal
        # MEDIUM -> Transitional drowsiness/distraction (under thresholds)
        # HIGH -> Exceeded thresholds (requires warnings/alerts)
        # CRITICAL -> Dangerous sustained state (e.g. twice the warning duration threshold)
        risk_level = "LOW"
        if drowsy_sustained or distracted_sustained:
            if (drowsy_duration > (self.drowsy_threshold * 2.0)) or (distracted_duration > (self.distracted_threshold * 2.0)):
                risk_level = "CRITICAL"
            else:
                risk_level = "HIGH"
        elif (drowsy_duration > 0.0) or (distracted_duration > 0.0):
            risk_level = "MEDIUM"

        # 5. Evaluate if alert notification should fire (applying cooldown period)
        should_send_alert = False
        alert_type = None
        if risk_level in ["HIGH", "CRITICAL"]:
            if drowsy_sustained:
                alert_type = "DROWSY"
            elif distracted_sustained:
                alert_type = "DISTRACTED"
                
            # Fire alert if not inside the cooldown timer
            if (timestamp - self.last_alert_time) >= self.cooldown_period:
                should_send_alert = True
                self.last_alert_time = timestamp

        return {
            "smoothed_state": smoothed_state,
            "confidence": smoothed_confidence,
            "drowsy_duration": drowsy_duration,
            "distracted_duration": distracted_duration,
            "risk_level": risk_level,
            "should_send_alert": should_send_alert,
            "alert_type": alert_type
        }

    def reset(self):
        """Resets temporal counters and queues."""
        self.probability_history.clear()
        self.prediction_history.clear()
        self.drowsy_start_time = None
        self.distracted_start_time = None
        self.last_alert_time = 0.0
