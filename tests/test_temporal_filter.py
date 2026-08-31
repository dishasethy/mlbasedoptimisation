import pytest
import time
from src.inference.temporal_filter import TemporalFilter

class MockConfig:
    """Mock config structure specifically tailored for rapid testing timelines."""
    def __init__(self):
        self.temporal = {
            "smoothing_window": 3,
            "drowsy_duration": 0.5,       # 500 milliseconds warning trigger
            "distracted_duration": 0.5
        }
        self.alerts = {
            "cooldown_seconds": 1.0       # 1 second cooldown
        }

def test_temporal_filter_logic():
    config = MockConfig()
    tf = TemporalFilter(config)

    probs_alert = {"ALERT": 1.0, "DROWSY": 0.0, "DISTRACTED": 0.0}
    probs_drowsy = {"ALERT": 0.0, "DROWSY": 1.0, "DISTRACTED": 0.0}

    t0 = 1000.0  # Simulated start time stamp

    # 1. Initial ALERT frame
    res = tf.process("ALERT", probs_alert, t0)
    assert res["smoothed_state"] == "ALERT"
    assert not res["should_send_alert"]
    assert res["risk_level"] == "LOW"

    # 2. First DROWSY frame -> no alert (requires sustained duration)
    res = tf.process("DROWSY", probs_drowsy, t0 + 0.1)
    # The smoothed state might still be alert or mixed, but alert must be False
    assert not res["should_send_alert"]

    # 3. Second DROWSY frame at t0 + 0.3 (elapsed = 0.2s, which is < 0.5s threshold)
    res = tf.process("DROWSY", probs_drowsy, t0 + 0.3)
    assert not res["should_send_alert"]

    # 4. Third DROWSY frame at t0 + 0.7 (elapsed = 0.4s from start detection time t0+0.3, < 0.5s threshold)
    res = tf.process("DROWSY", probs_drowsy, t0 + 0.7)
    assert res["smoothed_state"] == "DROWSY"
    assert not res["should_send_alert"]

    # Fourth DROWSY frame at t0 + 0.9 (elapsed = 0.6s from start detection time, > 0.5s threshold)
    res = tf.process("DROWSY", probs_drowsy, t0 + 0.9)
    assert res["should_send_alert"]
    assert res["alert_type"] == "DROWSY"
    assert res["risk_level"] == "HIGH"

    # 5. Immediate next frame at t0 + 1.0 -> no alert should send (cooldown active)
    res = tf.process("DROWSY", probs_drowsy, t0 + 1.0)
    assert not res["should_send_alert"]  # Blocked by cooldown!

    # 6. Push elapsed time past 1.0s cooldown limit (t0 + 0.9 + 1.1 = t0 + 2.0)
    # New alert should fire if state remains DROWSY
    res = tf.process("DROWSY", probs_drowsy, t0 + 2.1)
    assert res["should_send_alert"]

    # 7. Test state recovery back to ALERT
    # Send ALERT frames to fill the smoothing window size (3 frames)
    tf.process("ALERT", probs_alert, t0 + 2.0)
    tf.process("ALERT", probs_alert, t0 + 2.1)
    res = tf.process("ALERT", probs_alert, t0 + 2.2)
    assert res["smoothed_state"] == "ALERT"
    assert tf.drowsy_start_time is None  # Timer successfully reset!
