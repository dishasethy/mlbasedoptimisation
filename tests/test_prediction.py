import pytest
import os
from src.inference.predictor import Predictor

def test_model_prediction():
    # Ensure model exists before testing
    if not os.path.exists("models/drowsiness_model.pkl"):
        pytest.skip("Model artifacts not trained/available. Skipping prediction test.")
        
    predictor = Predictor(models_dir="models")
    
    # 1. Test alert features
    alert_features = {
        "left_ear": 0.31,
        "right_ear": 0.31,
        "avg_ear": 0.31,
        "mar": 0.18,
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0
    }
    pred_class, conf, probs = predictor.predict(alert_features)
    assert pred_class == "ALERT"
    assert conf >= 0.5
    assert "ALERT" in probs

    # 2. Test drowsy features (closed eyes)
    drowsy_features = {
        "left_ear": 0.12,
        "right_ear": 0.12,
        "avg_ear": 0.12,
        "mar": 0.18,
        "yaw": 0.0,
        "pitch": -12.0,
        "roll": 0.0
    }
    pred_class, conf, probs = predictor.predict(drowsy_features)
    assert pred_class == "DROWSY"
    assert conf >= 0.5

    # 3. Test distracted features (head turned left)
    distracted_features = {
        "left_ear": 0.30,
        "right_ear": 0.30,
        "avg_ear": 0.30,
        "mar": 0.18,
        "yaw": -35.0,
        "pitch": 0.0,
        "roll": 0.0
    }
    pred_class, conf, probs = predictor.predict(distracted_features)
    assert pred_class == "DISTRACTED"
    assert conf >= 0.5
