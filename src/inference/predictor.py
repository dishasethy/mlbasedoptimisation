import os
import json
import joblib
import numpy as np
from typing import Dict, Any, Tuple

class Predictor:
    """Handles loading model artifacts and performs real-time classification inference."""
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.model = None
        self.scaler = None
        self.metadata = None
        self.feature_names = []
        self.class_names = []
        self.load_assets()

    def load_assets(self):
        """Loads and validates the serialized model, scaler, and metadata JSON files."""
        model_path = os.path.join(self.models_dir, "drowsiness_model.pkl")
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        meta_path = os.path.join(self.models_dir, "metadata.json")

        if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(meta_path)):
            raise FileNotFoundError(
                f"Model assets not found in {self.models_dir}. "
                "Please run scripts/train_model.py first."
            )

        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            with open(meta_path, "r") as f:
                self.metadata = json.load(f)
            
            self.feature_names = self.metadata["features"]
            self.class_names = self.metadata["classes"]
        except Exception as e:
            raise RuntimeError(f"Error loading model files: {e}")

    def predict(self, features: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
        """Performs scaled model prediction based on the input feature dictionary.
        
        features: dictionary containing 'left_ear', 'right_ear', 'avg_ear', 'mar', 'yaw', 'pitch', 'roll'
        
        Returns:
        (predicted_class_name, confidence, class_probabilities_dict)
        """
        # Build the feature vector in the exact order metadata expects
        feature_vector = []
        for feat in self.feature_names:
            if feat not in features:
                raise ValueError(f"Required feature '{feat}' is missing from feature extractor output.")
            feature_vector.append(features[feat])

        # Prepare for scaling (requires 2D input array)
        x = np.array([feature_vector], dtype=np.float32)
        x_scaled = self.scaler.transform(x)

        # Run model inference
        # SVM model trained with probability=True outputs class probabilities
        probs = self.model.predict_proba(x_scaled)[0]
        pred_idx = np.argmax(probs)
        pred_class = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])

        # Form class probability dictionary
        prob_dict = {self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))}

        return pred_class, confidence, prob_dict
