import os
from pathlib import Path
import yaml
from dotenv import load_dotenv

# Load .env file at module import
load_dotenv()

DEFAULT_CONFIG_PATH = Path("config/config.yaml")

class AppConfig:
    """Central configuration class that parses config.yaml and applies environment overrides."""
    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = os.getenv("CONFIG_PATH", str(DEFAULT_CONFIG_PATH))
        
        self.config_path = Path(config_path)
        self.config = {}
        self.load_config()

    def load_config(self):
        if self.config_path.exists():
            with open(self.config_path, "r") as f:
                try:
                    self.config = yaml.safe_load(f) or {}
                except Exception as e:
                    print(f"Error reading configuration file: {e}. Using defaults.")
                    self.config = {}
        else:
            print(f"Config file not found at {self.config_path}. Using defaults.")
            self.config = {}

        # Default fallback values structure
        self.config.setdefault("camera", {})
        self.config["camera"].setdefault("index", 0)
        self.config["camera"].setdefault("width", 640)
        self.config["camera"].setdefault("height", 480)
        self.config["camera"].setdefault("fps", 30)

        self.config.setdefault("features", {})
        self.config["features"].setdefault("ear_threshold", 0.22)
        self.config["features"].setdefault("mar_threshold", 0.60)
        self.config["features"].setdefault("blink_window_seconds", 60)
        self.config["features"].setdefault("perclos_window_seconds", 60)

        self.config.setdefault("head_pose", {})
        self.config["head_pose"].setdefault("yaw_threshold", 30.0)
        self.config["head_pose"].setdefault("pitch_threshold", 20.0)
        self.config["head_pose"].setdefault("roll_threshold", 20.0)

        self.config.setdefault("temporal", {})
        self.config["temporal"].setdefault("smoothing_window", 10)
        self.config["temporal"].setdefault("drowsy_duration", 2.0)
        self.config["temporal"].setdefault("distracted_duration", 2.5)

        self.config.setdefault("alerts", {})
        self.config["alerts"].setdefault("cooldown_seconds", 60)
        self.config["alerts"].setdefault("twilio_enabled", False)
        self.config["alerts"].setdefault("email_enabled", False)
        self.config["alerts"].setdefault("emergency_phone_number", "")
        self.config["alerts"].setdefault("alert_email", "")

        self.config.setdefault("database", {})
        self.config["database"].setdefault("db_path", "data/driver_monitoring.db")

        self.config.setdefault("privacy", {})
        self.config["privacy"].setdefault("save_evidence_frames", False)
        self.config["privacy"].setdefault("evidence_dir", "data/evidence")

        # Environment variable overrides
        env_camera_idx = os.getenv("CAMERA_INDEX")
        if env_camera_idx is not None and env_camera_idx != "":
            try:
                self.config["camera"]["index"] = int(env_camera_idx)
            except ValueError:
                self.config["camera"]["index"] = env_camera_idx

        # Twilio SMS credentials from env
        for key in ["TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_PHONE_NUMBER", "EMERGENCY_PHONE_NUMBER"]:
            val = os.getenv(key)
            if val:
                self.config["alerts"][key.lower()] = val
                if key == "EMERGENCY_PHONE_NUMBER":
                    self.config["alerts"]["emergency_phone_number"] = val

        # SMTP Email credentials from env
        for key in ["SMTP_HOST", "SMTP_PORT", "SMTP_USERNAME", "SMTP_PASSWORD", "ALERT_EMAIL", "EMAIL_PROVIDER"]:
            val = os.getenv(key)
            if val:
                self.config["alerts"][key.lower()] = val
                if key == "ALERT_EMAIL":
                    self.config["alerts"]["alert_email"] = val
                if key == "SMTP_PORT":
                    try:
                        self.config["alerts"]["smtp_port"] = int(val)
                    except ValueError:
                        pass

    @property
    def camera(self):
        return self.config["camera"]

    @property
    def features(self):
        return self.config["features"]

    @property
    def head_pose(self):
        return self.config["head_pose"]

    @property
    def temporal(self):
        return self.config["temporal"]

    @property
    def alerts(self):
        return self.config["alerts"]

    @property
    def database(self):
        return self.config["database"]

    @property
    def privacy(self):
        return self.config["privacy"]
