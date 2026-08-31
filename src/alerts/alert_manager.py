import time
import threading
from datetime import datetime
from typing import Dict, Any

from src.alerts.local_alarm import LocalAlarm
from src.alerts.twilio_alert import TwilioAlertProvider
from src.alerts.email_alert import EmailAlertProvider

class AlertManager:
    """Orchestrates local and external notifications. Spawns threads to prevent thread blockages."""
    def __init__(self, config: Any):
        self.config = config
        self.local_alarm = LocalAlarm()
        self.twilio = TwilioAlertProvider(config)
        self.email = EmailAlertProvider(config)

    def trigger_alerts(self, state: str, risk_level: str, confidence: float, 
                       details: Dict[str, Any], send_external: bool = False, is_demo: bool = False):
        """Dispatches local alarm beeps and runs email/SMS alerts in separate background threads.
        
        state: DROWSY, DISTRACTED
        risk_level: LOW, MEDIUM, HIGH, CRITICAL
        confidence: Prediction confidence float
        details: Extract indicators dictionary (EAR, MAR, etc.)
        send_external: Flag indicating if the temporal cooldown allowed sending notifications
        is_demo: If True, mocks the notifications instead of sending real ones
        """
        # 1. Local Safety Warn (synchronous beep trigger which handles thread internally)
        if state in ["DROWSY", "DISTRACTED"] and risk_level in ["MEDIUM", "HIGH", "CRITICAL"]:
            self.local_alarm.trigger_alarm(state, risk_level)

        # 2. External Alert Warnings (SMS and SMTP Email)
        if send_external:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            subject = f"DRIVER SAFETY ALERT: {risk_level} Risk Detected"
            
            body = (
                f"DRIVER SAFETY ALERT\n\n"
                f"Sustained state of '{state}' detected.\n\n"
                f"Time: {now_str}\n"
                f"Risk Level: {risk_level}\n"
                f"Confidence: {confidence * 100:.1f}%\n"
                f"Indicators:\n"
                f"  EAR: {details.get('avg_ear', 0.0):.2f}\n"
                f"  MAR: {details.get('mar', 0.0):.2f}\n"
                f"  Yaw: {details.get('yaw', 0.0):.1f}°\n"
                f"  Pitch: {details.get('pitch', 0.0):.1f}°\n\n"
                f"Please take action or check on the driver immediately."
            )

            if is_demo:
                print(f"\n[DEMO MODE] Alert External Mock Triggered:")
                print(f"Subject: {subject}")
                print(f"Body: {body}\n")
            else:
                # Trigger SMS and Email in a dedicated thread to ensure zero lag on camera stream
                thread = threading.Thread(
                    target=self._send_external_notifications,
                    args=(subject, body),
                    name="ExternalAlertSenderThread",
                    daemon=True
                )
                thread.start()

    def _send_external_notifications(self, subject: str, body: str):
        """Background worker thread function that runs SMTP and SMS calls."""
        # Send SMS via Twilio
        self.twilio.send_alert(body)
        
        # Send Email via SMTP
        self.email.send_alert(subject, body)
