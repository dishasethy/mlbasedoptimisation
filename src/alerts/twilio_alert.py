from typing import Any
import logging

class TwilioAlertProvider:
    """Handles sending SMS alerts to emergency contacts using the Twilio API."""
    def __init__(self, config: Any):
        self.config = config
        self.enabled = config.alerts.get("twilio_enabled", False)
        self.account_sid = config.alerts.get("twilio_account_sid")
        self.auth_token = config.alerts.get("twilio_auth_token")
        self.from_number = config.alerts.get("twilio_phone_number")
        self.to_number = config.alerts.get("emergency_phone_number")

    def send_alert(self, message_body: str) -> bool:
        """Sends an SMS message. Returns True if successful, False otherwise."""
        if not self.enabled:
            return False

        if not self.account_sid or not self.auth_token or not self.from_number or not self.to_number:
            print("[WARNING] Twilio SMS is enabled but credentials or phone numbers are missing.")
            return False

        try:
            # Import twilio SDK dynamically
            from twilio.rest import Client
            client = Client(self.account_sid, self.auth_token)
            message = client.messages.create(
                body=message_body,
                from_=self.from_number,
                to=self.to_number
            )
            print(f"[INFO] Twilio SMS alert sent successfully. Message SID: {message.sid}")
            return True
        except Exception as e:
            print(f"[ERROR] Twilio SMS Alert request failed: {e}")
            return False
