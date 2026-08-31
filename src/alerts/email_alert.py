import smtplib
from email.mime.text import MIMEText
from typing import Any

class EmailAlertProvider:
    """Handles sending email alerts using SMTP credentials from the configuration."""
    def __init__(self, config: Any):
        self.config = config
        self.enabled = config.alerts.get("email_enabled", False)
        self.host = config.alerts.get("smtp_host")
        self.port = config.alerts.get("smtp_port", 587)
        self.username = config.alerts.get("smtp_username")
        self.password = config.alerts.get("smtp_password")
        self.to_email = config.alerts.get("alert_email")

    def send_alert(self, subject: str, message_body: str) -> bool:
        """Establishes an SMTP connection over TLS and sends the email alert."""
        if not self.enabled:
            return False

        if not self.host or not self.username or not self.password or not self.to_email:
            print("[WARNING] Email alert is enabled but SMTP host, credentials, or recipient is missing.")
            return False

        try:
            msg = MIMEText(message_body)
            msg["Subject"] = subject
            msg["From"] = self.username
            msg["To"] = self.to_email

            # Standard SMTP connection with TLS
            server = smtplib.SMTP(self.host, self.port, timeout=8)
            server.starttls()
            server.login(self.username, self.password)
            server.sendmail(self.username, [self.to_email], msg.as_string())
            server.quit()
            
            print(f"[INFO] Alert Email sent successfully to {self.to_email}")
            return True
        except Exception as e:
            print(f"[ERROR] SMTP Email Alert sending failed: {e}")
            return False
