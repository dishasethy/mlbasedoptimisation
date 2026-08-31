import pytest
from unittest.mock import MagicMock, patch
from src.alerts.alert_manager import AlertManager

class MockConfig:
    """Mock configuration parameters specifically testing notification parameters."""
    def __init__(self):
        self.alerts = {
            "twilio_enabled": True,
            "twilio_account_sid": "ACmock_sid",
            "twilio_auth_token": "mock_token",
            "twilio_phone_number": "+12345",
            "emergency_phone_number": "+54321",
            "email_enabled": True,
            "smtp_host": "smtp.mockmail.com",
            "smtp_port": 587,
            "smtp_username": "sender@mockmail.com",
            "smtp_password": "mock_password",
            "alert_email": "receiver@mockmail.com"
        }

@patch("twilio.rest.Client")
@patch("smtplib.SMTP")
def test_alert_manager_external_sending(mock_smtp, mock_twilio_client):
    config = MockConfig()
    manager = AlertManager(config)

    # Setup Twilio client mocks
    mock_client_instance = MagicMock()
    mock_twilio_client.return_value = mock_client_instance

    # Setup SMTP server mocks
    mock_smtp_instance = MagicMock()
    mock_smtp.return_value = mock_smtp_instance

    # Run sending worker synchronously to inspect mocking assertions
    test_subject = "Test Alert Notification"
    test_body = "This is a detailed mock alert body."
    manager._send_external_notifications(test_subject, test_body)

    # 1. Assert Twilio message creation was triggered
    mock_client_instance.messages.create.assert_called_once_with(
        body=test_body,
        from_="+12345",
        to="+54321"
    )

    # 2. Assert SMTP connection was initialized and login/send was executed
    mock_smtp.assert_called_once_with("smtp.mockmail.com", 587, timeout=8)
    mock_smtp_instance.starttls.assert_called_once()
    mock_smtp_instance.login.assert_called_once_with("sender@mockmail.com", "mock_password")
    mock_smtp_instance.sendmail.assert_called_once()
    mock_smtp_instance.quit.assert_called_once()
