import os
import json
from datetime import datetime
from fastapi import FastAPI, HTTPException, Query
from typing import List, Optional

from api.schemas import EventResponse, StatsResponse, AlertTestRequest
from src.logging.event_logger import EventLogger
from src.utils.config import AppConfig
from src.alerts.alert_manager import AlertManager

app = FastAPI(
    title="Driver Drowsiness & Distraction Alert API",
    description="REST API for querying real-time driver status, event history log queries, statistics, and testing alerts.",
    version="1.0.0"
)

# Initialize configuration and database
config = AppConfig()
db = EventLogger(config.database["db_path"])

LIVE_STATUS_PATH = "data/live_status.json"

@app.get("/health")
def health():
    """Health check endpoint to ensure server responsiveness."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/api/status")
def get_status():
    """Retrieves the current real-time state of the driver from live_status.json."""
    if os.path.exists(LIVE_STATUS_PATH):
        try:
            with open(LIVE_STATUS_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"[WARNING] Error reading live status file: {e}")
    
    # Fallback status if monitoring pipeline hasn't updated yet
    return {
        "state": "UNKNOWN",
        "risk_level": "LOW",
        "confidence": 0.0,
        "ear": 0.0,
        "mar": 0.0,
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "blinks": 0,
        "perclos": 0.0,
        "fps": 0,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/api/events", response_model=List[EventResponse])
def get_events(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    state: Optional[str] = None,
    risk_level: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None
):
    """Retrieves historical safety log events with pagination and filtering."""
    events = db.get_events(limit, offset, state, risk_level, start_time, end_time)
    return events

@app.get("/api/events/{event_id}", response_model=EventResponse)
def get_event(event_id: int):
    """Retrieves a single safety event by its primary database ID."""
    conn = db._get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM driver_events WHERE id = ?", (event_id,))
        row = cursor.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Event with ID {event_id} not found.")
        return dict(row)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database query failed: {e}")
    finally:
        conn.close()

@app.get("/api/statistics", response_model=StatsResponse)
def get_statistics():
    """Retrieves summary counts and distributions of driver safety monitoring logs."""
    return db.get_statistics()

@app.post("/api/test-alert")
def trigger_test_alert(req: AlertTestRequest):
    """Triggers an alert notification immediately to test SMS/Email integration configurations."""
    sms_test = "sms" in req.channel.lower() or "both" in req.channel.lower()
    email_test = "email" in req.channel.lower() or "both" in req.channel.lower()

    details = {
        "avg_ear": 0.15,
        "mar": 0.65,
        "yaw": 10.0,
        "pitch": -22.0
    }

    # Setup temporary tester configuration
    test_config = AppConfig()
    if sms_test:
        test_config.config["alerts"]["twilio_enabled"] = True
    if email_test:
        test_config.config["alerts"]["email_enabled"] = True

    tester = AlertManager(test_config)
    
    # Send simulated real alert if configs are present, else fallback to mock prints (demo mode)
    is_configured = False
    if sms_test and test_config.alerts.get("twilio_account_sid"):
        is_configured = True
    if email_test and test_config.alerts.get("smtp_username"):
        is_configured = True

    tester.trigger_alerts(
        state="TEST_ALERT",
        risk_level="HIGH",
        confidence=0.99,
        details=details,
        send_external=is_configured,
        is_demo=not is_configured
    )

    return {
        "status": "alert_triggered",
        "mode": "live" if is_configured else "demo_mock",
        "channels_tested": req.channel,
        "message": req.message
    }
