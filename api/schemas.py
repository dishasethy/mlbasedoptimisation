from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime

class EventResponse(BaseModel):
    """Pydantic model representing a driver safety event logged in the database."""
    id: int
    timestamp: str
    driver_id: str
    state: str
    risk_level: str
    confidence: Optional[float] = None
    ear: Optional[float] = None
    mar: Optional[float] = None
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    roll: Optional[float] = None
    duration_seconds: float
    alert_sent: int
    alert_channel: Optional[str] = None
    evidence_path: Optional[str] = None
    created_at: Optional[str] = None

    class Config:
        from_attributes = True

class StatsResponse(BaseModel):
    """Pydantic model representing aggregate metrics for safety incidents."""
    total_events: int
    drowsy_events: int
    distracted_events: int
    high_risk_events: int
    alerts_sent: int

class AlertTestRequest(BaseModel):
    """Pydantic model to trigger a manual test notification alert."""
    channel: str = Field(..., description="Alert channel to test: sms, email, or both")
    message: Optional[str] = Field("This is a test alert from the Driver Safety System.", description="Body of the test alert")

class StatusResponse(BaseModel):
    """Pydantic model representing the current real-time state of the driver monitoring system."""
    status: str
    risk: str
    confidence: float
    timestamp: str
