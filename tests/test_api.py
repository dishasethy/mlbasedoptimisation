from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

def test_health_endpoint():
    """Verifies health response contains the correct schema and code."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data

def test_status_endpoint():
    """Verifies live status queries return a valid dict structured correctly."""
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert "state" in data
    assert "risk_level" in data
    assert "confidence" in data

def test_statistics_endpoint():
    """Verifies aggregate count queries succeed."""
    response = client.get("/api/statistics")
    assert response.status_code == 200
    data = response.json()
    assert "total_events" in data
    assert "drowsy_events" in data
    assert "distracted_events" in data
    assert "alerts_sent" in data

def test_events_list_endpoint():
    """Verifies event querying filters work and return array results."""
    response = client.get("/api/events?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)

def test_manual_alert_endpoint():
    """Verifies sending manual test alert requests validation works."""
    response = client.post("/api/test-alert", json={
        "channel": "both",
        "message": "Manual unit testing alert trigger."
    })
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "alert_triggered"
    assert "channels_tested" in data
