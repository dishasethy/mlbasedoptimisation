-- SQLite Database Schema for Driver Safety Events
CREATE TABLE IF NOT EXISTS driver_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,          -- ISO8601 representation (e.g. 2026-08-31T18:30:25)
    driver_id TEXT DEFAULT 'driver_1', -- Extensible identifier for fleet monitoring
    state TEXT NOT NULL,              -- DROWSY, DISTRACTED, NO_FACE, MULTIPLE_FACES
    risk_level TEXT NOT NULL,         -- LOW, MEDIUM, HIGH, CRITICAL
    confidence REAL,                  -- Model inference probability
    ear REAL,                         -- Eye Aspect Ratio value
    mar REAL,                         -- Mouth Aspect Ratio value
    yaw REAL,                         -- Head yaw angle
    pitch REAL,                       -- Head pitch angle
    roll REAL,                        -- Head roll angle
    duration_seconds REAL DEFAULT 0.0, -- Sustained duration of the violation state
    alert_sent INTEGER DEFAULT 0,     -- Boolean flag (0=No, 1=Yes)
    alert_channel TEXT,               -- sms, email, local_alarm, or combinations
    evidence_path TEXT,               -- File path to saved incident frame (privacy controlled)
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Optimize queries for FastAPI dashboard statistics
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON driver_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_state ON driver_events(state);
CREATE INDEX IF NOT EXISTS idx_events_driver ON driver_events(driver_id);
CREATE INDEX IF NOT EXISTS idx_events_risk ON driver_events(risk_level);
