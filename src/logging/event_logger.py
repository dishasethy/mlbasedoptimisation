import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Any, Optional

class EventLogger:
    """Manages thread-safe SQLite event logging, filtering, and aggregate analytics queries."""
    def __init__(self, db_path: str = "data/driver_monitoring.db"):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Opens and returns a connection that returns dictionary-like Row results."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Initializes database directory and tables from schema.sql if database is fresh."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        # Read the schema file
        schema_path = "data/schema.sql"
        schema_sql = ""
        if os.path.exists(schema_path):
            with open(schema_path, "r") as f:
                schema_sql = f.read()
        else:
            # Inline fallback schema matching schema.sql
            schema_sql = """
            CREATE TABLE IF NOT EXISTS driver_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                driver_id TEXT DEFAULT 'driver_1',
                state TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                confidence REAL,
                ear REAL,
                mar REAL,
                yaw REAL,
                pitch REAL,
                roll REAL,
                duration_seconds REAL DEFAULT 0.0,
                alert_sent INTEGER DEFAULT 0,
                alert_channel TEXT,
                evidence_path TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            """

        conn = self._get_connection()
        try:
            conn.executescript(schema_sql)
            conn.commit()
        except Exception as e:
            print(f"Failed to apply database schema: {e}")
        finally:
            conn.close()

    def log_event(self, event: Dict[str, Any]) -> int:
        """Inserts an event record into the database. Returns the newly created row ID.
        
        event: dict of parameters matching database columns
        """
        conn = self._get_connection()
        query = """
        INSERT INTO driver_events (
            timestamp, driver_id, state, risk_level, confidence, 
            ear, mar, yaw, pitch, roll, duration_seconds, 
            alert_sent, alert_channel, evidence_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        
        # Normalize fields
        timestamp = event.get("timestamp") or datetime.now().isoformat()
        driver_id = event.get("driver_id", "driver_1")
        state = event.get("state")
        risk_level = event.get("risk_level", "LOW")
        confidence = event.get("confidence")
        ear = event.get("ear")
        mar = event.get("mar")
        yaw = event.get("yaw")
        pitch = event.get("pitch")
        roll = event.get("roll")
        duration_seconds = event.get("duration_seconds", 0.0)
        alert_sent = 1 if event.get("alert_sent") else 0
        alert_channel = event.get("alert_channel")
        evidence_path = event.get("evidence_path")

        try:
            cursor = conn.cursor()
            cursor.execute(query, (
                timestamp, driver_id, state, risk_level, confidence,
                ear, mar, yaw, pitch, roll, duration_seconds,
                alert_sent, alert_channel, evidence_path
            ))
            conn.commit()
            return cursor.lastrowid or 0
        except Exception as e:
            print(f"Error logging event to database: {e}")
            return 0
        finally:
            conn.close()

    def get_events(self, limit: int = 50, offset: int = 0, state: Optional[str] = None, 
                   risk_level: Optional[str] = None, start_time: Optional[str] = None, 
                   end_time: Optional[str] = None) -> List[Dict[str, Any]]:
        """Queries events using filters (state, risk, timestamp boundaries) with pagination support."""
        conn = self._get_connection()
        query = "SELECT * FROM driver_events WHERE 1=1"
        params = []

        if state:
            query += " AND state = ?"
            params.append(state)
        if risk_level:
            query += " AND risk_level = ?"
            params.append(risk_level)
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)
        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time)

        query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        try:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except Exception as e:
            print(f"Failed to fetch events: {e}")
            return []
        finally:
            conn.close()

    def get_statistics(self) -> Dict[str, Any]:
        """Runs summary calculations over the safety logs for the dashboard metrics."""
        conn = self._get_connection()
        stats = {
            "total_events": 0,
            "drowsy_events": 0,
            "distracted_events": 0,
            "high_risk_events": 0,
            "alerts_sent": 0
        }
        try:
            cursor = conn.cursor()
            
            # Total events
            cursor.execute("SELECT COUNT(*) FROM driver_events")
            stats["total_events"] = cursor.fetchone()[0]

            # Drowsy count
            cursor.execute("SELECT COUNT(*) FROM driver_events WHERE state = 'DROWSY'")
            stats["drowsy_events"] = cursor.fetchone()[0]

            # Distracted count
            cursor.execute("SELECT COUNT(*) FROM driver_events WHERE state = 'DISTRACTED'")
            stats["distracted_events"] = cursor.fetchone()[0]

            # High risk count (HIGH + CRITICAL)
            cursor.execute("SELECT COUNT(*) FROM driver_events WHERE risk_level IN ('HIGH', 'CRITICAL')")
            stats["high_risk_events"] = cursor.fetchone()[0]

            # Notifications sent count
            cursor.execute("SELECT COUNT(*) FROM driver_events WHERE alert_sent = 1")
            stats["alerts_sent"] = cursor.fetchone()[0]

            return stats
        except Exception as e:
            print(f"Failed to compile database statistics: {e}")
            return stats
        finally:
            conn.close()
