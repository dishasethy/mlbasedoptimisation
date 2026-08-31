import streamlit as st
import os
import json
import time
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Page Configuration
st.set_page_config(
    page_title="Driver Safety Monitoring Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek Styling for Premium Aesthetics
st.markdown("""
    <style>
        .reportview-container {
            background: #0e1117;
        }
        .main-header {
            font-size: 2.5rem;
            color: #ffffff;
            text-align: center;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }
        .subheader {
            font-size: 1.1rem;
            color: #9ea4b0;
            text-align: center;
            margin-bottom: 2rem;
        }
        .card-alert {
            background-color: #ff4b4b;
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            font-weight: bold;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .card-warning {
            background-color: #ff9f1a;
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            font-weight: bold;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .card-safe {
            background-color: #2ed573;
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            font-weight: bold;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .card-unknown {
            background-color: #747d8c;
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            text-align: center;
            font-weight: bold;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .metric-label {
            font-size: 0.9rem;
            color: #8892b0;
        }
        .metric-value {
            font-size: 1.8rem;
            font-weight: bold;
            color: #f1f2f6;
        }
    </style>
""", unsafe_allow_html=True)

# Settings & Constants
API_URL = "http://127.0.0.1:8000"
LIVE_STATUS_PATH = "data/live_status.json"
LIVE_FRAME_PATH = "data/live_frame.jpg"

st.markdown("<div class='main-header'>AI DRIVER SAFETY PLATFORM</div>", unsafe_allow_html=True)
st.markdown("<div class='subheader'>Real-Time Driver Drowsiness & Distraction Monitoring System</div>", unsafe_allow_html=True)

# Helper function to load real-time status from local cache or API
def get_live_status():
    if os.path.exists(LIVE_STATUS_PATH):
        try:
            with open(LIVE_STATUS_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    try:
        r = requests.get(f"{API_URL}/api/status", timeout=0.5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

# Helper to fetch events log list
def get_events_log():
    try:
        r = requests.get(f"{API_URL}/api/events?limit=15", timeout=1.0)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return []

# Helper to fetch statistics
def get_stats():
    try:
        r = requests.get(f"{API_URL}/api/statistics", timeout=1.0)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {"total_events": 0, "drowsy_events": 0, "distracted_events": 0, "high_risk_events": 0, "alerts_sent": 0}

# Sidebar control panel
st.sidebar.header("SYSTEM CONTROL PANEL")
demo_mode = st.sidebar.checkbox("Simulate Driver Drowsiness", value=False, 
                                 help="Toggle this to simulate drowsiness/distraction events on the dashboard.")
test_channel = st.sidebar.selectbox("Test Notification Channel", ["sms", "email", "both"])
if st.sidebar.button("Trigger Test Alert"):
    try:
        r = requests.post(f"{API_URL}/api/test-alert", json={"channel": test_channel, "message": "Manual test alert from dashboard"}, timeout=2.0)
        if r.status_code == 200:
            res = r.json()
            st.sidebar.success(f"Test alert triggered! Mode: {res.get('mode')}")
    except Exception as e:
        st.sidebar.error(f"Failed to connect to backend: {e}")

# Layout columns: Left (Live Stream & Status), Right (Analytics & Statistics)
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("LIVE MONITORING FEED")
    video_placeholder = st.empty()
    status_card_placeholder = st.empty()
    
    # Live stats metrics table
    st.markdown("### FEATURE REAL-TIME METRICS")
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col4, m_col5, m_col6 = st.columns(3)
    
    with m_col1:
        ear_metric = st.empty()
    with m_col2:
        mar_metric = st.empty()
    with m_col3:
        blinks_metric = st.empty()
    with m_col4:
        yaw_metric = st.empty()
    with m_col5:
        pitch_metric = st.empty()
    with m_col6:
        fps_metric = st.empty()

with col_right:
    st.subheader("SYSTEM STATISTICS")
    s_col1, s_col2, s_col3, s_col4 = st.columns(4)
    with s_col1:
        stat_total = st.empty()
    with s_col2:
        stat_drowsy = st.empty()
    with s_col3:
        stat_distracted = st.empty()
    with s_col4:
        stat_alerts = st.empty()
        
    st.subheader("SAFETY INCIDENT LOGS")
    events_table_placeholder = st.empty()

    st.subheader("ANALYTICS BREAKDOWN")
    chart_placeholder = st.empty()

# Running loop to update UI in real-time
ear_history = []
mar_history = []
time_history = []

while True:
    status = get_live_status()
    stats = get_stats()
    events = get_events_log()
    
    # 1. Handle Demo Simulation state if checked
    if demo_mode:
        # Override live status with simulated drowsy values
        status = {
            "state": "DROWSY",
            "risk_level": "HIGH",
            "confidence": 0.942,
            "ear": 0.14 + 0.02 * np.sin(time.time()),
            "mar": 0.65 + 0.05 * np.cos(time.time()),
            "yaw": 2.5 + np.random.normal(0, 1),
            "pitch": -12.4 + np.random.normal(0, 2),
            "roll": 0.8,
            "blinks": 12,
            "perclos": 0.18,
            "fps": 29,
            "timestamp": datetime.now().isoformat()
        }
    
    if status is None:
        status = {
            "state": "OFFLINE", "risk_level": "LOW", "confidence": 0.0,
            "ear": 0.0, "mar": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
            "blinks": 0, "perclos": 0.0, "fps": 0, "timestamp": datetime.now().isoformat()
        }

    state = status.get("state", "UNKNOWN")
    risk = status.get("risk_level", "LOW")
    conf = status.get("confidence", 0.0)

    # 2. Render Status Banner
    if state == "ALERT":
        status_card_placeholder.markdown(
            f"<div class='card-safe'>STATUS: ALERT (NORMAL) | RISK: {risk} | CONFIDENCE: {conf*100:.1f}%</div>", 
            unsafe_allow_html=True
        )
    elif state == "DROWSY":
        status_card_placeholder.markdown(
            f"<div class='card-alert'>STATUS: DROWSY WARNING! | RISK: {risk} | CONFIDENCE: {conf*100:.1f}%</div>", 
            unsafe_allow_html=True
        )
    elif state == "DISTRACTED":
        status_card_placeholder.markdown(
            f"<div class='card-warning'>STATUS: DISTRACTED WARNING! | RISK: {risk} | CONFIDENCE: {conf*100:.1f}%</div>", 
            unsafe_allow_html=True
        )
    elif state == "NO_FACE":
        status_card_placeholder.markdown(
            f"<div class='card-unknown'>STATUS: NO FACE DETECTED | RISK: {risk}</div>", 
            unsafe_allow_html=True
        )
    else:
        status_card_placeholder.markdown(
            f"<div class='card-unknown'>STATUS: {state} | RISK: {risk}</div>", 
            unsafe_allow_html=True
        )

    # 3. Render Live Video / Frame Placeholder
    if os.path.exists(LIVE_FRAME_PATH) and not demo_mode:
        try:
            video_placeholder.image(LIVE_FRAME_PATH, use_column_width=True)
        except Exception:
            video_placeholder.info("Waiting for video feed frame...")
    else:
        # If no camera stream is running, display a sleek diagnostic vector/information
        video_placeholder.image("https://images.unsplash.com/photo-1549317661-bd32c8ce0db2?q=80&w=640&h=480&auto=format&fit=crop", 
                                caption="Camera Offline (Streaming Simulated Image in Demo Mode)")

    # 4. Render Metric Values
    ear_metric.metric("Avg EAR", f"{status.get('ear', 0.0):.2f}", delta=None)
    mar_metric.metric("Avg MAR", f"{status.get('mar', 0.0):.2f}", delta=None)
    blinks_metric.metric("Blinks (PERCLOS)", f"{status.get('blinks', 0)} ({status.get('perclos', 0.0)*100:.1f}%)")
    yaw_metric.metric("Yaw (Horizontal)", f"{status.get('yaw', 0.0):.1f}°")
    pitch_metric.metric("Pitch (Vertical)", f"{status.get('pitch', 0.0):.1f}°")
    fps_metric.metric("CV Frame Rate", f"{status.get('fps', 0)} FPS")

    # 5. Render Right Column Statistics Cards
    stat_total.metric("Total Events", stats["total_events"])
    stat_drowsy.metric("Drowsy Violations", stats["drowsy_events"])
    stat_distracted.metric("Distracted Violations", stats["distracted_events"])
    stat_alerts.metric("SMS/Email Alerts", stats["alerts_sent"])

    # 6. Render Incident Events Table
    if events:
        df_events = pd.DataFrame(events)
        # Select key columns to print nicely
        df_display = df_events[["timestamp", "state", "risk_level", "confidence", "alert_sent"]].copy()
        df_display["confidence"] = df_display["confidence"].apply(lambda x: f"{x*100:.1f}%" if pd.notnull(x) else "")
        df_display["alert_sent"] = df_display["alert_sent"].apply(lambda x: "Yes" if x == 1 else "No")
        events_table_placeholder.dataframe(df_display, use_container_width=True)
    else:
        events_table_placeholder.info("No safety events logged in the database yet.")

    # 7. Render Real-time Signal Charts
    t_val = time.strftime("%H:%M:%S")
    ear_history.append(status.get("ear", 0.0))
    mar_history.append(status.get("mar", 0.0))
    time_history.append(t_val)
    
    # Cap history arrays
    if len(ear_history) > 30:
        ear_history.pop(0)
        mar_history.pop(0)
        time_history.pop(0)

    # Plot lines using matplotlib
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    
    ax.plot(ear_history, label="EAR (Eyes)", color="#2ed573", linewidth=2.5)
    ax.plot(mar_history, label="MAR (Yawn)", color="#ff9f1a", linewidth=2.5)
    
    # Draw horizontal thresholds
    ax.axhline(y=0.22, color="#2ed573", linestyle="--", alpha=0.5, label="EAR Threshold")
    ax.axhline(y=0.60, color="#ff9f1a", linestyle="--", alpha=0.5, label="MAR Threshold")
    
    ax.set_title("Real-Time Signal Metrics (EAR & MAR)", color="white", fontsize=12)
    ax.legend(loc="upper right", facecolor="#0e1117", edgecolor="none", labelcolor="white")
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('#2f3640')
    ax.spines['top'].set_color('none')
    ax.spines['left'].set_color('#2f3640')
    ax.spines['right'].set_color('none')
    ax.set_ylim([0, 1.0])
    
    plt.tight_layout()
    chart_placeholder.pyplot(fig)
    plt.close()

    time.sleep(0.3)  # Loop update frequency (300ms)
