# app.py

import streamlit as st
import cv2
import numpy as np
from ml_engine import GuardMonitoringEngine
import time

# Page config
st.set_page_config(
    page_title="Guard Monitoring System",
    page_icon="",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .big-font {
        font-size:30px !important;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'engine' not in st.session_state:
    st.session_state.engine = GuardMonitoringEngine()
if 'running' not in st.session_state:
    st.session_state.running = False

# Title
st.markdown('<p class="big-font">🏦 Branch Security Monitoring System</p>', 
            unsafe_allow_html=True)

# Sidebar
st.sidebar.header("Configuration")
video_source = st.sidebar.selectbox(
    "Video Source",
    ["Webcam", "Video File", "RTSP Stream"]
)

if video_source == "Video File":
    uploaded_file = st.sidebar.file_uploader("Upload Video", type=['mp4', 'avi', 'mov'])
elif video_source == "RTSP Stream":
    rtsp_url = st.sidebar.text_input("RTSP URL", "rtsp://example.com/stream")

# Thresholds
st.sidebar.subheader("Alert Thresholds")
alertness_threshold = st.sidebar.slider("Alertness Threshold", 0, 100, 70)
posture_threshold = st.sidebar.slider("Posture Threshold", 0, 100, 60)

# Main layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Feed")
    video_placeholder = st.empty()
    
with col2:
    st.subheader("Real-Time Metrics")
    
    # Metric placeholders
    alertness_placeholder = st.empty()
    posture_placeholder = st.empty()
    attention_placeholder = st.empty()
    position_placeholder = st.empty()
    
    st.subheader("Active Alerts")
    alerts_placeholder = st.empty()
    
    st.subheader("Detected Behaviors")
    behaviors_placeholder = st.empty()

# Control buttons
col_btn1, col_btn2, col_btn3 = st.columns(3)

with col_btn1:
    if st.button("▶️ Start Monitoring", use_container_width=True):
        st.session_state.running = True

with col_btn2:
    if st.button("⏸️ Pause", use_container_width=True):
        st.session_state.running = False

with col_btn3:
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.running = False
        st.rerun()

# Video processing
if st.session_state.running:
    # Open video source
    if video_source == "Webcam":
        cap = cv2.VideoCapture(0)
    elif video_source == "Video File" and uploaded_file:
        # Save uploaded file temporarily
        import tempfile
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        cap = cv2.VideoCapture(tfile.name)
    elif video_source == "RTSP Stream":
        cap = cv2.VideoCapture(rtsp_url)
    else:
        st.error("Please select a valid video source")
        st.stop()
    
    # FPS calculation
    fps_start_time = time.time()
    fps_counter = 0
    fps = 0
    
    while st.session_state.running:
        ret, frame = cap.read()
        
        if not ret:
            st.warning("End of video or unable to read frame")
            break
        
        # Process frame
        annotated_frame, metrics = st.session_state.engine.process_frame(frame)
        
        # Calculate FPS
        fps_counter += 1
        if fps_counter % 30 == 0:
            fps_end_time = time.time()
            fps = 30 / (fps_end_time - fps_start_time)
            fps_start_time = fps_end_time
        
        # Add FPS to frame
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 255, 0), 2)
        
        # Convert BGR to RGB for Streamlit
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        # Display video
        video_placeholder.image(annotated_frame_rgb, channels="RGB", use_container_width=True)
        
        # Update metrics
        with col2:
            # Alertness with color
            alertness_color = "🟢" if metrics.alertness_score >= 70 else \
                            "🟡" if metrics.alertness_score >= 50 else "🔴"
            
            alertness_placeholder.metric(
                label="Overall Alertness",
                value=f"{metrics.alertness_score:.1f}%",
                delta=f"{alertness_color}"
            )
            
            posture_placeholder.metric(
                label="Posture Score",
                value=f"{metrics.posture_score:.1f}%"
            )
            
            attention_placeholder.metric(
                label="Attention Score",
                value=f"{metrics.attention_score:.1f}%"
            )
            
            position_placeholder.metric(
                label="Position Score",
                value=f"{metrics.position_score:.1f}%"
            )
            
            # Alerts
            if metrics.alerts:
                alert_html = ""
                for alert in metrics.alerts:
                    if "CRITICAL" in alert:
                        alert_html += f"<div style='background-color: #000000; padding: 10px; margin: 5px; border-radius: 5px;'>{alert}</div>"
                    elif "WARNING" in alert:
                        alert_html += f"<div style='background-color: #000000; padding: 10px; margin: 5px; border-radius: 5px;'>{alert}</div>"
                    else:
                        alert_html += f"<div style='background-color: #000000; padding: 10px; margin: 5px; border-radius: 5px;'>{alert}</div>"
                
                alerts_placeholder.markdown(alert_html, unsafe_allow_html=True)
            else:
                alerts_placeholder.success("All systems normal")
            
            # Behaviors
            if metrics.behaviors:
                behaviors_text = "\n".join([f"• {b}" for b in metrics.behaviors])
                behaviors_placeholder.text(behaviors_text)
            else:
                behaviors_placeholder.text("No concerning behaviors detected")
        
        # Small delay to prevent overwhelming
        time.sleep(0.03)  # ~30 FPS
    
    cap.release()

# Footer
st.markdown("---")
st.markdown(" **Tip**: Adjust thresholds in the sidebar to customize alert sensitivity")