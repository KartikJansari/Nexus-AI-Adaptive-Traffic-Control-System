# pyrefly: ignore [missing-import]
import streamlit as st
import cv2
import numpy as np
import joblib
import time
import os
import gc
import requests
import pandas as pd
from datetime import datetime
from ultralytics import YOLO
from tempfile import NamedTemporaryFile
from streamlit_lottie import st_lottie

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Nexus AI Traffic Control", layout="wide", page_icon="🚦", initial_sidebar_state="expanded")

# ---------------- ASSETS & LOTTIE ----------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_lottieurl(url: str):
    try:
        r = requests.get(url, timeout=3)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None

lottie_url = "https://lottie.host/802613b5-3642-498c-859a-18e38596634c/pYVj8V87fL.json"
lottie_traffic = load_lottieurl(lottie_url)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }

    /* Background & Global 3D Cyber-Grid Stage */
    .stApp {
        background:
            radial-gradient(circle at 18% 12%, rgba(0, 242, 254, 0.14), transparent 36%),
            radial-gradient(circle at 82% 18%, rgba(16, 185, 129, 0.11), transparent 38%),
            radial-gradient(circle at 50% 95%, rgba(79, 172, 254, 0.14), transparent 45%),
            linear-gradient(180deg, #030712 0%, #070d1e 50%, #02040a 100%);
        color: #f8fafc;
        overflow-x: hidden;
    }

    /* Animated 3D Perspective Floor Grid */
    .stApp::before {
        content: "";
        position: fixed;
        inset: 40vh -30vw -30vh -30vw;
        background-image:
            linear-gradient(rgba(0, 242, 254, 0.09) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 242, 254, 0.09) 1px, transparent 1px);
        background-size: 64px 64px;
        transform-origin: center top;
        transform: perspective(580px) rotateX(68deg);
        animation: gridScroll 16s linear infinite;
        pointer-events: none;
        z-index: 0;
        mask-image: linear-gradient(to bottom, transparent 0%, rgba(0,0,0,0.65) 35%, rgba(0,0,0,0.95) 100%);
        -webkit-mask-image: linear-gradient(to bottom, transparent 0%, rgba(0,0,0,0.65) 35%, rgba(0,0,0,0.95) 100%);
    }

    @keyframes gridScroll {
        0% { background-position: 0 0; }
        100% { background-position: 0 64px; }
    }

    /* Subtle floating sheen animation */
    @keyframes titleSheen {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    @keyframes pulseGlow {
        0%, 100% { filter: drop-shadow(0 0 12px rgba(0, 242, 254, 0.35)); }
        50% { filter: drop-shadow(0 0 26px rgba(0, 242, 254, 0.72)); }
    }

    /* Hide top header and default footer */
    header { visibility: hidden; }
    footer { visibility: hidden; }

    /* 3D Holographic Title */
    .main-title {
        font-weight: 800;
        font-size: 3.1rem;
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 35%, #10b981 65%, #00f2fe 100%);
        background-size: 220% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 24px;
        text-transform: uppercase;
        letter-spacing: 3px;
        transform: perspective(700px) rotateX(8deg);
        animation: titleSheen 6s ease infinite, pulseGlow 3.2s ease-in-out infinite;
    }

    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-weight: 300;
        margin-top: -14px;
        margin-bottom: 40px;
        font-size: 1.15rem;
        letter-spacing: 0.6px;
    }

    /* 3D Glassmorphism Metric Cards with Specular Tilt */
    .metric-card {
        position: relative;
        overflow: hidden;
        background: linear-gradient(155deg, rgba(15, 23, 42, 0.72), rgba(2, 6, 23, 0.85));
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border-radius: 22px;
        padding: 24px 18px;
        border: 1px solid rgba(0, 242, 254, 0.18);
        text-align: center;
        box-shadow:
            0 18px 40px rgba(0, 0, 0, 0.55),
            inset 0 1px 0 rgba(255, 255, 255, 0.14),
            inset 0 -8px 20px rgba(0, 242, 254, 0.04);
        transform: perspective(900px) rotateX(3deg);
        transform-style: preserve-3d;
        transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.35s ease, border-color 0.35s ease;
    }
    .metric-card::after {
        content: "";
        position: absolute;
        inset: -100% -60%;
        background: linear-gradient(115deg, transparent 40%, rgba(0, 242, 254, 0.12) 50%, transparent 60%);
        transform: translateX(-60%);
        transition: transform 0.7s ease;
        pointer-events: none;
    }
    .metric-card:hover {
        transform: perspective(900px) rotateX(7deg) rotateY(-4deg) translateY(-8px) scale(1.02);
        box-shadow:
            0 24px 55px rgba(0, 0, 0, 0.65),
            0 0 32px rgba(0, 242, 254, 0.32),
            inset 0 1px 0 rgba(255, 255, 255, 0.25);
        border-color: rgba(0, 242, 254, 0.55);
    }
    .metric-card:hover::after {
        transform: translateX(65%);
    }
    .metric-card h4 {
        color: #cbd5e1;
        font-weight: 600;
        letter-spacing: 1.5px;
        margin-bottom: 8px;
    }
    .metric-card h1 {
        color: #00f2fe;
        font-size: 3.4rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 0 2px 0 rgba(0, 140, 180, 0.65), 0 0 24px rgba(0, 242, 254, 0.65);
    }

    /* 3D Extruded Traffic Signal Pole */
    .traffic-pole {
        background: linear-gradient(145deg, #273549 0%, #0f172a 65%, #060b14 100%);
        width: 116px;
        border-radius: 30px;
        padding: 18px 10px;
        margin: 0 auto;
        box-shadow:
            8px 14px 28px rgba(0, 0, 0, 0.75),
            inset 2px 2px 4px rgba(255, 255, 255, 0.14),
            inset -6px -8px 18px rgba(0, 0, 0, 0.85);
        border: 2px solid #334155;
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 14px;
        transform: perspective(600px) rotateX(6deg);
    }

    .light-bulb {
        width: 58px;
        height: 58px;
        border-radius: 50%;
        background: radial-gradient(circle at 35% 30%, #1e293b, #020617 75%);
        box-shadow: inset 0 4px 14px rgba(0,0,0,0.95), 0 2px 4px rgba(255,255,255,0.06);
        border: 2px solid #020617;
        transition: all 0.25s ease;
    }

    /* Volumetric Active Lights with 3D Specular Highlight */
    .light-bulb.red.active {
        background: radial-gradient(circle at 35% 30%, #ff9b9b 0%, #ff3b3b 38%, #8b0000 100%);
        box-shadow: 0 0 22px #ff3b3b, 0 0 52px rgba(255, 59, 59, 0.75), inset 0 0 12px rgba(255,255,255,0.65);
        border-color: #ff6b6b;
    }
    .light-bulb.yellow.active {
        background: radial-gradient(circle at 35% 30%, #fef08a 0%, #f59e0b 40%, #92400e 100%);
        box-shadow: 0 0 22px #fbbf24, 0 0 52px rgba(251, 191, 36, 0.75), inset 0 0 12px rgba(255,255,255,0.65);
        border-color: #fcd34d;
    }
    .light-bulb.green.active {
        background: radial-gradient(circle at 35% 30%, #6ee7b7 0%, #10b981 40%, #065f46 100%);
        box-shadow: 0 0 22px #10b981, 0 0 52px rgba(16, 185, 129, 0.8), inset 0 0 12px rgba(255,255,255,0.65);
        border-color: #34d399;
    }

    /* Timer Display */
    .timer-display {
        font-family: 'Courier New', monospace;
        font-size: 2.35rem;
        font-weight: bold;
        color: #fff;
        background: linear-gradient(180deg, #050a14, #000000);
        padding: 6px 14px;
        border-radius: 12px;
        border: 2px solid #334155;
        margin-top: 14px;
        min-width: 82px;
        text-align: center;
        box-shadow: inset 0 3px 10px rgba(0,0,0,0.9), 0 6px 16px rgba(0,0,0,0.5);
        text-shadow: 0 0 12px rgba(255,255,255,0.55);
    }

    /* 3D Lane Box for Signal Execution */
    .lane-box {
        text-align: center;
        background: linear-gradient(155deg, rgba(15, 23, 42, 0.68), rgba(2, 6, 23, 0.86));
        backdrop-filter: blur(12px);
        border-radius: 22px;
        padding: 24px 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin: 6px;
        box-shadow: 0 16px 34px rgba(0, 0, 0, 0.52), inset 0 1px 0 rgba(255,255,255,0.12);
        transform: perspective(900px) rotateX(4deg);
        transition: all 0.35s cubic-bezier(0.22, 1, 0.36, 1);
    }
    .lane-box:hover {
        transform: perspective(900px) rotateX(8deg) translateY(-6px);
    }
    .lane-box.active-green {
        border-color: rgba(16, 185, 129, 0.78);
        box-shadow: 0 20px 44px rgba(0, 0, 0, 0.62), 0 0 38px rgba(16, 185, 129, 0.35);
    }
    .lane-box.active-yellow {
        border-color: rgba(251, 191, 36, 0.78);
        box-shadow: 0 20px 44px rgba(0, 0, 0, 0.62), 0 0 38px rgba(251, 191, 36, 0.35);
    }

    .lane-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 12px;
        letter-spacing: 2px;
        text-shadow: 0 2px 10px rgba(0, 242, 254, 0.25);
    }

    /* Vehicle breakdown badges inside metric card */
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 6px;
        margin-top: 10px;
    }
    .v-badge {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 999px;
        padding: 2px 9px;
        font-size: 0.72rem;
        color: #e2e8f0;
        font-weight: 600;
    }

    /* 3D KPI Summary Cards */
    .kpi-card {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.85), rgba(30, 41, 59, 0.55));
        border: 1px solid rgba(0, 242, 254, 0.25);
        border-radius: 18px;
        padding: 18px 14px;
        text-align: center;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.14);
        transform: perspective(800px) rotateX(4deg);
        transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.35s ease, border-color 0.35s ease;
    }
    .kpi-card:hover {
        transform: perspective(800px) rotateX(8deg) rotateY(4deg) translateY(-6px) scale(1.03);
        border-color: rgba(0, 242, 254, 0.65);
        box-shadow: 0 18px 42px rgba(0, 0, 0, 0.6), 0 0 28px rgba(0, 242, 254, 0.32);
    }
    .kpi-label {
        color: #94a3b8;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 1.2px;
        text-transform: uppercase;
    }
    .kpi-value {
        color: #00f2fe;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 4px 0 0 0;
        text-shadow: 0 0 14px rgba(0, 242, 254, 0.35);
    }
    .kpi-sub {
        color: #10b981;
        font-size: 0.76rem;
        margin-top: 2px;
        font-weight: 600;
    }

    /* Legend pill */
    .legend-item {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.82rem;
        color: #cbd5e1;
        margin: 4px 0;
    }
    .legend-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Animated holographic scanline overlay */
    .stApp::after {
        content: "";
        position: fixed;
        inset: 0;
        background: linear-gradient(
            180deg,
            transparent 0%,
            rgba(0, 242, 254, 0.045) 50%,
            transparent 100%
        );
        background-size: 100% 240px;
        animation: scanSweep 7s linear infinite;
        pointer-events: none;
        z-index: 1;
    }
    @keyframes scanSweep {
        0% { background-position: 0 -240px; }
        100% { background-position: 0 100vh; }
    }

    /* 3D Extruded Tactile Buttons */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #00c6ff 0%, #0072ff 55%, #10b981 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.35) !important;
        border-radius: 14px !important;
        font-weight: 800 !important;
        letter-spacing: 1.5px !important;
        box-shadow:
            0 6px 0 rgba(2, 132, 199, 0.85),
            0 14px 32px rgba(0, 242, 254, 0.35),
            inset 0 1px 0 rgba(255, 255, 255, 0.45) !important;
        transform: perspective(600px) translateY(0px) rotateX(2deg) !important;
        transition: all 0.16s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: perspective(600px) translateY(-2px) rotateX(4deg) !important;
        box-shadow:
            0 8px 0 rgba(2, 132, 199, 0.9),
            0 20px 44px rgba(0, 242, 254, 0.55),
            inset 0 1px 0 rgba(255, 255, 255, 0.6) !important;
    }
    div.stButton > button[kind="primary"]:active {
        transform: perspective(600px) translateY(5px) !important;
        box-shadow:
            0 1px 0 rgba(2, 132, 199, 0.9),
            0 6px 16px rgba(0, 242, 254, 0.35) !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_PATH = os.path.join(BASE_DIR, "yolov8n.pt")
TRACKER_PATH = os.path.join(BASE_DIR, "custom_tracker.yaml")

@st.cache_resource
def load_models():
    yolo_model = YOLO(YOLO_PATH if os.path.exists(YOLO_PATH) else "yolov8n.pt")
    candidates = [
        os.path.join(BASE_DIR, "signal_model.pkl"),
        os.path.join(BASE_DIR, "models", "signal_model.pkl"),
        "signal_model.pkl",
        os.path.join("models", "signal_model.pkl"),
    ]
    model_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
    try:
        signal_model = joblib.load(model_path)
    except Exception:
        signal_model = None
    return yolo_model, signal_model

yolo_model, signal_model = load_models()

# ---------------- HELPERS ----------------
def render_metric_card(placeholder, lane_id, total_count, breakdown, dir_label, dir_color, filter_subtitle):
    placeholder.markdown(f"""
    <div class='metric-card'>
        <h4>LANE {lane_id} DETECTIONS</h4>
        <h1>{total_count}</h1>
        <div style='color: {dir_color}; font-size: 0.85rem; margin-top: 5px; font-weight: 700;'>
            {dir_label}
        </div>
        <div style='color: #94a3b8; font-size: 0.74rem; margin-top: 2px;'>
            {filter_subtitle}
        </div>
        <div class='badge-row'>
            <span class='v-badge'>🚗 {breakdown['car']}</span>
            <span class='v-badge'>🏍️ {breakdown['two_wheeler']}</span>
            <span class='v-badge'>🚌 {breakdown['bus']}</span>
            <span class='v-badge'>🚚 {breakdown['truck']}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

def get_density_label(count):
    if count >= 20:
        return "🔴 CRITICAL"
    elif count >= 12:
        return "🟠 HIGH"
    elif count >= 5:
        return "🟡 MEDIUM"
    return "🟢 LOW"

def render_3d_hero_core():
    html = """
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * { box-sizing: border-box; margin: 0; padding: 0; }
      body {
        background: transparent;
        height: 210px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: 'Segoe UI', system-ui, sans-serif;
      }
      .stage {
        width: 100%;
        height: 196px;
        perspective: 900px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 22px;
        background: radial-gradient(circle at center, rgba(0, 242, 254, 0.14), rgba(2, 6, 23, 0.72) 70%);
        border: 1px solid rgba(0, 242, 254, 0.25);
        box-shadow: 0 16px 40px rgba(0,0,0,0.5), inset 0 0 36px rgba(0, 242, 254, 0.08);
        position: relative;
      }
      .hud-left, .hud-right {
        position: absolute;
        font-size: 10px;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #00f2fe;
        font-weight: 700;
        opacity: 0.85;
      }
      .hud-left { top: 14px; left: 20px; }
      .hud-right { bottom: 14px; right: 20px; color: #10b981; }

      .rig {
        width: 130px;
        height: 130px;
        position: relative;
        transform-style: preserve-3d;
        transition: transform 0.15s ease-out;
      }
      .ring {
        position: absolute;
        inset: 0;
        border-radius: 50%;
        transform-style: preserve-3d;
        border: 2px solid rgba(0, 242, 254, 0.55);
        box-shadow: 0 0 18px rgba(0, 242, 254, 0.35), inset 0 0 14px rgba(0, 242, 254, 0.2);
      }
      .r1 { animation: spin1 7s linear infinite; }
      .r2 { inset: 12px; border-color: rgba(16, 185, 129, 0.65); box-shadow: 0 0 16px rgba(16, 185, 129, 0.45); animation: spin2 5.5s linear infinite; }
      .r3 { inset: 24px; border-color: rgba(79, 172, 254, 0.75); border-style: dashed; animation: spin3 9s linear infinite; }

      @keyframes spin1 { from { transform: rotateX(68deg) rotateZ(0deg); } to { transform: rotateX(68deg) rotateZ(360deg); } }
      @keyframes spin2 { from { transform: rotateY(70deg) rotateX(20deg) rotateZ(360deg); } to { transform: rotateY(70deg) rotateX(20deg) rotateZ(0deg); } }
      @keyframes spin3 { from { transform: rotateX(18deg) rotateY(0deg); } to { transform: rotateX(18deg) rotateY(360deg); } }

      .cube {
        position: absolute;
        top: 50%; left: 50%;
        width: 44px; height: 44px;
        margin: -22px 0 0 -22px;
        transform-style: preserve-3d;
        animation: cubeSpin 8s linear infinite;
      }
      @keyframes cubeSpin {
        0% { transform: rotateX(0deg) rotateY(0deg); }
        100% { transform: rotateX(360deg) rotateY(360deg); }
      }
      .face {
        position: absolute;
        width: 44px; height: 44px;
        background: linear-gradient(135deg, rgba(0, 242, 254, 0.26), rgba(16, 185, 129, 0.14));
        border: 1.5px solid rgba(0, 242, 254, 0.85);
        box-shadow: inset 0 0 12px rgba(0, 242, 254, 0.45), 0 0 12px rgba(0, 242, 254, 0.3);
      }
      .f1 { transform: translateZ(22px); }
      .f2 { transform: rotateY(180deg) translateZ(22px); }
      .f3 { transform: rotateY(90deg) translateZ(22px); }
      .f4 { transform: rotateY(-90deg) translateZ(22px); }
      .f5 { transform: rotateX(90deg) translateZ(22px); }
      .f6 { transform: rotateX(-90deg) translateZ(22px); }

      .orb-dot {
        position: absolute;
        width: 7px; height: 7px;
        border-radius: 50%;
        background: #00f2fe;
        box-shadow: 0 0 12px #00f2fe;
      }
      .od1 { top: -4px; left: 50%; margin-left: -3px; }
      .od2 { bottom: -4px; left: 50%; margin-left: -3px; background: #10b981; box-shadow: 0 0 12px #10b981; }
    </style>
    </head>
    <body>
      <div class="stage" id="stage">
        <div class="hud-left">◆ NEXUS 3D NEURAL CORE • ONLINE</div>
        <div class="hud-right">AUTO-DIRECTION • MULTI-LANE AI READY</div>
        <div class="rig" id="rig">
          <div class="ring r1"><div class="orb-dot od1"></div></div>
          <div class="ring r2"><div class="orb-dot od2"></div></div>
          <div class="ring r3"></div>
          <div class="cube">
            <div class="face f1"></div>
            <div class="face f2"></div>
            <div class="face f3"></div>
            <div class="face f4"></div>
            <div class="face f5"></div>
            <div class="face f6"></div>
          </div>
        </div>
      </div>
      <script>
        const stage = document.getElementById('stage');
        const rig = document.getElementById('rig');
        stage.addEventListener('mousemove', (e) => {
          const r = stage.getBoundingClientRect();
          const x = (e.clientX - r.left) / r.width - 0.5;
          const y = (e.clientY - r.top) / r.height - 0.5;
          rig.style.transform = `rotateX(${-y * 28}deg) rotateY(${x * 36}deg)`;
        });
        stage.addEventListener('mouseleave', () => {
          rig.style.transform = 'rotateX(0deg) rotateY(0deg)';
        });
      </script>
    </body>
    </html>
    """
    st.components.v1.html(html, height=212, scrolling=False)

def render_3d_intersection(counts, pred):
    max_c = max(max(counts), 1)
    heights = [max(28, int((c / max_c) * 105)) for c in counts]
    colors = []
    for c in counts:
        if c >= 20:
            colors.append("#ff3b3b")
        elif c >= 12:
            colors.append("#f59e0b")
        elif c >= 5:
            colors.append("#00f2fe")
        else:
            colors.append("#10b981")

    def make_prism(cls_name, count, secs, h, color):
        return f"""
        <div class="prism {cls_name}" style="--c:{color}; --h:{h}px;">
          <div class="p-face p-front"><span>{count}</span><small>L{cls_name[-1]} • {secs}s</small></div>
          <div class="p-face p-back"></div>
          <div class="p-face p-left"></div>
          <div class="p-face p-right"></div>
          <div class="p-top"></div>
        </div>
        """

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }}
      body {{
        background: transparent;
        display: flex;
        align-items: center;
        justify-content: center;
        height: 410px;
        overflow: hidden;
        color: #f8fafc;
      }}
      .viewport {{
        width: 100%;
        height: 392px;
        perspective: 1050px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 24px;
        background:
          radial-gradient(circle at center, rgba(0, 242, 254, 0.16), rgba(2, 6, 23, 0.94) 72%);
        border: 1px solid rgba(0, 242, 254, 0.30);
        box-shadow: 0 24px 55px rgba(0,0,0,0.6), inset 0 0 50px rgba(0,242,254,0.08);
        position: relative;
      }}
      .hud-label {{
        position: absolute;
        top: 14px;
        left: 20px;
        font-size: 11px;
        letter-spacing: 2px;
        color: #00f2fe;
        text-transform: uppercase;
        font-weight: 700;
      }}
      .hud-hint {{
        position: absolute;
        bottom: 12px;
        right: 20px;
        font-size: 11px;
        color: #64748b;
        letter-spacing: 0.6px;
      }}
      .scene {{
        width: 280px;
        height: 280px;
        position: relative;
        transform-style: preserve-3d;
        transform: rotateX(58deg) rotateZ(-38deg);
        transition: transform 0.16s ease-out;
      }}
      .ground {{
        position: absolute;
        inset: 0;
        border-radius: 20px;
        background:
          linear-gradient(rgba(0, 242, 254, 0.15) 1px, transparent 1px),
          linear-gradient(90deg, rgba(0, 242, 254, 0.15) 1px, transparent 1px),
          #050d1d;
        background-size: 28px 28px;
        border: 2px solid rgba(0, 242, 254, 0.4);
        box-shadow: 0 0 46px rgba(0, 242, 254, 0.25), 0 42px 58px rgba(0, 0, 0, 0.85);
      }}
      /* Pulsing radar ring */
      .radar {{
        position: absolute;
        left: 50%; top: 50%;
        width: 190px; height: 190px;
        margin: -95px 0 0 -95px;
        border-radius: 50%;
        border: 1.5px solid rgba(0, 242, 254, 0.45);
        transform: translateZ(1px);
        animation: radarPulse 3.2s ease-out infinite;
      }}
      @keyframes radarPulse {{
        0% {{ transform: translateZ(1px) scale(0.35); opacity: 0.9; }}
        100% {{ transform: translateZ(1px) scale(1.25); opacity: 0; }}
      }}
      .road-h, .road-v {{
        position: absolute;
        background: linear-gradient(180deg, #0b1220, #1e293b);
        box-shadow: inset 0 0 14px rgba(0, 242, 254, 0.2);
      }}
      .road-h {{ left: 0; right: 0; top: 104px; height: 72px; border-top: 2px solid rgba(0,242,254,0.35); border-bottom: 2px solid rgba(0,242,254,0.35); }}
      .road-v {{ top: 0; bottom: 0; left: 104px; width: 72px; border-left: 2px solid rgba(0,242,254,0.35); border-right: 2px solid rgba(0,242,254,0.35); }}

      /* Corner 3D mini city blocks */
      .city-blk {{
        position: absolute;
        width: 48px; height: 48px;
        transform-style: preserve-3d;
        transform: translateZ(14px);
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.85));
        border: 1px solid rgba(0, 242, 254, 0.25);
        box-shadow: 0 10px 22px rgba(0,0,0,0.7), inset 0 0 10px rgba(0,242,254,0.12);
        border-radius: 6px;
      }}
      .b1 {{ left: 26px; top: 26px; }}
      .b2 {{ right: 26px; top: 26px; }}
      .b3 {{ left: 26px; bottom: 26px; }}
      .b4 {{ right: 26px; bottom: 26px; }}

      .hub {{
        position: absolute;
        left: 106px; top: 106px;
        width: 68px; height: 68px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(0,242,254,0.8), rgba(16,185,129,0.22) 60%, transparent 74%);
        transform: translateZ(3px);
        animation: hubPulse 2.2s ease-in-out infinite;
      }}
      @keyframes hubPulse {{
        0%, 100% {{ transform: translateZ(3px) scale(0.92); opacity: 0.8; }}
        50% {{ transform: translateZ(8px) scale(1.12); opacity: 1; }}
      }}

      /* True 4-sided 3D cube prism density towers */
      .prism {{
        position: absolute;
        width: 34px; height: 34px;
        transform-style: preserve-3d;
        transform: translateZ(2px);
      }}
      .p-face {{
        position: absolute;
        bottom: 0; left: 0;
        width: 34px;
        height: var(--h);
        border: 1px solid rgba(255,255,255,0.45);
        background: linear-gradient(180deg, var(--c), rgba(2, 6, 23, 0.35));
        box-shadow: 0 0 18px var(--c);
      }}
      .p-front {{
        transform-origin: bottom center;
        transform: translateY(17px) rotateX(-90deg);
        display: flex; flex-direction: column; align-items: center; justify-content: flex-start; padding-top: 4px;
        font-weight: 800; color: #fff; text-shadow: 0 0 6px #000;
      }}
      .p-front span {{ font-size: 13px; line-height: 1; }}
      .p-front small {{ font-size: 8px; opacity: 0.9; margin-top: 2px; }}
      .p-back {{
        transform-origin: bottom center;
        transform: translateY(-17px) rotateX(-90deg) rotateY(180deg);
        opacity: 0.72;
      }}
      .p-left {{
        transform-origin: bottom center;
        transform: translateX(-17px) rotateX(-90deg) rotateY(-90deg);
        opacity: 0.82;
      }}
      .p-right {{
        transform-origin: bottom center;
        transform: translateX(17px) rotateX(-90deg) rotateY(90deg);
        opacity: 0.65;
      }}
      .p-top {{
        position: absolute;
        width: 34px; height: 34px;
        background: var(--c);
        border: 1px solid rgba(255,255,255,0.75);
        transform: translateZ(var(--h));
        box-shadow: 0 0 22px var(--c);
      }}

      .t1 {{ left: 123px; top: 38px; }}
      .t2 {{ right: 38px; top: 123px; }}
      .t3 {{ left: 123px; bottom: 38px; }}
      .t4 {{ left: 38px; top: 123px; }}

      .dot {{
        position: absolute;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #00f2fe;
        box-shadow: 0 0 14px #00f2fe;
        transform: translateZ(4px);
      }}
      .d1 {{ left: 136px; animation: moveDown 2.3s linear infinite; }}
      .d2 {{ top: 136px; animation: moveLeft 2.1s linear infinite; }}
      .d3 {{ left: 136px; animation: moveUp 2.5s linear infinite; }}
      .d4 {{ top: 136px; animation: moveRight 2.0s linear infinite; }}
      @keyframes moveDown {{ from {{ top: 0px; opacity: 0; }} 20% {{ opacity: 1; }} 85% {{ opacity: 1; }} to {{ top: 272px; opacity: 0; }} }}
      @keyframes moveUp {{ from {{ top: 272px; opacity: 0; }} 20% {{ opacity: 1; }} 85% {{ opacity: 1; }} to {{ top: 0px; opacity: 0; }} }}
      @keyframes moveLeft {{ from {{ left: 272px; opacity: 0; }} 20% {{ opacity: 1; }} 85% {{ opacity: 1; }} to {{ left: 0px; opacity: 0; }} }}
      @keyframes moveRight {{ from {{ left: 0px; opacity: 0; }} 20% {{ opacity: 1; }} 85% {{ opacity: 1; }} to {{ left: 272px; opacity: 0; }} }}
    </style>
    </head>
    <body>
      <div class="viewport" id="vp">
        <div class="hud-label">◆ 3D HOLOGRAM INTERSECTION • TRUE EXTRUDED PRISMS</div>
        <div class="hud-hint">Move cursor to tilt 3D view</div>
        <div class="scene" id="scene">
          <div class="ground"></div>
          <div class="radar"></div>
          <div class="road-h"></div>
          <div class="road-v"></div>
          <div class="city-blk b1"></div>
          <div class="city-blk b2"></div>
          <div class="city-blk b3"></div>
          <div class="city-blk b4"></div>
          <div class="hub"></div>
          <div class="dot d1"></div>
          <div class="dot d2"></div>
          <div class="dot d3"></div>
          <div class="dot d4"></div>

          {make_prism("t1", counts[0], pred[0], heights[0], colors[0])}
          {make_prism("t2", counts[1], pred[1], heights[1], colors[1])}
          {make_prism("t3", counts[2], pred[2], heights[2], colors[2])}
          {make_prism("t4", counts[3], pred[3], heights[3], colors[3])}
        </div>
      </div>
      <script>
        const vp = document.getElementById('vp');
        const scene = document.getElementById('scene');
        vp.addEventListener('mousemove', (e) => {{
          const r = vp.getBoundingClientRect();
          const x = (e.clientX - r.left) / r.width - 0.5;
          const y = (e.clientY - r.top) / r.height - 0.5;
          scene.style.transform = `rotateX(${{58 - y * 28}}deg) rotateZ(${{-38 + x * 46}}deg)`;
        }});
        vp.addEventListener('mouseleave', () => {{
          scene.style.transform = 'rotateX(58deg) rotateZ(-38deg)';
        }});
      </script>
    </body>
    </html>
    """
    st.components.v1.html(html, height=415, scrolling=False)

# ---------------- LIVE VEHICLE COUNT WITH VIDEO ----------------
def process_video_live(video_file, image_placeholder, metric_placeholder, lane_id,
                       frame_stride_override=None, show_other_lane=True, show_corridor=True):
    temp_file = NamedTemporaryFile(delete=False, suffix=".mp4")
    temp_file.write(video_file.read())
    temp_file_path = temp_file.name
    temp_file.close()

    cap = cv2.VideoCapture(temp_file_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Balanced frame skipping: fast on CPU while preserving 2-wheeler tracking stability
    if frame_stride_override is not None:
        frame_stride = max(1, int(frame_stride_override))
    elif fps >= 45:
        frame_stride = 3
    elif fps >= 24:
        frame_stride = 2
    else:
        frame_stride = 1

    max_width = 560
    ui_update_every = 4  # Fewer WebSocket frames = much lower Streamlit Cloud load
    frame_id = 0
    processed_count = 0

    counted_ids = set()
    class_breakdown = {"car": 0, "two_wheeler": 0, "bus": 0, "truck": 0}
    opposing_ids = set()        # Tracks currently confirmed moving in opposite direction
    track_history = {}          # track_id -> list of (cx, cy, area, frame_id)
    recently_counted = []       # list of {'cx': cx, 'cy': cy, 'frame': f, 'id': tid, 'cls': cls}
    recent_cx = []
    counted_class_ids = (1, 2, 3, 5, 7)  # bicycle, car, motorcycle, bus, truck
    two_wheeler_classes = (1, 3)         # bicycle, motorcycle

    # Auto-direction state: None until locked to -1 (Going ⬆️) or +1 (Coming ⬇️)
    active_dir = None
    going_weight = 0.0
    coming_weight = 0.0
    voted_tracks = set()
    dir_label = "AUTO-DETECTING DIRECTION..."
    dir_color = "#fbbf24"
    filter_subtitle = "⏳ Analyzing dominant traffic flow..."

    try:
        target_lane_cx = None

        while cap.isOpened():
            # Fast-skip intermediate frames without full video decoding
            if frame_id > 0:
                skipped = True
                for _ in range(frame_stride - 1):
                    if not cap.grab():
                        skipped = False
                        break
                    frame_id += 1
                if not skipped:
                    break

            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1
            processed_count += 1

            orig_h, orig_w = frame.shape[:2]
            if orig_w > max_width:
                scale = max_width / float(orig_w)
                frame = cv2.resize(frame, (max_width, int(orig_h * scale)), interpolation=cv2.INTER_LINEAR)

            height, width = frame.shape[:2]
            if target_lane_cx is None:
                target_lane_cx = width * 0.5

            # imgsz=480 & conf=0.15 give much better 2-wheeler recall while staying fast on CPU
            results = yolo_model.track(
                frame,
                persist=True,
                tracker=TRACKER_PATH if os.path.exists(TRACKER_PATH) else "custom_tracker.yaml",
                classes=list(counted_class_ids),
                conf=0.15,
                iou=0.60,
                imgsz=384,
                verbose=False
            )[0]

            current_frame_boxes = []

            if results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                track_ids = results.boxes.id.int().cpu().tolist()
                clss = results.boxes.cls.int().cpu().tolist()
                confs = results.boxes.conf.cpu().numpy()

                # Step 1: Update Trajectory History and Bounding Box Area
                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = box
                    cx = float((x1 + x2) * 0.5)
                    cy = float((y1 + y2) * 0.5)
                    area = float((x2 - x1) * (y2 - y1))

                    hist = track_history.get(track_id)
                    if hist is None:
                        track_history[track_id] = [(cx, cy, area, frame_id)]
                    else:
                        hist.append((cx, cy, area, frame_id))
                        if len(hist) > 25:
                            hist.pop(0)

                # Step 2: Dynamically Anchor Camera Front Lane Center using Active-Direction Traffic Only
                for box, track_id in zip(boxes, track_ids):
                    if track_id in opposing_ids:
                        continue
                    x1, y1, x2, y2 = box
                    if (x2 - x1) > width * 0.60:
                        continue
                    bx_cx = float((x1 + x2) * 0.5)
                    # Ignore extreme far edges of the frame when finding the main lane center
                    if bx_cx < width * 0.10 or bx_cx > width * 0.90:
                        continue
                    recent_cx.append(bx_cx)
                    if len(recent_cx) > 150:
                        recent_cx.pop(0)

                if len(recent_cx) >= 8:
                    hist_counts, bins = np.histogram(recent_cx, bins=12, range=(0, width))
                    peak_bin = int(np.argmax(hist_counts))
                    candidate_cx = float((bins[peak_bin] + bins[peak_bin + 1]) * 0.5)
                    # Smoothly update lane center to prevent sudden jumps to other lanes
                    if target_lane_cx is None:
                        target_lane_cx = candidate_cx
                    else:
                        target_lane_cx = 0.85 * target_lane_cx + 0.15 * candidate_cx

                # Step 2.5: Fast Auto-Identify Dominant Traffic Direction
                if active_dir is None:
                    min_vote_dy = max(4.0, height * 0.012)
                    for box, track_id in zip(boxes, track_ids):
                        if track_id in voted_tracks:
                            continue
                        x1, y1, x2, y2 = box
                        if (x2 - x1) > width * 0.60:
                            continue
                        history = track_history[track_id]
                        if len(history) < 2:
                            continue
                        total_dy = history[-1][1] - history[0][1]
                        if abs(total_dy) < min_vote_dy:
                            continue
                        avg_area = 0.5 * (history[-1][2] + history[0][2])
                        weight = avg_area * abs(total_dy)
                        if total_dy < 0:
                            going_weight += weight
                        else:
                            coming_weight += weight
                        voted_tracks.add(track_id)

                    if len(voted_tracks) >= 3 or (processed_count >= 10 and (going_weight > 0 or coming_weight > 0)) or processed_count >= 18:
                        if going_weight >= coming_weight:
                            active_dir = -1
                            dir_label = "AUTO: GOING (AWAY) ⬆️"
                            dir_color = "#10b981"
                            filter_subtitle = "🛡️ Oncoming Traffic Auto-Filtered"
                        else:
                            active_dir = 1
                            dir_label = "AUTO: COMING (TOWARDS) ⬇️"
                            dir_color = "#38bdf8"
                            filter_subtitle = "🛡️ Receding Traffic Auto-Filtered"

                # Step 3: Directional Verification & Front-Lane Counting
                # Require meaningful vertical motion before ignoring as opposing (prevents false ignores from box jitter)
                min_opp_dy = max(10.0, height * 0.025)
                strong_opp_dy = max(16.0, height * 0.04)

                for box, track_id, cls, conf in zip(boxes, track_ids, clss, confs):
                    x1, y1, x2, y2 = box
                    if (x2 - x1) > width * 0.60:
                        continue

                    # Keep higher confidence filter for large vehicles; allow lower conf for 2-wheelers
                    is_two_wheeler = cls in two_wheeler_classes
                    if not is_two_wheeler and conf < 0.20:
                        continue

                    label = yolo_model.names[cls]
                    cx = float((x1 + x2) * 0.5)
                    cy = float((y1 + y2) * 0.5)
                    history = track_history[track_id]
                    track_age = len(history)

                    # Before direction locks, show vehicles as pending without blacklisting
                    if active_dir is None:
                        current_frame_boxes.append((box, track_id, label, "detecting", False))
                        continue

                    # Use recent window displacement so reversals/jitter recover cleanly
                    window_start = history[-min(track_age, 12)]
                    total_dy = history[-1][1] - window_start[1]
                    area_ratio = history[-1][2] / (window_start[2] + 1e-5)

                    # Opposing Direction Check (reversible if later movement matches target direction)
                    if active_dir == -1:
                        is_now_opposing = (track_age >= 3) and (
                            total_dy > strong_opp_dy or (total_dy > min_opp_dy and area_ratio > 1.06)
                        )
                        is_now_target = (total_dy <= -min_opp_dy * 0.5)
                    else:
                        is_now_opposing = (track_age >= 3) and (
                            total_dy < -strong_opp_dy or (total_dy < -min_opp_dy and area_ratio < 0.94)
                        )
                        is_now_target = (total_dy >= min_opp_dy * 0.5)

                    if is_now_opposing:
                        opposing_ids.add(track_id)
                    elif is_now_target and track_id in opposing_ids:
                        opposing_ids.discard(track_id)

                    is_opposing = (track_id in opposing_ids)

                    # Single-Lane Perspective Trapezoid: tight enough to exclude adjacent lanes
                    front_lane_margin = width * 0.14 + (cy / height) * (width * 0.16)
                    is_in_front_lane = abs(cx - target_lane_cx) < front_lane_margin

                    if is_opposing:
                        current_frame_boxes.append((box, track_id, label, "opposing", False))
                    elif not is_in_front_lane:
                        current_frame_boxes.append((box, track_id, label, "other_lane", False))
                    else:
                        # Count target-direction vehicles AND slow/queued vehicles in the same lane (not moving opposite)
                        in_detection_zone = (cy >= height * 0.08) and (cy <= height * 0.97)
                        min_age_to_count = 2 if is_two_wheeler else 2
                        is_valid_flow = (track_age >= min_age_to_count) and (not is_now_opposing)

                        if is_valid_flow and in_detection_zone and track_id not in counted_ids:
                            # Same-class tight duplicate suppression so adjacent 2-wheelers/cars aren't merged
                            is_duplicate = False
                            dup_dist = max(18.0, width * 0.035)
                            for rec in recently_counted:
                                if (frame_id - rec['frame']) < 12 and rec['cls'] == cls:
                                    if np.hypot(cx - rec['cx'], cy - rec['cy']) < dup_dist:
                                        is_duplicate = True
                                        break

                            if not is_duplicate:
                                counted_ids.add(track_id)
                                if cls in two_wheeler_classes:
                                    class_breakdown["two_wheeler"] += 1
                                elif cls == 2:
                                    class_breakdown["car"] += 1
                                elif cls == 5:
                                    class_breakdown["bus"] += 1
                                elif cls == 7:
                                    class_breakdown["truck"] += 1
                                recently_counted.append({'cx': cx, 'cy': cy, 'frame': frame_id, 'id': track_id, 'cls': cls})
                                if len(recently_counted) > 80:
                                    recently_counted.pop(0)

                        is_counted = (track_id in counted_ids)
                        current_frame_boxes.append((box, track_id, label, "front", is_counted))

            # Update UI periodically for smooth and fast playback
            if processed_count % ui_update_every == 0 or processed_count == 1:
                annotated_frame = frame.copy()

                # Draw Front-Lane Corridor Guidelines
                if show_corridor:
                    y_top = int(height * 0.16)
                    y_bot = int(height * 0.96)
                    m_top = width * 0.14 + (y_top / height) * (width * 0.16)
                    m_bot = width * 0.14 + (y_bot / height) * (width * 0.16)

                    left_top = (int(max(0, target_lane_cx - m_top)), y_top)
                    left_bot = (int(max(0, target_lane_cx - m_bot)), y_bot)
                    right_top = (int(min(width, target_lane_cx + m_top)), y_top)
                    right_bot = (int(min(width, target_lane_cx + m_bot)), y_bot)

                    cv2.line(annotated_frame, left_top, left_bot, (0, 242, 254), 1, cv2.LINE_AA)
                    cv2.line(annotated_frame, right_top, right_bot, (0, 242, 254), 1, cv2.LINE_AA)

                    # Draw Virtual Counting Line & Flow Arrow
                    gate_x1 = max(0, int(target_lane_cx - m_bot))
                    gate_x2 = min(width, int(target_lane_cx + m_bot))
                    gate_y_draw = int(height * 0.45) if active_dir == -1 else int(height * 0.58)
                    cv2.line(annotated_frame, (gate_x1, gate_y_draw), (gate_x2, gate_y_draw), (0, 242, 254), 2, cv2.LINE_AA)

                    arrow_cx = int(target_lane_cx)
                    if active_dir == -1:
                        cv2.arrowedLine(annotated_frame, (arrow_cx, gate_y_draw + 22), (arrow_cx, gate_y_draw - 20), (0, 242, 254), 2, tipLength=0.35)
                    elif active_dir == 1:
                        cv2.arrowedLine(annotated_frame, (arrow_cx, gate_y_draw - 22), (arrow_cx, gate_y_draw + 20), (0, 242, 254), 2, tipLength=0.35)

                    cv2.putText(annotated_frame, f"GATE ({dir_label})", (gate_x1 + 6, max(20, gate_y_draw - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 242, 254), 1)

                # Draw detected vehicles
                for box, track_id, label, v_type, is_counted in current_frame_boxes:
                    x1, y1, x2, y2 = [int(v) for v in box]
                    if v_type == "opposing":
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        opp_text = "Opposite (Ignored)"
                        cv2.putText(annotated_frame, opp_text, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 2)
                    elif v_type == "other_lane":
                        if show_other_lane:
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (148, 163, 184), 1)
                            cv2.putText(annotated_frame, "Other lane", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (148, 163, 184), 1)
                    elif v_type == "detecting":
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 215, 255), 2)
                        cv2.putText(annotated_frame, f"{label} #{track_id}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 215, 255), 2)
                    else:
                        if is_counted:
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(annotated_frame, f"{label} #{track_id} [COUNTED]", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 0), 2)
                        else:
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
                            cv2.putText(annotated_frame, f"{label} #{track_id}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 200, 0), 2)

                ok, jpg = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok:
                    image_placeholder.image(jpg.tobytes(), width="stretch")
                else:
                    annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    image_placeholder.image(annotated_frame_rgb, channels="RGB", width="stretch")

                render_metric_card(metric_placeholder, lane_id, len(counted_ids), class_breakdown, dir_label, dir_color, filter_subtitle)

        # Ensure final count card reflects the completed total
        render_metric_card(metric_placeholder, lane_id, len(counted_ids), class_breakdown, dir_label, dir_color, filter_subtitle)

    finally:
        cap.release()
        track_history.clear()
        recently_counted.clear()
        recent_cx.clear()
        gc.collect()
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception:
                pass

    return len(counted_ids), class_breakdown, dir_label

# ---------------- SESSION STATE ----------------
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "run_history" not in st.session_state:
    st.session_state.run_history = []

# ---------------- SIDEBAR ----------------
with st.sidebar:
    if lottie_traffic:
        st_lottie(lottie_traffic, height=160, key="traffic_anim")
    st.markdown("""
    <div style='text-align: center; margin-top: -15px;'>
        <h2 style='color: #00f2fe; font-weight: 800; margin-bottom: 2px;'>NEXUS AI</h2>
        <p style='color: #94a3b8; font-size: 0.9rem;'>Smart City Infrastructure</p>
    </div>
    <hr style='border-color: rgba(255,255,255,0.1);'>
    """, unsafe_allow_html=True)

    st.markdown("### 🎛️ Interactive Controls")
    frame_skip_val = st.slider(
        "Detection Speed (Frame Skip)",
        min_value=1,
        max_value=5,
        value=3,
        help="1–2 = Higher accuracy (heavier). 3 = Best for Streamlit Cloud (default). 4–5 = Fastest / lightest."
    )
    sim_speed = st.select_slider(
        "Signal Simulation Speed",
        options=["1x (Real-time)", "2x (Fast)", "5x (Demo)"],
        value="2x (Fast)",
        help="Speed up the animated 4-lane traffic light countdown."
    )
    show_corridor = st.toggle("Show Lane Corridor Guides", value=True)
    show_other_lane = st.toggle("Show 'Other Lane' Boxes", value=True)

    st.markdown("<hr style='border-color: rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
    st.markdown("""
    ### 🗺️ Detection Legend
    <div class='legend-item'><span class='legend-dot' style='background:#00ff00;'></span> Same Lane (Counted)</div>
    <div class='legend-item'><span class='legend-dot' style='background:#ffc800;'></span> Same Lane (Tracking)</div>
    <div class='legend-item'><span class='legend-dot' style='background:#ff3b3b;'></span> Opposite Direction (Ignored)</div>
    <div class='legend-item'><span class='legend-dot' style='background:#94a3b8;'></span> Other Lane (Ignored)</div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color: rgba(255,255,255,0.1);'>", unsafe_allow_html=True)
    st.markdown("""
    ### ⚙️ System Status
    🟢 **AI Core:** Online  
    🟢 **Vision Model:** YOLOv8 Nano  
    🟢 **Decision Matrix:** Random Forest  
    🟢 **Direction Detection:** Auto  
    """)

    if st.session_state.analysis_result and st.button("🗑️ Clear Results", width="stretch"):
        st.session_state.analysis_result = None
        st.rerun()

# ---------------- MAIN UI ----------------
st.markdown("<div class='main-title'>NEXUS AI ADAPTIVE TRAFFIC CONTROL</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Real-time vision processing, interactive analytics & dynamic signal optimization</div>", unsafe_allow_html=True)
render_3d_hero_core()

# Grid for File Uploads and Live Feeds
cols = st.columns(4)
lane_uploads = []
image_placeholders = []
metric_placeholders = []

for i, col in enumerate(cols):
    with col:
        st.markdown(f"<h3 style='text-align: center; color: #cbd5e1;'>LANE {i+1}</h3>", unsafe_allow_html=True)
        up = st.file_uploader(f"Video {i+1}", key=f"l{i}", label_visibility="collapsed")
        lane_uploads.append(up)

        # Placeholders for the live video and live count
        image_placeholders.append(st.empty())
        metric_placeholders.append(st.empty())

uploaded_count = sum(1 for u in lane_uploads if u is not None)
st.progress(uploaded_count / 4.0, text=f"Videos ready: {uploaded_count} / 4 lanes uploaded")

st.markdown("<br>", unsafe_allow_html=True)

initiate_btn = st.button("🚀 INITIATE SMART ANALYSIS", width="stretch", type="primary")

if initiate_btn:
    if all(lane_uploads):
        counts = []
        breakdowns = []
        directions = []

        # Step 1: Live Processing
        st.markdown("### 🔍 Live Vision Analysis")
        overall_progress = st.progress(0.0, text="Starting vision pipeline...")
        for i, video in enumerate(lane_uploads):
            overall_progress.progress(i / 4.0, text=f"Analyzing Lane {i+1} of 4...")
            with st.spinner(f"Analyzing Lane {i+1} Feed..."):
                count, bd, dir_lbl = process_video_live(
                    video,
                    image_placeholders[i],
                    metric_placeholders[i],
                    i + 1,
                    frame_stride_override=frame_skip_val,
                    show_other_lane=show_other_lane,
                    show_corridor=show_corridor
                )
                counts.append(count)
                breakdowns.append(bd)
                directions.append(dir_lbl)
        overall_progress.progress(1.0, text="All 4 lanes analyzed!")

        # Step 2: Predict Timing
        if signal_model:
            pred = [max(5, int(round(t))) for t in signal_model.predict([counts])[0]]
        else:
            total = sum(counts) if sum(counts) > 0 else 1
            pred = [max(10, int(round((c / total) * 100))) for c in counts]

        run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        result_payload = {
            "timestamp": run_ts,
            "counts": counts,
            "breakdowns": breakdowns,
            "directions": directions,
            "pred": pred,
        }
        st.session_state.analysis_result = result_payload
        st.session_state.run_history.insert(0, result_payload)
        st.success("✅ Vision Analysis Complete! Explore the interactive dashboard below.")
    else:
        st.error("⚠️ Please upload video files for all 4 lanes to initiate the system.")

# ---------------- INTERACTIVE DASHBOARD ----------------
res = st.session_state.analysis_result
if res:
    counts = res["counts"]
    breakdowns = res["breakdowns"]
    directions = res["directions"]
    pred = res["pred"]

    total_vehicles = sum(counts)
    busiest_idx = int(np.argmax(counts))
    total_cycle = sum(pred)
    fixed_baseline_cycle = 120  # 4 lanes × 30s fixed signal
    saved_time = fixed_baseline_cycle - total_cycle
    saved_label = f"{abs(saved_time)}s {'faster' if saved_time >= 0 else 'longer'} vs fixed"

    st.markdown("<hr style='border-color: rgba(255,255,255,0.1);'>", unsafe_allow_html=True)

    # Top KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-label'>Total Vehicles</div>
        <div class='kpi-value'>{total_vehicles}</div>
        <div class='kpi-sub'>Across 4 lanes</div>
    </div>
    """, unsafe_allow_html=True)
    k2.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-label'>Busiest Lane</div>
        <div class='kpi-value'>LANE {busiest_idx + 1}</div>
        <div class='kpi-sub'>{counts[busiest_idx]} vehicles ({get_density_label(counts[busiest_idx])})</div>
    </div>
    """, unsafe_allow_html=True)
    k3.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-label'>Total Green Cycle</div>
        <div class='kpi-value'>{total_cycle}s</div>
        <div class='kpi-sub'>{saved_label}</div>
    </div>
    """, unsafe_allow_html=True)
    k4.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-label'>Total 2-Wheelers</div>
        <div class='kpi-value'>{sum(b['two_wheeler'] for b in breakdowns)}</div>
        <div class='kpi-sub'>Bikes & scooters detected</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Build lane dataframe for charts & CSV export
    lane_rows = []
    for i in range(4):
        lane_rows.append({
            "Lane": f"Lane {i+1}",
            "Total Vehicles": counts[i],
            "Cars": breakdowns[i]["car"],
            "2-Wheelers": breakdowns[i]["two_wheeler"],
            "Buses": breakdowns[i]["bus"],
            "Trucks": breakdowns[i]["truck"],
            "Direction": directions[i],
            "Density": get_density_label(counts[i]),
            "AI Green Time (s)": pred[i],
            "Fixed Baseline (s)": 30,
        })
    df_lanes = pd.DataFrame(lane_rows)

    tab_analytics, tab_signal, tab_history = st.tabs([
        "📊 Traffic Analytics",
        "🚦 Live Signal Simulator",
        "📜 Lane Details & History"
    ])

    with tab_analytics:
        st.markdown("#### 🧊 3D Holographic Intersection Density")
        render_3d_intersection(counts, pred)
        st.markdown("<br>", unsafe_allow_html=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Vehicle Count by Lane")
            st.bar_chart(df_lanes.set_index("Lane")[["Total Vehicles"]], color="#00f2fe")
        with c_right:
            st.markdown("#### AI Green Time vs Fixed Baseline (30s)")
            st.bar_chart(df_lanes.set_index("Lane")[["AI Green Time (s)", "Fixed Baseline (s)"]], color=["#10b981", "#64748b"])

        st.markdown("#### Vehicle Type Breakdown per Lane")
        st.bar_chart(df_lanes.set_index("Lane")[["Cars", "2-Wheelers", "Buses", "Trucks"]])

        csv_data = df_lanes.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Traffic Report (CSV)",
            data=csv_data,
            file_name=f"nexus_traffic_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            width="stretch"
        )

    with tab_signal:
        st.markdown("#### 🚦 Interactive 4-Lane Signal Simulation")
        ctrl_col1, ctrl_col2 = st.columns([1.4, 1.6])
        with ctrl_col1:
            emergency_lane = st.selectbox(
                "🚨 Emergency Vehicle Priority Override",
                ["None (AI Density Order)", "Lane 1", "Lane 2", "Lane 3", "Lane 4"],
                index=0,
                help="Prioritize a specific lane first with an immediate green signal."
            )
        with ctrl_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            run_sim_btn = st.button("▶️ START / REPLAY SIGNAL SIMULATION", width="stretch", type="primary")

        # Determine sleep interval from sidebar speed selector
        speed_map = {"1x (Real-time)": 1.0, "2x (Fast)": 0.5, "5x (Demo)": 0.2}
        step_sleep = speed_map.get(sim_speed, 0.5)

        sim_progress = st.empty()
        sim_placeholder = st.empty()

        # Always show the static ready state (or preview of order) when simulation isn't actively running
        lane_order = sorted([{"id": i, "time": int(t)} for i, t in enumerate(pred)], key=lambda x: x["time"], reverse=True)
        if emergency_lane != "None (AI Density Order)":
            prio_idx = int(emergency_lane.split()[-1]) - 1
            prio_item = next(item for item in lane_order if item["id"] == prio_idx)
            lane_order = [prio_item] + [item for item in lane_order if item["id"] != prio_idx]

        def draw_signal_grid(active_id, state, display_sec):
            with sim_placeholder.container():
                r1 = st.columns(4)
                for i in range(4):
                    is_active = (active_id == i)
                    is_red = (active_id is not None) and (not is_active)
                    is_green = is_active and state == "green"
                    is_yellow = is_active and state == "yellow"

                    red_class = "active" if is_red else ""
                    yellow_class = "active" if is_yellow else ""
                    green_class = "active" if is_green else ""
                    box_extra = "active-green" if is_green else ("active-yellow" if is_yellow else "")

                    timer_val = display_sec if is_active else f"{pred[i]}s"
                    timer_color = "#10b981" if is_green else ("#fbbf24" if is_yellow else ("#ef4444" if is_red else "#94a3b8"))

                    r1[i].markdown(f"""
                    <div class="lane-box {box_extra}">
                        <div class="lane-title">LANE {i+1}</div>
                        <div style="color:#94a3b8; font-size:0.75rem; margin-bottom:10px;">{counts[i]} vehicles • {get_density_label(counts[i])}</div>
                        <div class="traffic-pole">
                            <div class="light-bulb red {red_class}"></div>
                            <div class="light-bulb yellow {yellow_class}"></div>
                            <div class="light-bulb green {green_class}"></div>
                        </div>
                        <div class="timer-display" style="color: {timer_color}; border-color: {timer_color};">{timer_val}</div>
                    </div>
                    """, unsafe_allow_html=True)

        if run_sim_btn:
            total_steps = sum(item["time"] + 3 for item in lane_order)
            elapsed_steps = 0
            for active in lane_order:
                duration = active["time"]
                for sec in range(duration, -3, -1):
                    elapsed_steps += 1
                    state = "green" if sec > 0 else "yellow"
                    display_sec = f"{max(sec, 0)}s" if state == "green" else f"{abs(sec)}s"
                    sim_progress.progress(
                        min(1.0, elapsed_steps / max(1, total_steps)),
                        text=f"Active: LANE {active['id'] + 1} ({state.upper()}) • Speed: {sim_speed}"
                    )
                    draw_signal_grid(active["id"], state, display_sec)
                    time.sleep(step_sleep)
            st.balloons()
            st.success("🎉 Full Traffic Cycle Successfully Completed.")
        else:
            order_text = " → ".join([f"Lane {item['id']+1} ({item['time']}s)" for item in lane_order])
            st.caption(f"Planned Priority Order: **{order_text}**")
            draw_signal_grid(None, "idle", "--")

    with tab_history:
        st.markdown(f"#### Current Run Breakdown ({res['timestamp']})")
        st.dataframe(df_lanes, width="stretch", hide_index=True)

        if len(st.session_state.run_history) > 1:
            st.markdown("#### Session Run History")
            hist_rows = []
            for idx, r in enumerate(st.session_state.run_history, start=1):
                hist_rows.append({
                    "Run": f"#{len(st.session_state.run_history) - idx + 1}",
                    "Timestamp": r["timestamp"],
                    "Lane 1": r["counts"][0],
                    "Lane 2": r["counts"][1],
                    "Lane 3": r["counts"][2],
                    "Lane 4": r["counts"][3],
                    "Total": sum(r["counts"]),
                    "Cycle (s)": sum(r["pred"]),
                })
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)
else:
    st.info("👆 Upload video feeds for all 4 lanes and click **🚀 INITIATE SMART ANALYSIS** to unlock live analytics, vehicle-type breakdowns, CSV export, and the interactive signal simulator.")