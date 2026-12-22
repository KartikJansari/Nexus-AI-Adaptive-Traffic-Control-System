# 🚦 Nexus AI — Adaptive Traffic Control System

An AI-powered **4-lane Adaptive Traffic Signal Control** web application built with **YOLOv8**, **BoT-SORT**, **OpenCV**, **Scikit-learn (Random Forest)**, and **Streamlit** with a next-gen interactive **3D dashboard**.

Unlike fixed-time traffic lights, Nexus AI analyzes real-time road video feeds, counts vehicles **only in the camera's active lane**, automatically identifies traffic direction, filters out opposing and adjacent-lane traffic, and dynamically allocates green signal durations based on live congestion.

---

## ✨ Key Features

- **4-Lane Video Analysis:** Upload road videos for Lanes 1–4 and run end-to-end vehicle detection and counting.
- **Fast CPU- & Cloud-Optimized YOLOv8 Inference:** Uses `cap.grab()` frame skipping, `imgsz=384` inference, `max_width=560` resizing, JPEG-compressed live preview streaming (`quality=70`), automatic memory cleanup (`gc.collect()`), and a configurable **Detection Speed (Frame Skip `1–5`, default `3`)** slider.
- **2-Wheeler & Multi-Class Detection:** Detects **cars, motorcycles, bicycles (2-wheelers), buses, and trucks** with tuned confidence and BoT-SORT tracking thresholds.
- **Automatic Direction Identification:** Automatically detects dominant traffic flow (`GOING / AWAY ⬆️` or `COMING / TOWARDS ⬇️`) using area-weighted vertical displacement — no manual dropdowns needed.
- **Single-Lane Corridor & Opposing Filter:** Perspective trapezoid corridor excludes adjacent lanes (`Other lane`) and filters opposing-direction traffic (`Opposite (Ignored)`) while keeping slow/queued same-lane vehicles counted.
- **Same-Class Anti-Duplicate Tracking:** Prevents double-counting across frames without suppressing adjacent 2-wheelers or cars.
- **Adaptive Signal Timing (ML):** Uses a trained **Random Forest Regressor** (`signal_model.pkl`) to allocate optimal green durations proportionally to lane density.
- **Interactive 3D Dashboard:**
  - Animated 3D perspective cyber-grid background & holographic scanline sweep
  - Interactive mouse-tilt **3D Neural Core** hero widget
  - **3D Holographic 4-Way Intersection** with true 4-sided extruded density prisms scaled by real vehicle counts
  - KPI summary cards, live vehicle-type breakdown badges, interactive charts, and **CSV report export**
  - **Live Signal Simulator** with glowing 3D signal poles, yellow transition, configurable speed (`1x / 2x / 5x`), and **Emergency Vehicle Priority Override**
  - Session **Run History** table

---

## 🏗 System Architecture

```text
4 Lane Video Feeds (Lane 1–4)
        │
        ▼
OpenCV Frame Skipping & Preprocessing
        │
        ▼
YOLOv8 Nano + BoT-SORT Tracking (custom_tracker.yaml)
        │
        ▼
Auto-Direction Detection + Single-Lane & Opposing Filter
        │
        ▼
Vehicle Count & Class Breakdown (Cars, 2-Wheelers, Buses, Trucks)
        │
        ▼
Random Forest Regressor (signal_model.pkl)
        │
        ▼
Interactive 3D Analytics Dashboard & Live Signal Simulator
```

---

## 🛠 Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| Object Detection | Ultralytics YOLOv8 Nano (`yolov8n.pt`) |
| Multi-Object Tracking | BoT-SORT (`custom_tracker.yaml`) |
| Video Processing | OpenCV (`opencv-python-headless`) |
| Machine Learning | Scikit-learn (`RandomForestRegressor`, `joblib`) |
| Web UI & 3D Visuals | Streamlit + Custom HTML/CSS/JS |
| Data & Charts | NumPy, Pandas |

---

## 📂 Project Structure

```text
Nexus-AI-Adaptive-Traffic-Control-System/
├── .devcontainer/
│   └── devcontainer.json      # GitHub Codespaces / Dev Container setup
├── packages.txt               # Root system libs for Streamlit Community Cloud
├── README.md                  # GitHub landing documentation
└── Nexus_AI_Traffic_Project/
    ├── app3.py                # Main Streamlit application & 3D dashboard
    ├── custom_tracker.yaml    # Tuned BoT-SORT tracker configuration
    ├── signal_model.pkl       # Trained Random Forest green-time model
    ├── yolov8n.pt             # YOLOv8 Nano pretrained weights
    ├── requirements.txt       # Python dependencies (incl. lap>=0.5.12)
    ├── packages.txt           # System dependencies copy
    ├── Dockerfile             # Container setup for Docker deployments
    ├── traffic.ipynb          # Model training / experimentation notebook
    └── README.md              # Project documentation
```

---

## 🚀 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/KartikJansari/Nexus-AI-Adaptive-Traffic-Control-System.git
cd Nexus-AI-Adaptive-Traffic-Control-System/Nexus_AI_Traffic_Project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the app
```bash
streamlit run app3.py
```

Open **http://localhost:8501** in your browser.

---

## ☁️ Deployment

### Option 1: Streamlit Community Cloud (Free)
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Select repository: `KartikJansari/Nexus-AI-Adaptive-Traffic-Control-System`.
3. Set **Branch** to `main` and **Main file path** to `Nexus_AI_Traffic_Project/app3.py`.
4. Click **Deploy!** (`requirements.txt` and `packages.txt` are detected automatically.)

### Option 2: Docker (Render / Railway / Self-Hosted)
```bash
docker build -t nexus-ai-traffic .
docker run -p 7860:7860 nexus-ai-traffic
```

---

## 🎛 Controls & Legend

- **Detection Speed (Frame Skip `1–5`):** `1–2` for highest accuracy, `3` balanced for Streamlit Cloud (default), `4–5` fastest/lightest.
- **Signal Simulation Speed:** `1x (Real-time)`, `2x (Fast)`, or `5x (Demo)`.
- **Bounding Box Colors:**
  - 🟢 **Green:** Same lane — counted
  - 🟡 **Yellow:** Same lane — tracking
  - 🔴 **Red:** Opposite direction — ignored
  - ⚪ **Gray:** Other lane — ignored

---

## 🌍 Sustainable Development Goals (SDG)

- **SDG 11 — Sustainable Cities and Communities:** Reduces intersection congestion and waiting time.
- **SDG 13 — Climate Action:** Minimizes idling fuel wastage and tailpipe emissions.

---

## 👨‍💻 Author

**Kartik Jansari**  
GitHub: [@KartikJansari](https://github.com/KartikJansari)
