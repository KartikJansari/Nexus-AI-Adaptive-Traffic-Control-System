FROM python:3.11-slim

WORKDIR /app

# Minimal system libraries needed by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the Docker image lean and fast
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app3.py custom_tracker.yaml signal_model.pkl yolov8n.pt ./

# Hugging Face Spaces serves apps on port 7860
EXPOSE 7860

CMD ["streamlit", "run", "app3.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
