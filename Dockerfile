# Use a stable Python slim image
FROM python:3.11-slim

# Install system dependencies required by OpenCV and MediaPipe inside Linux containers
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install uv for fast package resolutions
RUN pip install uv

# Copy and install python dependencies
COPY requirements.txt .
RUN uv pip install --system --no-cache -r requirements.txt

# Copy project source directories
COPY config/ config/
COPY src/ src/
COPY api/ api/
COPY dashboard/ dashboard/
COPY scripts/ scripts/
COPY models/ models/
COPY .env.example .env.example

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000
EXPOSE 8501

# Default startup command (runs the API, compose can override for dashboard/monitoring)
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
