# ─── Stage 1: Base ──────────────────────────────────────────────────
FROM python:3.11-slim AS base

# Install system dependencies for OpenCV and Tesseract
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1-mesa-glx \
    libglib2.0-0 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ─── Stage 2: Dependencies ──────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── Stage 3: Application ───────────────────────────────────────────
COPY . .

# Create required directories
RUN mkdir -p uploads data/vectorstore

# Expose ports for FastAPI and Streamlit
EXPOSE 8000 8501

# Default command: run the FastAPI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
