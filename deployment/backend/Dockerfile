FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime

WORKDIR /app

# Install system dependencies and Python venv support
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libpq5 \
    python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

# Create Python virtual environment
RUN python -m venv /opt/venv

# Use virtual environment by default
ENV PATH="/opt/venv/bin:$PATH"

# Copy and install Python dependencies
COPY deployment/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy model code and backend files
COPY models/ /app/models/
COPY deployment/backend/ /app/deployment/backend/

# Configure Python imports
ENV PYTHONPATH=/app/models:/app/deployment/backend/src
ENV PYTHONUNBUFFERED=1

# Set backend working directory
WORKDIR /app/deployment/backend/src

# Backend port
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
