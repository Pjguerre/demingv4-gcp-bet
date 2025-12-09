# --- Stage 1: Builder Stage ---
FROM python:3.11-slim as builder

ENV PYTHONUNBUFFERED 1
ENV APP_HOME /app
WORKDIR $APP_HOME

# 1. Install critical system dependencies:
RUN apt-get update --fix-missing && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    gcc \
    gfortran \
    libopenblas-dev && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
# Install packages into a known directory for easier copying
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# --- Stage 2: Final Runtime Stage ---
FROM python:3.11-slim

ENV APP_HOME /app
WORKDIR $APP_HOME

# Copy installed packages from the builder stage
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /install /usr/local

# Copy the application files and template
COPY . $APP_HOME/
COPY index.html $APP_HOME/

# Cloud Run containers must listen on the port defined by the PORT environment variable (default: 8080)
EXPOSE 8080

# Command to run the FastAPI application using uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]