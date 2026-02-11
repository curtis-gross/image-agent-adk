FROM python:3.11-slim

WORKDIR /app

# Install system dependencies if needed (e.g. for some python packages)
# RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Set working directory to agents so adk can find the agents
WORKDIR /app/agents

# Bind to 0.0.0.0 so the container is accessible
# Cloud Run sets PORT (default 8080)
CMD ["sh", "-c", "adk web --host 0.0.0.0 --port ${PORT:-8080}"]
