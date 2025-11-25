FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies (optional but good for many projects)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

# Copy dependency list and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project into the image
COPY . .

# Create directories for models and data
RUN mkdir -p /app/models /app/data

# Expose FastAPI/Uvicorn port
EXPOSE 8000

# Default command to run the app (can be overridden in docker-compose)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
