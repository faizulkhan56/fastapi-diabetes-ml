"""
Wait script to ensure the model file exists before starting the FastAPI service.
This is used in Docker Compose to ensure the model is trained before the API starts.
"""
import os
import time
from pathlib import Path

MODEL_PATH = Path(os.getenv("MODEL_PATH", "diabetes_model.pkl"))
MAX_WAIT_TIME = 300  # Maximum wait time in seconds (5 minutes)
CHECK_INTERVAL = 2  # Check every 2 seconds

def wait_for_model():
    """Wait for the model file to be created."""
    print(f"Waiting for model file at: {MODEL_PATH}")
    start_time = time.time()
    
    while not MODEL_PATH.exists():
        elapsed = time.time() - start_time
        if elapsed > MAX_WAIT_TIME:
            raise FileNotFoundError(
                f"Model file not found after {MAX_WAIT_TIME} seconds. "
                f"Expected path: {MODEL_PATH}"
            )
        print(f"Model file not found yet. Waiting... ({elapsed:.1f}s elapsed)")
        time.sleep(CHECK_INTERVAL)
    
    print(f"✓ Model file found at: {MODEL_PATH}")
    print(f"  File size: {MODEL_PATH.stat().st_size} bytes")
    return True

if __name__ == "__main__":
    wait_for_model()

