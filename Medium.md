# Building a Production-Ready Diabetes Prediction API with FastAPI, Machine Learning, and Docker Compose

*A comprehensive guide to deploying a machine learning model as a RESTful API with automated training and serving pipeline*

---

## Table of Contents

1. [Introduction](#introduction)
2. [Theoretical Background](#theoretical-background)
3. [Project Architecture](#project-architecture)
4. [Project Structure](#project-structure)
5. [Code Deep Dive](#code-deep-dive)
6. [Docker & Containerization](#docker--containerization)
7. [Testing the API](#testing-the-api)
8. [System Diagrams](#system-diagrams)
9. [Best Practices & MLOps](#best-practices--mlops)
10. [Conclusion](#conclusion)

---

## Introduction

In this article, we'll explore how to build a complete machine learning API solution that predicts diabetes risk using patient medical data. This project demonstrates modern MLOps practices by combining:

- **Machine Learning**: Random Forest Classifier for diabetes prediction
- **API Development**: FastAPI for high-performance REST API
- **Containerization**: Docker for consistent deployment
- **Orchestration**: Docker Compose for automated training and serving pipeline

The system automatically trains the model before serving predictions, ensuring the API always has the latest trained model available.

---

## Theoretical Background

### Machine Learning: Random Forest Classifier

**Random Forest** is an ensemble learning method that operates by constructing multiple decision trees during training and outputting the mode of the classes (classification) or mean prediction (regression) of the individual trees.

#### Key Concepts:

1. **Ensemble Learning**: Combines predictions from multiple models to improve accuracy and robustness
2. **Bootstrap Aggregating (Bagging)**: Each tree is trained on a random subset of data
3. **Feature Randomness**: Each split considers only a random subset of features
4. **Voting Mechanism**: Final prediction is the majority vote of all trees

#### Why Random Forest for Medical Prediction?

- **Handles Non-linearity**: Medical data often has complex relationships
- **Feature Importance**: Provides insights into which features matter most
- **Robust to Overfitting**: Multiple trees reduce overfitting risk
- **No Feature Scaling Required**: Works well with mixed data types
- **Interpretability**: Can extract feature importance scores

### FastAPI: Modern Python Web Framework

**FastAPI** is a modern, fast web framework for building APIs with Python 3.7+ based on standard Python type hints.

#### Key Features:

- **High Performance**: Comparable to NodeJS and Go
- **Automatic Documentation**: Interactive API docs (Swagger/OpenAPI)
- **Type Safety**: Pydantic models for request/response validation
- **Async Support**: Built-in support for async/await
- **Standards Based**: Based on OpenAPI and JSON Schema

### MLOps: Machine Learning Operations

**MLOps** is the practice of deploying and maintaining machine learning models in production reliably and efficiently.

#### Core Principles:

1. **Versioning**: Track model versions and data versions
2. **Automation**: Automate training, testing, and deployment
3. **Monitoring**: Track model performance and data drift
4. **Reproducibility**: Ensure consistent results across environments
5. **Separation of Concerns**: Separate training from serving

---

## Project Architecture

### High-Level Architecture

The system follows a **two-phase architecture**:

1. **Training Phase** (Offline): Heavy computation, runs once or periodically
2. **Serving Phase** (Online): Lightweight inference, handles real-time requests

This separation is crucial for production ML systems because:
- Training is computationally expensive and time-consuming
- Serving needs to be fast and responsive
- Models don't need retraining for every prediction

### Data Flow

```
Dataset (CSV) → Data Preprocessing → Model Training → Model Serialization → Model Storage
                                                                                    ↓
Client Request → API Validation → Feature Extraction → Model Inference → Prediction Response
```

---

## Project Structure

```
fastapi-diabetes-ml/
├── data/                          # Dataset directory (not in git)
│   └── diabetes.csv               # Pima Indians Diabetes Dataset
├── models/                        # Trained models directory (not in git)
│   └── diabetes_model.pkl        # Serialized Random Forest model
├── main.py                        # FastAPI application
├── model.py                       # Model training script
├── wait_for_model.py              # Model availability checker
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Docker image definition
├── docker-compose.yml             # Multi-container orchestration
├── .dockerignore                  # Docker build exclusions
├── .gitignore                     # Git exclusions
├── README.md                      # Project documentation
├── HOW_TO_GET_MODEL.md            # Model generation guide
└── Medium.md                      # This article
```

### Directory Responsibilities

- **`data/`**: Contains the training dataset (excluded from version control)
- **`models/`**: Stores trained model files (excluded from version control)
- **Root files**: Application code, configuration, and documentation

---

## Code Deep Dive

### 1. Model Training (`model.py`)

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import os
from pathlib import Path

DATA_PATH = Path("data") / "diabetes.csv"
MODEL_PATH = Path(os.getenv("MODEL_PATH", "diabetes_model.pkl"))

def train_and_save_model():
    # Load dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. "
            "Make sure you have downloaded the dataset into the data/ folder."
        )

    data = pd.read_csv(DATA_PATH)

    # Separate features and target
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    # Train RandomForest model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    # Save the model
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"Model trained and saved successfully as '{MODEL_PATH}'")

if __name__ == "__main__":
    train_and_save_model()
```

#### Code Explanation:

1. **Path Configuration**: Uses environment variables for flexibility (Docker support)
2. **Data Loading**: Loads CSV using pandas
3. **Feature-Target Separation**: Drops the target column (`Outcome`) from features
4. **Model Training**: Creates RandomForest with 100 trees, fixed random seed for reproducibility
5. **Model Serialization**: Uses pickle to save the trained model to disk

#### Key Design Decisions:

- **Environment Variable Support**: `MODEL_PATH` allows different paths in Docker vs local
- **Error Handling**: Validates dataset existence before processing
- **Reproducibility**: Fixed `random_state=42` ensures consistent results

### 2. FastAPI Application (`main.py`)

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle
import pandas as pd
import os
from pathlib import Path
from typing import Literal

# Path to the trained model file
MODEL_PATH = Path(os.getenv("MODEL_PATH", "diabetes_model.pkl"))

app = FastAPI(
    title="Diabetes Prediction API",
    description="Serve a trained RandomForest model using FastAPI.",
    version="1.0.0",
)

# Load the trained model at startup
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {MODEL_PATH}. "
        "Train the model first by running: python model.py"
    )

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
```

#### Code Explanation:

**Model Loading at Startup**:
- Model is loaded once when the application starts
- This is more efficient than loading on every request
- If model doesn't exist, the application fails fast with a clear error

**Pydantic Models for Validation**:

```python
class DiabetesInput(BaseModel):
    Pregnancies: int = Field(..., ge=0, description="Number of pregnancies")
    Glucose: float = Field(..., ge=0, description="Plasma glucose concentration")
    BloodPressure: float = Field(..., ge=0, description="Diastolic blood pressure (mm Hg)")
    SkinThickness: float = Field(..., ge=0, description="Triceps skin fold thickness (mm)")
    Insulin: float = Field(..., ge=0, description="2-Hour serum insulin (mu U/ml)")
    BMI: float = Field(..., ge=0, description="Body mass index")
    DiabetesPedigreeFunction: float = Field(..., ge=0, description="Diabetes pedigree function")
    Age: int = Field(..., ge=0, description="Age in years")
```

- **Type Safety**: Each field has explicit type (int/float)
- **Validation**: `ge=0` ensures non-negative values
- **Documentation**: Descriptions auto-generate API docs
- **Required Fields**: `...` means field is required

**Prediction Endpoint**:

```python
@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(diabetes: DiabetesInput):
    feature_names = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    ]

    data = pd.DataFrame(
        [[
            diabetes.Pregnancies,
            diabetes.Glucose,
            diabetes.BloodPressure,
            diabetes.SkinThickness,
            diabetes.Insulin,
            diabetes.BMI,
            diabetes.DiabetesPedigreeFunction,
            diabetes.Age,
        ]],
        columns=feature_names,
    )

    prediction = model.predict(data)[0]
    result = "diabetic" if prediction == 1 else "non-diabetic"

    return PredictionResponse(prediction=result)
```

#### Key Features:

1. **DataFrame Construction**: Converts Pydantic model to pandas DataFrame
2. **Feature Ordering**: Ensures features match training order
3. **Prediction**: Single prediction (index [0]) since we pass one row
4. **Response Mapping**: Converts binary (0/1) to human-readable labels

### 3. Model Wait Script (`wait_for_model.py`)

```python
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
```

#### Purpose:

- **Docker Compose Coordination**: Ensures API service waits for model training
- **Timeout Protection**: Prevents infinite waiting
- **Progress Feedback**: Logs waiting status for debugging
- **File Validation**: Confirms model file exists and has content

---

## Docker & Containerization

### Dockerfile Analysis

```dockerfile
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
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

# Default command to run the app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Layer-by-Layer Breakdown:

1. **Base Image**: `python:3.12-slim` - Minimal Python image
2. **Working Directory**: Sets `/app` as the working directory
3. **System Dependencies**: Installs build tools for Python packages
4. **Python Dependencies**: Installs from `requirements.txt` (cached layer)
5. **Application Code**: Copies all project files
6. **Directory Creation**: Creates required directories
7. **Port Exposure**: Documents the port the app uses
8. **Default Command**: Runs FastAPI server (overridden in docker-compose)

### Docker Compose Orchestration

```yaml
version: '3.8'

services:
  train-model:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: diabetes-train-model
    volumes:
      - ./data:/app/data
      - ./models:/app/models
    command: sh -c "mkdir -p /app/models && python model.py"
    environment:
      - MODEL_PATH=/app/models/diabetes_model.pkl
    networks:
      - diabetes-network

  api:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: diabetes-api
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    command: sh -c "python wait_for_model.py && uvicorn main:app --host 0.0.0.0 --port 8000"
    depends_on:
      train-model:
        condition: service_completed_successfully
    environment:
      - MODEL_PATH=/app/models/diabetes_model.pkl
    networks:
      - diabetes-network
    restart: unless-stopped
```

#### Key Features:

1. **Service Dependencies**: `depends_on` ensures training completes first
2. **Volume Sharing**: Both services share `models/` and `data/` directories
3. **Environment Variables**: Configurable model path
4. **Network Isolation**: Services communicate on private network
5. **Auto-restart**: API service restarts on failure

---

## Testing the API

### 1. Health Check

```bash
curl http://localhost:8000/
```

**Expected Response**:
```json
{
  "message": "Welcome to the Diabetes Prediction API"
}
```

### 2. Prediction Request

**Example: Likely Diabetic Patient**

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pregnancies": 6,
    "Glucose": 148,
    "BloodPressure": 72,
    "SkinThickness": 35,
    "Insulin": 0,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.627,
    "Age": 50
  }'
```

**Expected Response**:
```json
{
  "prediction": "diabetic"
}
```

**Example: Likely Non-Diabetic Patient**

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pregnancies": 1,
    "Glucose": 85,
    "BloodPressure": 66,
    "SkinThickness": 29,
    "Insulin": 0,
    "BMI": 26.6,
    "DiabetesPedigreeFunction": 0.351,
    "Age": 31
  }'
```

**Expected Response**:
```json
{
  "prediction": "non-diabetic"
}
```

### 3. Interactive API Documentation

Visit `http://localhost:8000/docs` for Swagger UI where you can:
- See all available endpoints
- Test endpoints interactively
- View request/response schemas
- See example requests

### 4. Validation Testing

**Test Invalid Input (Negative Value)**:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pregnancies": -1,
    "Glucose": 85,
    "BloodPressure": 66,
    "SkinThickness": 29,
    "Insulin": 0,
    "BMI": 26.6,
    "DiabetesPedigreeFunction": 0.351,
    "Age": 31
  }'
```

**Expected Response** (Validation Error):
```json
{
  "detail": [
    {
      "loc": ["body", "Pregnancies"],
      "msg": "ensure this value is greater than or equal to 0",
      "type": "value_error.number.not_ge"
    }
  ]
}
```

---

## System Diagrams

### 1. Component Diagram

```mermaid
graph TB
    subgraph "Client Layer"
        Browser[Web Browser]
        CLI[cURL/Postman]
        App[Client Application]
    end

    subgraph "API Layer"
        FastAPI[FastAPI Application]
        Pydantic[Pydantic Validator]
        Uvicorn[Uvicorn Server]
    end

    subgraph "ML Layer"
        Model[Random Forest Model]
        Predictor[Prediction Engine]
    end

    subgraph "Data Layer"
        CSV[CSV Dataset]
        PKL[Serialized Model]
        Volumes[Docker Volumes]
    end

    subgraph "Container Layer"
        TrainContainer[Training Container]
        APIContainer[API Container]
        Compose[Docker Compose]
    end

    Browser --> FastAPI
    CLI --> FastAPI
    App --> FastAPI
    
    FastAPI --> Pydantic
    FastAPI --> Uvicorn
    Uvicorn --> FastAPI
    
    FastAPI --> Predictor
    Predictor --> Model
    
    Model --> PKL
    PKL --> Volumes
    
    CSV --> TrainContainer
    TrainContainer --> PKL
    PKL --> APIContainer
    
    Compose --> TrainContainer
    Compose --> APIContainer
```

### 2. Sequence Diagram - Training and Serving Flow

```mermaid
sequenceDiagram
    participant User
    participant DockerCompose
    participant TrainContainer
    participant DataVolume
    participant ModelVolume
    participant APIContainer
    participant FastAPI
    participant MLModel

    User->>DockerCompose: docker-compose up
    DockerCompose->>TrainContainer: Start train-model service
    TrainContainer->>DataVolume: Read data/diabetes.csv
    DataVolume-->>TrainContainer: Return dataset
    TrainContainer->>TrainContainer: Train RandomForest model
    TrainContainer->>ModelVolume: Save diabetes_model.pkl
    TrainContainer-->>DockerCompose: Training completed
    
    DockerCompose->>APIContainer: Start api service (after training)
    APIContainer->>APIContainer: Run wait_for_model.py
    APIContainer->>ModelVolume: Check for model file
    ModelVolume-->>APIContainer: Model file exists
    APIContainer->>FastAPI: Start Uvicorn server
    FastAPI->>ModelVolume: Load diabetes_model.pkl
    ModelVolume-->>FastAPI: Return model
    FastAPI->>MLModel: Initialize model in memory
    APIContainer-->>DockerCompose: API service ready
    
    User->>FastAPI: POST /predict with patient data
    FastAPI->>FastAPI: Validate input (Pydantic)
    FastAPI->>MLModel: Predict(diabetes features)
    MLModel-->>FastAPI: Return prediction (0 or 1)
    FastAPI->>FastAPI: Convert to "diabetic"/"non-diabetic"
    FastAPI-->>User: Return JSON response
```

### 3. Flow Diagram - Request Processing

```mermaid
flowchart TD
    Start([Client Request]) --> Validate{Validate Input}
    Validate -->|Invalid| Error[Return 422 Validation Error]
    Validate -->|Valid| Extract[Extract Features]
    Extract --> Format[Format as DataFrame]
    Format --> Predict[Model.predict]
    Predict --> Binary{Binary Result?}
    Binary -->|1| Diabetic[Return 'diabetic']
    Binary -->|0| NonDiabetic[Return 'non-diabetic']
    Diabetic --> End([Response])
    NonDiabetic --> End
    Error --> End
    
    style Start fill:#e1f5ff
    style End fill:#d4edda
    style Error fill:#f8d7da
    style Diabetic fill:#fff3cd
    style NonDiabetic fill:#d1ecf1
```

### 4. Architecture Flow Diagram

```mermaid
flowchart LR
    subgraph "Development"
        Code[Source Code]
        Data[Dataset CSV]
    end
    
    subgraph "Training Phase"
        Train[Train Model]
        Save[Save Model.pkl]
    end
    
    subgraph "Containerization"
        Build[Build Docker Image]
        Compose[Docker Compose]
    end
    
    subgraph "Deployment"
        TrainContainer[Training Container]
        APIContainer[API Container]
    end
    
    subgraph "Runtime"
        API[FastAPI Server]
        Model[Loaded Model]
    end
    
    subgraph "Client"
        Request[HTTP Request]
        Response[HTTP Response]
    end
    
    Code --> Build
    Data --> TrainContainer
    Build --> Compose
    Compose --> TrainContainer
    Compose --> APIContainer
    TrainContainer --> Train
    Train --> Save
    Save --> APIContainer
    APIContainer --> API
    API --> Model
    Request --> API
    Model --> Response
    
    style Train fill:#ffd700
    style API fill:#4CAF50
    style Model fill:#2196F3
```

### 5. Data Flow Diagram

```mermaid
flowchart TD
    subgraph "Input"
        CSV[diabetes.csv<br/>768 rows × 9 columns]
    end
    
    subgraph "Preprocessing"
        Load[Load CSV with Pandas]
        Split[Split Features & Target]
        X[Features X<br/>8 columns]
        Y[Target Y<br/>Outcome column]
    end
    
    subgraph "Training"
        RF[RandomForestClassifier<br/>n_estimators=100]
        Fit[model.fit X, y]
        Trained[Trained Model Object]
    end
    
    subgraph "Serialization"
        Pickle[pickle.dump]
        PKL[diabetes_model.pkl<br/>Binary File]
    end
    
    subgraph "Serving"
        LoadModel[pickle.load]
        InMemory[Model in Memory]
        Predict[model.predict]
    end
    
    subgraph "Output"
        Result[Prediction Result<br/>0 or 1]
        Label[Human Readable<br/>'diabetic' or 'non-diabetic']
    end
    
    CSV --> Load
    Load --> Split
    Split --> X
    Split --> Y
    X --> RF
    Y --> RF
    RF --> Fit
    Fit --> Trained
    Trained --> Pickle
    Pickle --> PKL
    PKL --> LoadModel
    LoadModel --> InMemory
    InMemory --> Predict
    Predict --> Result
    Result --> Label
    
    style CSV fill:#e3f2fd
    style PKL fill:#fff3e0
    style Label fill:#e8f5e9
```

### 6. Docker Compose Service Interaction

```mermaid
graph TB
    subgraph "Docker Compose Orchestration"
        Compose[Docker Compose<br/>Orchestrator]
    end
    
    subgraph "Network: diabetes-network"
        subgraph "Service 1: train-model"
            Train[Training Container]
            TrainVol1[Volume: ./data]
            TrainVol2[Volume: ./models]
        end
        
        subgraph "Service 2: api"
            API[API Container]
            APIVol1[Volume: ./models]
            APIVol2[Volume: ./data]
            Wait[wait_for_model.py]
            Uvicorn[Uvicorn Server]
        end
    end
    
    subgraph "Host File System"
        HostData[./data/diabetes.csv]
        HostModels[./models/diabetes_model.pkl]
    end
    
    Compose -->|1. Start First| Train
    Train --> TrainVol1
    Train --> TrainVol2
    TrainVol1 -.->|Bind Mount| HostData
    TrainVol2 -.->|Bind Mount| HostModels
    
    Compose -->|2. Wait for Completion| Train
    Train -->|3. Training Done| Compose
    
    Compose -->|4. Start After| API
    API --> Wait
    Wait -->|Check| APIVol1
    APIVol1 -.->|Bind Mount| HostModels
    APIVol2 -.->|Bind Mount| HostData
    Wait -->|5. Model Found| Uvicorn
    Uvicorn -->|6. Load Model| APIVol1
    
    style Compose fill:#4CAF50
    style Train fill:#FF9800
    style API fill:#2196F3
    style HostModels fill:#FFC107
```

---

## Best Practices & MLOps

### 1. Model Versioning

**Current Implementation**: Basic file-based storage

**Production Recommendation**:
- Use MLflow or DVC for model versioning
- Store model metadata (training date, metrics, hyperparameters)
- Tag models with versions (v1.0.0, v1.1.0)

### 2. Monitoring & Logging

**Add**:
- Request logging (input features, predictions, latency)
- Model performance metrics
- Error tracking and alerting
- Health check endpoints with model status

### 3. Data Validation

**Current**: Basic Pydantic validation

**Enhance**:
- Range validation (e.g., Glucose: 0-500 mg/dL)
- Statistical validation (outlier detection)
- Data drift detection

### 4. Security

**Add**:
- API authentication (API keys, OAuth)
- Rate limiting
- Input sanitization
- HTTPS/TLS encryption

### 5. Scalability

**Current**: Single container

**Production Options**:
- Horizontal scaling with multiple API containers
- Load balancer (Nginx, Traefik)
- Kubernetes deployment
- Auto-scaling based on request volume

### 6. Testing

**Add**:
- Unit tests for model training
- Integration tests for API endpoints
- Load testing for performance
- A/B testing for model comparison

---

## Conclusion

This project demonstrates a complete MLOps pipeline from model training to API deployment using modern tools and best practices. Key takeaways:

1. **Separation of Concerns**: Training and serving are separate, allowing independent scaling
2. **Containerization**: Docker ensures consistency across environments
3. **Automation**: Docker Compose orchestrates the entire pipeline
4. **Type Safety**: Pydantic provides runtime validation and documentation
5. **Developer Experience**: FastAPI's auto-documentation improves API usability

### Next Steps

- Add model versioning with MLflow
- Implement comprehensive logging and monitoring
- Add authentication and rate limiting
- Deploy to cloud (AWS, GCP, Azure)
- Set up CI/CD pipeline
- Add model retraining automation

### Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Scikit-learn Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Docker Compose Documentation](https://docs.docker.com/compose/)
- [MLOps Best Practices](https://ml-ops.org/)

---

**Happy Coding! 🚀**

*This article covers the complete implementation of a production-ready ML API. Feel free to extend it with additional features based on your requirements.*

