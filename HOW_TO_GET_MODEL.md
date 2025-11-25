# How to Get diabetes_model.pkl

The `diabetes_model.pkl` file is created by training the model. You have two options:

## Option 1: Using Docker Compose (Easiest - Recommended)

Docker Compose will automatically:
1. Train the model
2. Save it to `./models/diabetes_model.pkl`
3. Start the FastAPI service

### Steps:

1. **First, download the dataset** (you only need to do this once):

   **Using Kaggle API:**
   ```bash
   # Install kaggle if not already installed
   pip install kaggle
   
   # Set up Kaggle credentials (see README.md Section 5)
   # Place kaggle.json in ~/.kaggle/ (Linux/Mac) or C:\Users\<YourUser>\.kaggle\ (Windows)
   
   # Download the dataset
   kaggle datasets download -d uciml/pima-indians-diabetes-database
   
   # Create data directory and unzip
   mkdir -p data
   unzip pima-indians-diabetes-database.zip -d data/
   ```

   **OR manually download:**
   - Go to: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
   - Download `diabetes.csv`
   - Place it in `data/diabetes.csv`

2. **Run Docker Compose:**
   ```bash
   docker-compose up --build
   ```

   This will:
   - Train the model automatically
   - Save it to `./models/diabetes_model.pkl`
   - Start the API service

3. **The model file will be at:**
   ```
   ./models/diabetes_model.pkl
   ```

---

## Option 2: Manual/Local Training

Train the model locally before using Docker:

### Steps:

1. **Download the dataset** (same as Option 1, Step 1)

2. **Create and activate virtual environment:**
   ```bash
   python -m venv venv
   
   # Windows
   .\venv\Scripts\Activate.ps1
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model:**
   ```bash
   python model.py
   ```

   This will create `diabetes_model.pkl` in the project root.

5. **For Docker Compose, move it to models directory:**
   ```bash
   mkdir -p models
   mv diabetes_model.pkl models/
   ```

---

## Quick Check

After training, verify the model exists:

```bash
# Check if model file exists
ls models/diabetes_model.pkl    # Docker Compose location
# OR
ls diabetes_model.pkl           # Local training location
```

---

## Troubleshooting

**Error: "Could not find data/diabetes.csv"**
- Make sure you've downloaded the dataset
- Verify the file is at `data/diabetes.csv`

**Error: "Model file not found"**
- If using Docker Compose, check logs: `docker-compose logs train-model`
- If training locally, make sure `python model.py` completed successfully

**Dataset download issues:**
- See README.md Section 5-6 for detailed Kaggle API setup instructions

