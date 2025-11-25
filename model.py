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
