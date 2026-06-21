"""
Train a Logistic Regression model to classify sonar signals as
Rock (R) or Mine (M), and save the trained model to disk.

Run from the project root:
    python src/train.py
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sonar_data.csv"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.sav"


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the sonar dataset and split it into features (X) and labels (Y)."""
    sonar_data = pd.read_csv(path, header=None)
    X = sonar_data.drop(columns=60)
    Y = sonar_data[60]
    return X, Y


def train_model(X, Y) -> tuple[LogisticRegression, float, float]:
    """Train a Logistic Regression model and return it with train/test accuracy."""
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.1, stratify=Y, random_state=1
    )

    model = LogisticRegression()
    model.fit(X_train, Y_train)

    train_accuracy = accuracy_score(model.predict(X_train), Y_train)
    test_accuracy = accuracy_score(model.predict(X_test), Y_test)

    return model, train_accuracy, test_accuracy


def main():
    print(f"Loading data from {DATA_PATH} ...")
    X, Y = load_data(DATA_PATH)
    print(f"Dataset shape: {X.shape}, Labels: {Y.value_counts().to_dict()}")

    print("Training Logistic Regression model...")
    model, train_acc, test_acc = train_model(X, Y)

    print(f"Accuracy on training data : {train_acc:.4f}")
    print(f"Accuracy on test data     : {test_acc:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
