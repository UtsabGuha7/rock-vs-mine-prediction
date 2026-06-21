"""
Load the trained model and predict whether a given sonar reading
corresponds to a Rock (R) or a Mine (M).

Run from the project root (after running train.py at least once):
    python src/predict.py
"""

import pickle
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.sav"

# Example reading - swap this out with real sonar data (60 values, comma separated)
SAMPLE_INPUT = (
   0.0093,0.0269,0.0217,0.0339,0.0305,0.1172,0.1450,0.0638,0.0740,0.1360,0.2132,0.3738,0.3738,0.2673,0.2333,0.5367,0.7312,0.7659,0.6271,0.4395,0.4330,0.4326,0.5544,0.7360,0.8589,0.8989,0.9420,0.9401,0.9379,0.8575,0.7284,0.6700,0.7547,0.8773,0.9919,0.9922,0.9419,0.8388,0.6605,0.4816,0.2917,0.1769,0.1136,0.0701,0.1578,0.1938,0.1106,0.0693,0.0176,0.0205,0.0309,0.0212,0.0091,0.0056,0.0086,0.0092,0.0070,0.0116,0.0060,0.0110)


def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(model, input_data) -> str:
    """Return 'Rock' or 'Mine' for a single 60-value sonar reading."""
    input_array = np.asarray(input_data).reshape(1, -1)
    prediction = model.predict(input_array)
    return "Rock" if prediction[0] == "R" else "Mine"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model found at {MODEL_PATH}. Run `python src/train.py` first."
        )

    model = load_model(MODEL_PATH)
    result = predict(model, SAMPLE_INPUT)
    print(f"The object is a {result}")


if __name__ == "__main__":
    main()
