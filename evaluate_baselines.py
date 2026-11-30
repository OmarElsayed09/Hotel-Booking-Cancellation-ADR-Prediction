"""Reproducible constant baselines on Hotel Reservations (2017 -> 2018).

This is a small diagnostic, not an independent final evaluation. It does not
load or alter the bundled model artifacts or write to the source dataset.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error


def evaluate(path: Path) -> dict:
    data = pd.read_csv(path)
    numeric = ["arrival_year", "no_of_adults", "no_of_children", "avg_price_per_room"]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    finite = np.isfinite(data[numeric]).all(axis=1)
    data = data.loc[finite & ((data.no_of_adults + data.no_of_children) > 0) & (data.avg_price_per_room >= 0)]
    train = data.loc[data.arrival_year == 2017]
    test = data.loc[data.arrival_year == 2018]
    if train.empty or test.empty:
        raise ValueError("2017 training and 2018 diagnostic rows are required")
    valid = {"Canceled", "Not_Canceled"}
    if not set(data.booking_status.dropna()).issubset(valid) or data.booking_status.isna().any():
        raise ValueError("Unexpected booking status")
    majority = train.booking_status.mode().iloc[0]
    guess = np.repeat(majority, len(test))
    mean_price = float(train.avg_price_per_room.mean())
    return {
        "source": path.name,
        "train_year": 2017, "diagnostic_year": 2018,
        "train_rows": len(train), "diagnostic_rows": len(test),
        "majority_class": majority,
        "classification_accuracy": round(float(accuracy_score(test.booking_status, guess)), 4),
        "cancellation_f1": round(float(f1_score(test.booking_status, guess, pos_label="Canceled", zero_division=0)), 4),
        "mean_2017_adr": round(mean_price, 2),
        "constant_mean_adr_mae": round(float(mean_absolute_error(test.avg_price_per_room, np.repeat(mean_price, len(test)))), 2),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(__file__).resolve().parent / "data" / "Hotel Reservations.csv"), indent=2))
