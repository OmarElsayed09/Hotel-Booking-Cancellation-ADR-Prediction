"""Check a trusted local model artifact on one synthetic booking.

Run one artifact per process to limit peak memory. This checks deserialization
and inference, not model accuracy. Only load artifacts from trusted sources.
"""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from api import BookingInput
from src.prediction import validate_booking_data
from src.preprocessing import CLASSIFICATION_FEATURES, REGRESSION_FEATURES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=('classifier', 'regressor'))
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent / 'models'
    filename = 'cancellation_classifier.joblib' if args.model == 'classifier' else 'pricing_regressor.joblib'
    features = CLASSIFICATION_FEATURES if args.model == 'classifier' else REGRESSION_FEATURES
    booking = validate_booking_data(pd.DataFrame([BookingInput().model_dump()]))
    model = joblib.load(directory / filename, mmap_mode='r')
    result = np.asarray(model.predict_proba(booking[features]) if args.model == 'classifier' else model.predict(booking[features]), dtype=float)
    if args.model == 'classifier':
        if result.shape != (1, 2) or not np.isfinite(result).all() or (result < 0).any() or (result > 1).any():
            raise ValueError('Classifier returned invalid probabilities')
        print('Classifier artifact loaded; synthetic booking probability:', round(float(result[0, 1]), 4))
    else:
        if result.shape != (1,) or not np.isfinite(result).all() or (result < 0).any():
            raise ValueError('Regressor returned an invalid price')
        print('Regressor artifact loaded; synthetic booking ADR:', round(float(result[0]), 2))


if __name__ == '__main__':
    main()
