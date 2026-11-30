"""Fit small models on 2017 bookings and compare on the same 2018 rows."""
from pathlib import Path
import json

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.preprocessing import prepare_hotel_reservations, CLASSIFICATION_FEATURES, REGRESSION_FEATURES


def predict(train, test, features, target, estimator):
    categories = train[features].select_dtypes(exclude="number").columns.tolist()
    transform = make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categories),
        remainder="passthrough",
    )
    return make_pipeline(transform, estimator).fit(train[features], train[target]).predict(test[features])


def main():
    path = Path(__file__).resolve().parent / "data" / "Hotel Reservations.csv"
    data = prepare_hotel_reservations(pd.read_csv(path), require_target=True)
    train = data.loc[data.arrival_year.eq(2017)]
    test = data.loc[data.arrival_year.eq(2018)]
    train_stays, test_stays = (rows.loc[rows.is_canceled.eq(0)] for rows in (train, test))
    cancellation = predict(train, test, CLASSIFICATION_FEATURES, "is_canceled",
                           HistGradientBoostingClassifier(max_iter=100, random_state=42))
    price = predict(train_stays, test_stays, REGRESSION_FEATURES, "avg_price_per_room",
                    HistGradientBoostingRegressor(max_iter=100, random_state=42))
    print(json.dumps({
        "classifier_test_rows": len(test),
        "cancel_f1": f1_score(test.is_canceled, cancellation),
        "majority_f1": f1_score(test.is_canceled, [train.is_canceled.mode()[0]] * len(test), zero_division=0),
        "regressor_test_rows": len(test_stays),
        "adr_mae": mean_absolute_error(test_stays.avg_price_per_room, price),
        "mean_adr_mae": mean_absolute_error(test_stays.avg_price_per_room,
                                           [train_stays.avg_price_per_room.mean()] * len(test_stays)),
    }, indent=2))


if __name__ == "__main__":
    main()
