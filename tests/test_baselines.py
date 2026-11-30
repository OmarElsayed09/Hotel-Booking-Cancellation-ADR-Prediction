import pandas as pd
import pytest
from evaluate_baselines import evaluate


def test_baseline_uses_only_2017_for_constants(tmp_path):
    data = pd.DataFrame([
        {'arrival_year': 2017, 'no_of_adults': 1, 'no_of_children': 0, 'avg_price_per_room': 100, 'booking_status': 'Not_Canceled'},
        {'arrival_year': 2017, 'no_of_adults': 1, 'no_of_children': 0, 'avg_price_per_room': 120, 'booking_status': 'Not_Canceled'},
        {'arrival_year': 2018, 'no_of_adults': 1, 'no_of_children': 0, 'avg_price_per_room': 200, 'booking_status': 'Canceled'},
    ])
    path = tmp_path / 'bookings.csv'
    data.to_csv(path, index=False)
    result = evaluate(path)
    assert result['majority_class'] == 'Not_Canceled'
    assert result['mean_2017_adr'] == 110
    assert result['constant_mean_adr_mae'] == 90
    assert result['classification_accuracy'] == 0
