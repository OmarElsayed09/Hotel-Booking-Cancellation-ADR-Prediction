import asyncio
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

import api


class Classifier:
    def predict_proba(self, frame):
        return np.tile([0.75, 0.25], (len(frame), 1))


class Regressor:
    def predict(self, frame):
        return np.full(len(frame), 100.0)


def test_same_day_prediction_reports_zero_nights():
    state = {'classifier': Classifier(), 'regressor': Regressor(), 'threshold': 0.5}
    with patch.dict(api.app_state, state):
        result = api.predict_single(api.BookingInput(no_of_weekend_nights=0, no_of_week_nights=0))
    assert result.total_stay_nights == 0
    assert result.projected_total_revenue == 0


def test_batch_read_is_bounded():
    class File:
        async def read(self, size):
            assert size == api.MAX_UPLOAD_BYTES + 1
            return b'x' * size

    with patch.dict(api.app_state, {'classifier': Classifier(), 'regressor': Regressor()}):
        try:
            asyncio.run(api.predict_batch(File()))
        except HTTPException as exc:
            assert exc.status_code == 400
        else:
            raise AssertionError('Oversized upload was accepted')


def test_http_prediction_with_models_and_preflight_isolation():
    from fastapi.testclient import TestClient
    with patch.dict(api.app_state, {'classifier': Classifier(), 'regressor': Regressor(), 'threshold': 0.5}):
        client = TestClient(api.app)  # No lifespan: never loads the real model files.
        response = client.post('/api/predict', json={})
        assert response.status_code == 200
        assert response.json()['cancellation_probability'] == 0.25
        assert response.json()['predicted_adr'] == 100
        denied = client.options('/api/predict', headers={'Origin': 'https://untrusted.example', 'Access-Control-Request-Method': 'POST'})
        assert denied.status_code == 400
        assert 'access-control-allow-origin' not in denied.headers
