# Hotel Reservation Cancellation & ADR Prediction

An interactive Machine Learning system and modern web application suite that estimates cancellation risk and average daily room rate (ADR) from three harmonized hotel-booking datasets. It provides single-booking intelligence, batch CSV predictions, executive market charts, and time-aware model evaluation.

> **Important:** This is a historical-data prototype, not a validated revenue-management system. The three source datasets span 2015–2018 and represent different hotel populations and input schemas. Predictions are advisory; validate on recent, hotel-specific bookings before operational use.

## Results at a glance

| Historical diagnostic | Result |
| --- | ---: |
| Usable source rows | 160,482 |
| Cancellation classification F1 | 0.8017 |
| ADR regression MAE | $13.62 |
| ADR regression R² | 0.7035 |

These are recorded chronological evaluation metrics, not an independent evaluation of the currently bundled artifacts (which were later refitted on all available rows). See [dataset and evaluation](#dataset-and-evaluation) and the [separate temporal experiment](#lightweight-chronological-experiment) for limitations and baseline comparisons.

## Reviewer walkthrough

1. Start the FastAPI dashboard with `python run_dashboard.py`.
2. Run Single Booking with the default synthetic input to see cancellation probability and estimated daily rate. Open Model Governance for historical evaluation context.
3. Run `python evaluate_temporal.py` for a lightweight time-based experiment. It compares each model with a simple baseline on identical diagnostic rows.

**Engineering decision.** The dashboard uses separate predictors for cancellation and room rate. The rate model excludes the quoted price and its derived features because price is the regression target. The browser screenshot shows one successful inference with the bundled models.

## Features

- **GrandVista AI Dashboard**: FastAPI, Tailwind CSS, Lucide Icons, and Chart.js interface with English and Arabic (RTL) support.
- **Single Booking Intelligence**: Instant cancellation probability gauge, predicted ADR rate, projected stay value, and automated revenue-management strategy recommendations.
- **Batch CSV Studio**: Drag-and-drop processing for up to 10,000 bookings with risk distribution filters and spreadsheet-safe exports.
- **Executive Analytics**: Interactive charts showing market channel cancel rates, historical annual trends, lead-time risk curves, and room-type ADR benchmarks.
- **Model Governance & Audit**: Transparent chronological evaluation metrics, bootstrap intervals, and SHA-256 data integrity tracking.
- **Interactive OpenAPI Docs**: Complete Swagger UI available at `/docs`.

## Project layout

```text
.
├── api.py                            # FastAPI prototype backend service
├── run_dashboard.py                  # One-click dashboard server launcher
├── app.py                            # Streamlit prototype app
├── train_pipeline.py                 # Multi-source training and evaluation pipeline
├── requirements.txt
├── requirements-notebook.txt
├── data/
│   ├── Hotel Reservations.csv
│   ├── hotel_bookings.csv
│   ├── hotel_bookings1.csv
│   └── merged_hotel_reservations.csv
├── models/
│   ├── metrics_summary.json
│   └── eda_cache.json
├── static/
│   └── index.html                    # GrandVista AI modern luxury dashboard
├── src/
│   ├── prediction.py
│   ├── datasets.py
│   └── preprocessing.py
├── tests/
│   ├── test_prediction.py
│   └── test_api.py
├── Hotel_Booking_ML_Full_Project.ipynb
└── Hotel_ML_Project_Presentation.pdf
```

## Requirements and local setup

Use Python 3.11. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

### 1. Launch Modern Intelligence Dashboard (Recommended ⭐)
```powershell
python run_dashboard.py
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.
Interactive OpenAPI Swagger docs are available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 2. Launch Streamlit Prototype
```powershell
python -m streamlit run app.py
```

The notebook's plotting libraries are optional for the web application. Install `requirements-notebook.txt` to use the notebook in Jupyter or VS Code.

Only load model files from trusted sources; `joblib` artifacts can execute code when deserialized.

## Batch CSV predictions

Open **Batch Booking Analysis**, download the template, fill it in, and upload the CSV. Each row represents one prospective booking. The file must contain these columns:

```text
no_of_adults
no_of_children
no_of_weekend_nights
no_of_week_nights
type_of_meal_plan
required_car_parking_space
room_type_reserved
lead_time
arrival_year
arrival_month
arrival_date
market_segment_type
repeated_guest
no_of_previous_cancellations
no_of_previous_bookings_not_canceled
avg_price_per_room
no_of_special_requests
```

An optional `booking_status` column is preserved in the results but never passed to either model. Numeric inputs must be finite and non-negative; counts must be whole numbers, guest count must be at least one, and month/day must be within 1–12/1–31. Same-day bookings are supported. Uploads are limited to 10 MB, 10,000 rows, and 100 columns.

The output includes the input fields plus:

- `predicted_adr`: estimated average daily room rate.
- `cancellation_probability`: model probability between 0 and 1.
- `predicted_status`: cancellation classification at the validation-selected threshold.
- `cancellation_risk`: Low, Medium, or High, using probability cutoffs of 0.35 and 0.70.
- `projected_total_revenue`: estimated ADR multiplied by the number of stay nights.

## Dataset and evaluation

Training merges these three unique source files:

| Source | Rows | Arrival years | Schema |
|---|---:|---|---|
| `Hotel Reservations.csv` | 36,275 | 2017–2018 | 19 columns |
| `hotel_bookings.csv` | 5,000 | 2015–2017 | 32 columns |
| `hotel_bookings1.csv` | 119,390 | 2015–2017 | 32 columns |

The three sources contain **160,665 raw rows**. Training excludes **183** records with no guests or a negative ADR, leaving **160,482 usable bookings**. Source-level counts, exclusions, and SHA-256 fingerprints are recorded in `models/metrics_summary.json`.

The chronological split fits candidates on 2015–2016 and selects the classifier and its threshold to maximize F1 on 2017 `Hotel Reservations.csv` rows. It then scores the 2018 rows from that source as a diagnostic split.

The current diagnostic metrics are recorded in `models/metrics_summary.json`:
- **Cancellation Classifier**: Accuracy 86.12%, Precision 84.25%, Recall 76.46%, and F1 80.17%.
- **ADR Regressor**: MAE $13.62, RMSE $19.65, and R² 0.7035.

To retrain:

```powershell
python train_pipeline.py
```

## Automated Tests

The prediction and data-validation suite passed 21 tests in an audit environment using scikit-learn 1.3.2 and NumPy 1.24.3, including model-output validation and spreadsheet-safe CSV headers. Two additional offline API-function tests passed for same-day bookings and bounded upload reads. Those unit tests use model doubles. A separate local smoke run loaded both bundled model artifacts with the project’s installed scikit-learn 1.9.0 and tested one synthetic booking through the API and browser; it does not establish model accuracy.

Run focused unit and API tests from the project root:

```powershell
python -m unittest discover -s tests -v
# or test API endpoints directly:
python tests/test_api.py
```

### Reproducible constant baselines

`python evaluate_baselines.py` reads `Hotel Reservations.csv` without changing it. On the available data, after excluding missing/nonfinite values, bookings without guests and negative prices, it used 6,514 rows from 2017 to choose the majority class and mean ADR, then scored 29,761 rows from 2018. Always predicting `Not_Canceled` gave accuracy 0.6329 and cancellation F1 0.0000. Predicting the 2017 mean ADR ($90.03) gave 2018 MAE $27.77. This is a simple single-source diagnostic baseline, not a new model evaluation or independent holdout; it uses a different training population from the reported model pipeline. The baseline test confirms that the constants come only from 2017. The constant-baseline run does not reproduce the reported model evaluation.

The current offline checks include 25 Python tests, with model doubles for API prediction, plus `node tests/test_frontend_security.js` for escaping untrusted batch table values. Browser smoke testing checked the unavailable-model state separately; a later run loaded the actual models and predicted one synthetic booking. Browser CORS is limited to local app origins, but the API has no authentication. `HOTEL_MODELS_DIR` can point to a separate model directory for local testing. The frontend loads Tailwind, icons, fonts and charts from external CDNs, so its appearance and charts require those resources.

## Interface screenshot

The interface shows a synthetic booking scored by the bundled models. This single example does not establish accuracy.

![Hotel interface showing a synthetic booking prediction](screenshots/local-model-prediction.jpg)

Models are loaded using read-only joblib memory mapping. For an isolated artifact smoke check, run `python verify_model_artifact.py classifier` and `python verify_model_artifact.py regressor`; only deserialize files from trusted sources.


### Lightweight chronological experiment

Run `python evaluate_temporal.py` to fit two small gradient boosting models
on 2017 data and score 2018 rows from Hotel Reservations. Cancellation F1
was 0.6144 versus 0.0000 for the 2017 majority class on the same 29,761 rows.
ADR MAE was $26.60 versus $27.66 for the 2017 mean price on the same
18,837 completed bookings. The ADR improvement was modest. This diagnostic
uses newly fitted models, and the bundled models are unchanged. The 2018
data was previously inspected, so generalization needs a fresh test set.

Use `python train_pipeline.py --evaluation-only` to run the full candidate
evaluation without refitting production models or replacing existing files.
The bundled production models were refitted on all available rows, including
2018. A new assessment of those exact artifacts requires independent data.
The new flag and existing prediction tests were checked, and the full
candidate training run has not yet been reproduced with this flag.

## Review guide — Test whether booking history helps forecast later stays

Run `python evaluate_temporal.py` with Hotel Reservations.csv in data/.

The 2017 training split feeds two gradient boosting models. In 2018, cancellation F1 reached 0.614 versus 0 for the majority rule (29,761 bookings). Rate MAE was 26.60 versus 27.66 for the training mean (18,837 non-cancelled stays). These are diagnostic models, separate from the dashboard artifacts.

**Next experiment** — Reserve an unseen period and report error by season.

[Omar Elsayed](https://github.com/OmarElsayed09) · [Portfolio and contact](https://omar-elsayed-portfolio.vercel.app/#contact)

Check the license terms for the code, datasets and models separately before redistribution.
