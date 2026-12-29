# SteelCast — Steel Industry Energy Forecasting

SteelCast forecasts electricity usage for the next 15-minute interval from recent steel plant readings. It combines a tuned Random Forest model, a FastAPI service and a responsive HTML, CSS and JavaScript dashboard.

## Dashboard preview

![SteelCast dashboard preview](docs/dashboard.png)

## What the project does

- Loads and prepares timestamped steel industry readings with pandas.
- Builds time features and usage lags at 15, 30 and 45 minutes, 1 hour and 24 hours.
- Trains a Random Forest regressor and compares it with a persistence baseline.
- Uses a chronological train/test split and time series validation during hyperparameter selection.
- Serves the saved model through FastAPI and accepts CSV uploads from the dashboard.

## Dataset

The [Steel Industry Energy Consumption dataset](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption) from the UCI Machine Learning Repository contains 35,040 readings from 2018 at 15-minute intervals. The target is the next interval's `Usage_kWh`.

The input includes current electrical measurements, load type, calendar information and historical usage. The uploaded CSV should use the same columns and date format as `Steel_industry_data.csv`.

## Model results

The final chronological test period contains 6,989 readings.

| Metric | Persistence baseline | Tuned Random Forest |
|---|---:|---:|
| MAE | 5.48 kWh | 4.34 kWh |
| MSE | 152.70 kWh² | 84.59 kWh² |

The model reduced test MAE by approximately **20.8%** compared with predicting the next reading as equal to the current one.

The highest-usage quarter of the test period had an MAE of 10.05 kWh for the model and 13.10 kWh for the baseline. Peak usage remains harder to forecast.

Selected Random Forest settings

- `n_estimators=100`
- `max_depth=20`
- `min_samples_split=2`
- `min_samples_leaf=4`
- `random_state=42`

The settings were selected using GridSearchCV with TimeSeriesSplit on training data. The final test period was kept separate for evaluation.

## Project structure

```text
.
├── api.py                       # FastAPI application and prediction endpoint
├── a.py                         # Data preparation, final training and evaluation
├── frontend/
│   ├── index.html               # Dashboard markup
│   ├── style.css                # Dashboard styles
│   └── script.js                # CSV upload and forecast request
├── docs/
│   └── dashboard.png           # Dashboard preview
├── Steel_industry_data.csv     # Source dataset
├── steel_usage_model.joblib    # Saved model and feature names
├── pyproject.toml              # Python dependencies
└── uv.lock                     # Locked dependencies
```

## Run locally

Install Python 3.11 and [uv](https://docs.astral.sh/uv/). Open a terminal in the project directory and install the dependencies.

```powershell
uv sync
```

Start the API from the project directory.

```powershell
uv run uvicorn api:app --reload
```

Open [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui) in your browser. Select a CSV and click **Run forecast**. The dashboard displays the predicted usage and the next interval's timestamp.

The API needs at least 97 consecutive readings at 15-minute intervals to construct the 24-hour lag. You can try the included dataset. Keep the server terminal running while using the dashboard. Press `Ctrl+C` to stop it.

## API

Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | API status message |
| GET | `/ui` | Forecast dashboard |
| POST | `/predict` | Upload a CSV as the `file` form field and return the next forecast |

Example request on Windows

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@Steel_industry_data.csv"
```

The response includes `forecast_time` and `predicted_usage_kwh`.

## Training

The API loads `steel_usage_model.joblib` at startup. To rebuild the saved model using the selected settings, run

```powershell
uv run python a.py
```

This fits the model and overwrites the saved artifact. It does not rerun the full hyperparameter search.

## Limitations

- Results come from one dataset and one chronological test period. Performance may differ at another plant or in another year.
- The model uses current interval measurements, including load type and CO₂. A live deployment must confirm these values are available when forecasting.
- Lag features assume ordered, consecutive 15-minute readings. Check for gaps and duplicates before uploading new data.
- The API predicts one interval after the latest uploaded reading. The timestamp follows the CSV, even when the file contains historical data.
- Load only trusted joblib model files.

## Technology

Python · pandas · scikit-learn · FastAPI · Uvicorn · HTML · CSS · JavaScript

