# Building Energy Load Prediction

Predicts the **heating load** and **cooling load** of a building from its design,
and serves the predictions through a FastAPI service running in Docker.

Built as the capstone project for [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Problem

Heating and cooling loads drive a building's energy use. Estimating them from design features helps assess energy efficiency before a building is built. This project trains a model that predicts both loads at once.

## Dataset

[Energy Efficiency dataset](https://archive.ics.uci.edu/dataset/242/energy+efficiency)
(Tsanas & Xifara, 2012).

The data consists of 768 simulated buildings built from 12 base shapes, with 8 input features and 2 targets.

| Column | Feature |
|---|---|
| X1 | relative_compactness |
| X2 | surface_area |
| X3 | wall_area |
| X4 | roof_area |
| X5 | overall_height |
| X6 | orientation |
| X7 | glazing_area |
| X8 | glazing_area_distribution |
| Y1 | heating_load (target) |
| Y2 | cooling_load (target) |

## Approach

1. **EDA** (`notebooks/EDA.ipynb`)
2. **Model optimisation** (`notebooks/model_optimisation.ipynb`): Six model families tuned with Optuna, searching hyperparameters and feature subsets together, compared by 5-fold CV RMSE on an 80% training split.
3. **Final evaluation**: The best model scored once on the 20% held-out test set.
4. **Training script** (`train.py`): Refits the chosen model on all rows and saves it.
5. **Serving** (`predict.py`): FastAPI service, packaged with Docker.

## Results

| Model | CV RMSE |
|---|---|
| XGBoost | ≈ 1.12 |
| Random Forest | ≈ 1.29 |
| Linear Regression | ≈ 3.05 |
| Ridge / Lasso | ≈ 3.2 |
| LinearSVR | ≈ 3.3 |

Final XGBoost model on the test set:

| | Heating | Cooling | Average |
|---|---|---|---|
| RMSE | 0.47 | 1.48 | 0.98 |
| R² | 0.998 | 0.971 | 0.985 |

The selected model uses three features: `surface_area`, `overall_height` and `glazing_area`.

**Limitations:** The data is synthetic and has only 12 building shapes, which appear in both the training and test sets. The scores show performance on new configurations of familiar shapes, not on unseen building designs or real buildings.

## Project structure

```
├── data/              # dataset and download script (load.py)
├── notebooks/         # EDA and model optimisation
├── models/            # saved parameters and trained model
├── deployment/        # screenshots of deployed example 
├── train.py           # trains and saves the final model
├── predict.py         # FastAPI service
├── Dockerfile
├── pyproject.toml     # dependencies
└── uv.lock            # locked versions
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd <repo-folder>
uv sync
```

## Get the data

```bash
uv run python data/load.py
```

This downloads the dataset with `kagglehub` into `data/`. CSV is committed for accessibility. 

## Train the model

```bash
uv run python train.py
```

This reads the tuned settings from `models/XGB_params.joblib` and writes `models/model.joblib`. To re-run the search, open `notebooks/model_optimisation.ipynb`.

## Run the API

Locally:

```bash
uv run uvicorn predict:app --reload
```

With Docker:

```bash
docker build -t energy-prediction-api .
docker run -p 8000:8000 energy-prediction-api
```

Interactive docs: http://localhost:8000/docs

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"X2": 661.5, "X5": 7.0, "X7": 0.25}'
```

| Field | Meaning | Allowed values |
|---|---|---|
| `X2` | surface area | 514.5 to 808.5 |
| `X5` | overall height | 3.5 or 7.0 |
| `X7` | glazing area | 0 to 0.4 |

Response:

```json
{"heating_load": 36.40675735473633, "cooling_load": 36.95696258544922}
```

Invalid inputs return a 422 error describing the problem.

## Screenshots
See '/deployment' folder