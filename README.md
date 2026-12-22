# Prediction dashboards

A small web app for exploring a dataset, training a model on it and getting predictions, all in the browser. Built with Flask, scikit-learn and Plotly.

![The dashboard](screenshot.jpg)

## Run it

```
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

## What it does

- **Explore.** Pick any one or two columns. The chart type follows from the data: histogram, scatter, box plot or heatmap.
- **Train.** Choose a column to predict and a model. The app works out whether that means sorting into classes or predicting a number, fills in missing values and encodes text columns.
- **Check.** Every score comes from rows the model never saw, and sits beside the score of simply guessing.
- **Predict.** Change the inputs and get an answer, with the chance of each class.

It includes three small real datasets that ship with scikit-learn, and you can upload your own CSV (up to 5 MB, at least 30 rows).

## The API

| Request | Purpose |
|---|---|
| `GET /api/datasets` | List the included datasets |
| `POST /api/datasets` | Upload a CSV as `file` |
| `GET /api/datasets/<id>` | Column types and missing values |
| `GET /api/datasets/<id>/values?column=…` | Values for a chart |
| `POST /api/train` | `{"dataset", "target", "model"}`, where model is `linear` or `forest` |
| `POST /api/predict` | `{"model", "inputs"}`, where model is the id from training |

| File | What it does |
|---|---|
| `ml.py` | Preprocessing, training and predictions |
| `app.py` | The Flask API |
| `static/`, `templates/` | The dashboard page |

## Limits

This is a demo meant to run on your own computer. There are no user accounts, and the latest ten uploads and ten models are held in memory until the app stops. Predictions on the medical datasets are illustrations, not medical advice.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

## Background

This is a new version of a university team project, rebuilt from scratch in 2026.
