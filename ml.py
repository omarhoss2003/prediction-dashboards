"""Datasets, preprocessing and models. Knows nothing about the web."""

import warnings

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MIN_ROWS = 30
MAX_CLASSES = 20

MODELS = {
    "linear": {
        "name": "Linear model",
        "classification": lambda: LogisticRegression(max_iter=2000),
        "regression": lambda: Ridge(),
    },
    "forest": {
        "name": "Random forest",
        "classification": lambda: RandomForestClassifier(n_estimators=150, random_state=0),
        "regression": lambda: RandomForestRegressor(n_estimators=150, random_state=0),
    },
}


class DataError(ValueError):
    """A problem with the data or request that the user can fix."""


def built_in_datasets():
    """Small real datasets that ship with scikit-learn."""
    found = {}
    for key, title, loader, target in [
        ("wine", "Wine cultivars", datasets.load_wine, "cultivar"),
        ("cancer", "Breast tumour diagnosis", datasets.load_breast_cancer, "diagnosis"),
        ("diabetes", "Diabetes progression", lambda **k: datasets.load_diabetes(scaled=False, **k), "progression"),
    ]:
        bunch = loader(as_frame=True)
        frame = bunch.frame.rename(columns={"target": target})
        if key != "diabetes":
            frame[target] = frame[target].map(lambda i, names=bunch.target_names: str(names[i]))
        found[key] = {"title": title, "frame": frame, "target": target}
    return found


def read_csv(stream):
    try:
        frame = pd.read_csv(stream)
    except (ValueError, UnicodeDecodeError) as error:
        raise DataError("That file could not be read as a CSV.") from error
    frame.columns = [str(name).strip() for name in frame.columns]
    if frame.columns.duplicated().any():
        raise DataError("Two columns have the same name.")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(axis="columns", how="all")
    if len(frame) < MIN_ROWS:
        raise DataError(f"The file needs at least {MIN_ROWS} rows.")
    if frame.shape[1] < 2:
        raise DataError("The file needs at least two columns with data.")
    return frame


def is_number(column):
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)


def task_for(column):
    """Numbers with many different values are regression; the rest are classes."""
    return "regression" if is_number(column) and column.nunique() > 10 else "classification"


def as_label(value):
    """Class name as text, so 1 and 1.0 are the same class."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def usable_features(frame, target):
    """Leave out text columns that are nearly unique per row, such as names or ids."""
    return [
        name for name in frame.columns
        if name != target
        and (is_number(frame[name]) or frame[name].nunique() <= max(20, len(frame) // 20))
    ]


def describe(frame):
    columns = []
    for name in frame.columns:
        column = frame[name]
        columns.append({
            "name": name,
            "kind": "number" if is_number(column) else "category",
            "missing": int(column.isna().sum()),
            "unique": int(column.nunique()),
            "task": task_for(column),
        })
    return {"rows": len(frame), "columns": columns}


def preprocessing(frame, features):
    numbers = [name for name in features if is_number(frame[name])]
    categories = [name for name in features if name not in numbers]
    return ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"),
        ), categories),
    ])


def prepare(frame, features):
    data = frame[features].copy()
    for name in features:
        if not is_number(data[name]):
            data[name] = data[name].map(as_label, na_action="ignore").astype(object)
            data[name] = data[name].where(data[name].notna(), np.nan)
    return data


def train(frame, target, model_key):
    if target not in frame.columns:
        raise DataError("Choose a column to predict.")
    if model_key not in MODELS:
        raise DataError("Choose a model.")
    frame = frame.dropna(subset=[target])
    features = usable_features(frame, target)
    if not features:
        raise DataError("There are no usable columns to learn from.")
    if len(frame) < MIN_ROWS:
        raise DataError(f"“{target}” has fewer than {MIN_ROWS} filled-in rows.")

    task = task_for(frame[target])
    y = frame[target]
    if task == "classification":
        y = y.map(as_label)
        counts = y.value_counts()
        if len(counts) < 2:
            raise DataError(f"“{target}” only has one value, so there is nothing to predict.")
        if len(counts) > MAX_CLASSES:
            raise DataError(f"“{target}” has {len(counts)} different values; the limit is {MAX_CLASSES}.")
        if counts.min() < 5:
            raise DataError(f"“{counts.idxmin()}” appears fewer than 5 times in “{target}”.")

    X = prepare(frame, features)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y if task == "classification" else None,
    )
    # A column can be filled only in the test rows; it teaches nothing, so drop it.
    features = [name for name in features if X_train[name].notna().any()]
    X_train, X_test = X_train[features], X_test[features]

    pipeline = make_pipeline(preprocessing(frame, features), MODELS[model_key][task]())
    dummy = DummyClassifier() if task == "classification" else DummyRegressor()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        guess = dummy.fit(X_train, y_train).predict(X_test)
        importance = permutation_importance(
            pipeline, X_test, y_test, n_repeats=3, random_state=0,
        ).importances_mean

    result = {"task": task, "model": MODELS[model_key]["name"], "target": target,
              "train_rows": len(X_train), "test_rows": len(X_test)}
    if task == "classification":
        labels = [str(c) for c in pipeline.classes_]
        result["metrics"] = [
            {"name": "Accuracy", "value": accuracy_score(y_test, predicted), "format": "percent"},
            {"name": "F1 score (macro)", "value": f1_score(y_test, predicted, average="macro"), "format": "number"},
            {"name": "Always guessing the commonest", "value": accuracy_score(y_test, guess), "format": "percent"},
        ]
        result["confusion"] = {"labels": labels, "matrix": confusion_matrix(y_test, predicted, labels=labels).tolist()}
    else:
        result["metrics"] = [
            {"name": "R²", "value": r2_score(y_test, predicted), "format": "number"},
            {"name": "Average error", "value": mean_absolute_error(y_test, predicted), "format": "number"},
            {"name": "Average error, always guessing the mean", "value": mean_absolute_error(y_test, guess), "format": "number"},
        ]
        result["scatter"] = {"actual": y_test.tolist(), "predicted": predicted.tolist()}
    result["metrics"] = [{**m, "value": float(m["value"])} for m in result["metrics"]]
    order = np.argsort(-importance)[:10]
    result["importance"] = [{"name": features[i], "value": float(importance[i])} for i in order]
    result["inputs"] = [input_field(X_train[name], name) for name in features]
    return pipeline, result


def input_field(column, name):
    if is_number(column):
        return {"name": name, "kind": "number", "default": float(column.median()),
                "min": float(column.min()), "max": float(column.max())}
    options = sorted(column.dropna().unique())
    return {"name": name, "kind": "category", "default": column.mode().iloc[0], "options": options}


def predict(pipeline, result, values):
    if not isinstance(values, dict):
        raise DataError("Send the inputs as a set of names and values.")
    row = {}
    for field in result["inputs"]:
        value = values.get(field["name"], field["default"])
        if field["kind"] == "number":
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = np.nan
            if not np.isfinite(value):
                raise DataError(f"“{field['name']}” must be a number.")
        elif value not in field["options"]:
            raise DataError(f"“{field['name']}” must be one of the listed options.")
        row[field["name"]] = [value]
    frame = pd.DataFrame(row)
    prediction = pipeline.predict(frame)[0]
    if result["task"] == "regression":
        return {"prediction": float(prediction)}
    chances = pipeline.predict_proba(frame)[0]
    return {
        "prediction": str(prediction),
        "chances": [{"label": str(c), "value": float(p)} for c, p in zip(pipeline.classes_, chances)],
    }
