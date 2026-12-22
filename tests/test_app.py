import io

import numpy as np
import pandas as pd
import pytest

import app as web


@pytest.fixture(scope="module")
def client():
    return web.create_app().test_client()


def upload(client, frame, name="my.csv"):
    file = (io.BytesIO(frame.to_csv(index=False).encode()), name)
    return client.post("/api/datasets", data={"file": file})


def metric(result, name):
    return next(m["value"] for m in result["metrics"] if m["name"] == name)


def messy_frame():
    rng = np.random.default_rng(0)
    size = rng.normal(50, 10, 200)
    town = rng.choice(["Cairo", "Giza"], 200)
    price = 3 * size + (town == "Cairo") * 40 + rng.normal(0, 2, 200)
    frame = pd.DataFrame({"size": size, "town": town, "name": [f"n{i}" for i in range(200)], "price": price})
    frame.loc[:9, "size"] = np.nan
    frame.loc[10:19, "town"] = np.nan
    return frame


def test_pages_load(client):
    assert client.get("/").status_code == 200
    assert client.get("/plotly.js").status_code == 200


@pytest.mark.parametrize("model", ["linear", "forest"])
@pytest.mark.parametrize("dataset, target", [("wine", "cultivar"), ("cancer", "diagnosis")])
def test_classification_beats_guessing_and_predicts(client, dataset, target, model):
    result = client.post("/api/train", json={"dataset": dataset, "target": target, "model": model}).json
    assert metric(result, "Accuracy") > 0.9 > metric(result, "Always guessing the commonest")
    assert sum(map(sum, result["confusion"]["matrix"])) == result["test_rows"]
    answer = client.post("/api/predict", json={"model": result["id"], "inputs": {}}).json
    assert answer["prediction"] in result["confusion"]["labels"]
    assert sum(c["value"] for c in answer["chances"]) == pytest.approx(1)


def test_regression_beats_guessing(client):
    result = client.post("/api/train", json={"dataset": "diabetes", "target": "progression", "model": "linear"}).json
    assert metric(result, "Average error") < metric(result, "Average error, always guessing the mean")


def test_uploaded_file_with_gaps_and_text(client):
    dataset = upload(client, messy_frame()).json
    result = client.post("/api/train", json={"dataset": dataset["id"], "target": "price", "model": "linear"}).json
    assert metric(result, "R²") > 0.8
    assert [field["name"] for field in result["inputs"]] == ["size", "town"]  # the name column is an id
    ask = lambda **inputs: client.post("/api/predict", json={"model": result["id"], "inputs": inputs})
    cairo, giza = (ask(size="50", town=town).json["prediction"] for town in ("Cairo", "Giza"))
    assert 30 < cairo - giza < 50
    assert ask(size="big").status_code == 400
    assert ask(size="nan").status_code == 400
    assert ask(town="Paris").status_code == 400


def test_numeric_and_boolean_classes(client):
    frame = pd.DataFrame({"a": range(60), "flag": [i >= 30 for i in range(60)], "grade": [float(i % 2) for i in range(60)]})
    key = upload(client, frame).json["id"]
    for target, labels in [("flag", ["False", "True"]), ("grade", ["0", "1"])]:
        result = client.post("/api/train", json={"dataset": key, "target": target, "model": "forest"}).json
        assert result["confusion"]["labels"] == labels


def test_chart_values(client):
    result = client.get("/api/datasets/wine/values?column=cultivar&column=alcohol").json
    assert result["shown"] == result["total"] == len(result["rows"]) == 178
    assert client.get("/api/datasets/wine/values?column=nope").status_code == 400


@pytest.mark.parametrize(
    "frame, message",
    [
        (pd.DataFrame({"a": range(5), "b": range(5)}), "at least 30 rows"),
        (pd.DataFrame({"a": range(50)}), "at least two columns"),
    ],
)
def test_unusable_uploads_are_explained(client, frame, message):
    response = upload(client, frame)
    assert response.status_code == 400 and message in response.json["error"]


def test_errors_are_json(client):
    file = (io.BytesIO(b"\x89PNG\xff\xfe\x00"), "x.csv")
    assert client.post("/api/datasets", data={"file": file}).status_code == 400
    assert client.post("/api/datasets", data={}).status_code == 400
    big = (io.BytesIO(b"a" * (6 * 1024 * 1024)), "big.csv")
    assert "5 MB" in client.post("/api/datasets", data={"file": big}).json["error"]
    assert client.post("/api/predict", json={"model": "gone"}).status_code == 404
    assert client.post("/api/train", json=[1]).status_code == 400
    one = pd.DataFrame({"a": range(40), "b": ["x"] * 40})
    key = upload(client, one).json["id"]
    response = client.post("/api/train", json={"dataset": key, "target": "b", "model": "forest"})
    assert "only has one value" in response.json["error"]
