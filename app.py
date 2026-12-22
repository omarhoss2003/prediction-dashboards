"""The Flask app: a JSON API for training and predictions, plus the dashboard page."""

import json
import uuid
from collections import OrderedDict
from threading import Lock

from flask import Flask, Response, abort, jsonify, render_template, request
from plotly.offline import get_plotlyjs
from werkzeug.exceptions import HTTPException

import ml

MAX_KEPT = 10  # uploads and trained models are held in memory; the oldest go first
MAX_POINTS = 2000


class Store:
    """A small in-memory store that forgets its oldest entries."""

    def __init__(self, limit):
        self.items, self.limit, self.lock = OrderedDict(), limit, Lock()

    def add(self, item):
        key = uuid.uuid4().hex
        with self.lock:
            self.items[key] = item
            while len(self.items) > self.limit:
                self.items.popitem(last=False)
        return key

    def get(self, key):
        with self.lock:
            return self.items.get(key)


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
    built_in = ml.built_in_datasets()
    uploads, models = Store(MAX_KEPT), Store(MAX_KEPT)

    def find_dataset(key):
        item = built_in.get(key) or uploads.get(key)
        if item is None:
            abort(404, "That dataset is no longer available. Upload it again.")
        return item

    def summary(key, item):
        return {"id": key, "title": item["title"], "target": item["target"], **ml.describe(item["frame"])}

    def body():
        data = request.get_json()
        if not isinstance(data, dict):
            abort(400, "Send a JSON object.")
        return data

    @app.errorhandler(ml.DataError)
    def data_error(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(HTTPException)
    def http_error(error):
        message = "The file is larger than 5 MB." if error.code == 413 else error.description
        return jsonify(error=message), error.code

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/plotly.js")
    def plotly_js():
        return Response(get_plotlyjs(), mimetype="text/javascript",
                        headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/datasets")
    def list_datasets():
        return jsonify([{"id": key, "title": item["title"]} for key, item in built_in.items()])

    @app.post("/api/datasets")
    def upload():
        file = request.files.get("file")
        if file is None or not file.filename:
            raise ml.DataError("Choose a CSV file first.")
        frame = ml.read_csv(file.stream)
        item = {"title": file.filename, "frame": frame, "target": frame.columns[-1]}
        return jsonify(summary(uploads.add(item), item)), 201

    @app.get("/api/datasets/<key>")
    def dataset(key):
        return jsonify(summary(key, find_dataset(key)))

    @app.get("/api/datasets/<key>/values")
    def values(key):
        """Raw values of the requested columns, for the charts."""
        frame = find_dataset(key)["frame"]
        names = list(dict.fromkeys(request.args.getlist("column")))
        if not names or any(name not in frame.columns for name in names):
            raise ml.DataError("Choose a column from this dataset.")
        part = frame[names]
        if len(part) > MAX_POINTS:
            part = part.sample(MAX_POINTS, random_state=0)
        columns = json.loads(part.to_json(orient="split", index=False))["data"]
        return jsonify(rows=columns, shown=len(part), total=len(frame))

    @app.post("/api/train")
    def train():
        data = body()
        frame = find_dataset(str(data.get("dataset")))["frame"]
        pipeline, result = ml.train(frame, data.get("target"), data.get("model"))
        return jsonify(id=models.add((pipeline, result)), **result)

    @app.post("/api/predict")
    def predict():
        data = body()
        found = models.get(str(data.get("model")))
        if found is None:
            abort(404, "That model is no longer available. Train it again.")
        return jsonify(ml.predict(*found, data.get("inputs", {})))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000)
