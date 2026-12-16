"""Start with python -m flask --app app run."""
import csv
import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from product_images import image_for
from rees46_inference import Recommender

ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def select_model(rows):
    scores = {}
    for row in rows:
        name = row["Model"]
        if name in ("GRU4Rec", "SASRec") and row["Status"] == "Measured":
            score = float(row["Validation Recall@20"])
            if not 0 <= score <= 1 or name in scores:
                raise ValueError(f"Invalid or duplicate validation score for {name}")
            scores[name] = score
    if not scores:
        raise ValueError("No measured neural model in validation_results.csv")
    # Use GRU4Rec for an exact tie.
    return max(scores, key=lambda name: (scores[name], name == "GRU4Rec"))


def create_app(folder=None):
    app = Flask(__name__)
    folder = Path(folder or os.environ.get("REES46_RUN_DIR", ROOT / "model_artifacts"))
    rows = read_rows(folder / "validation_results.csv")
    winner = select_model(rows)
    model = Recommender(folder, winner)
    products = {row["product_id"]: row["category_code"] for row in read_rows(folder / "products.csv")}
    if set(products) != set(model.vocab):
        raise ValueError("Product catalogue and model vocabulary differ. Use one run folder.")
    popular = json.loads((folder / "most_popular.json").read_text())
    if len(popular) != len(products) or {str(p) for p in popular} != set(products):
        raise ValueError("Expected a full popularity ranking from the same run.")
    credit_file = ROOT / "static/images/credits.json"
    credits = json.loads(credit_file.read_text(encoding="utf-8-sig")) if credit_file.exists() else {}

    def card(pid):
        category = products[str(pid)]
        path = image_for(pid, category)
        return dict(product_id=int(pid), category=category or None, image_path=path,
                    credit=credits.get(path.removeprefix("/static/images/")))

    @app.get("/")
    def index():
        return render_template("index.html", winner=winner, rows=rows,
                               catalogue=[card(p) for p in popular[:20]])

    @app.post("/recommend")
    def recommend():
        body = request.get_json(silent=True)
        session = body.get("session") if isinstance(body, dict) else body
        if not isinstance(session, list) or any(type(p) not in (int, str) for p in session):
            return jsonify(error="Expected a session list of integer or string product IDs."), 400
        known = {str(p) for p in session if str(p) in model.vocab}
        if not session or any(str(p) not in known for p in session):
            source = "Most-popular baseline"
            ranking = []
            for p in popular:
                if str(p) not in known:
                    ranking.append(p)
                    if len(ranking) == 10:
                        break
        else:
            source = winner
            ranking = model.recommend(session)
        return jsonify(source=source, recommendations=[card(p) for p in ranking])

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
