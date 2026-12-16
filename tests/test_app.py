"""The tiny fixture checkpoints exercise serving only. They are not coursework results."""
import csv
import json
import os
import time
from pathlib import Path

import pytest
import torch

from app import create_app, select_model
from rees46_inference import GRU4Rec, SASRec


@pytest.fixture(scope="module", params=["GRU4Rec", "SASRec"])
def client(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("serving")
    chosen = request.param
    ids = list(range(100, 124))
    config = dict(embedding_dim=8, hidden_size=16, dropout=0.2)
    settings = dict(best={chosen: config}, max_len=5, sasrec_heads=2, sasrec_layers=1)
    for name, data in [("model_settings", settings), ("most_popular", ids),
                       ("item_vocabulary", {str(p): i + 1 for i, p in enumerate(ids)})]:
        (folder / f"{name}.json").write_text(json.dumps(data))
    with (folder / "products.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["product_id", "category_code"])
        writer.writerows((p, "electronics.audio") for p in ids)
    with (folder / "validation_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Validation Recall@20", "Status"])
        for name in ("GRU4Rec", "SASRec"):
            writer.writerow([name, int(name == chosen), "Measured"])
    torch.manual_seed(42)
    args = (len(ids), 8, 16, 0.2)
    model = GRU4Rec(*args) if chosen == "GRU4Rec" else SASRec(*args, 5, 2, 1)
    torch.save(model.state_dict(), folder / f"{chosen}.pt")
    return create_app(folder).test_client(), chosen


def post(client, session):
    response = client.post("/recommend", json={"session": session})
    assert response.status_code == 200
    return response.get_json()


def test_ranking(client):
    http, name = client
    result = post(http, [101, 102])
    ids = [row["product_id"] for row in result["recommendations"]]
    assert result["source"] == name
    assert len(set(ids)) == len(ids) == 10
    assert not {101, 102}.intersection(ids)
    assert all(row["category"] and row["image_path"] for row in result["recommendations"])


@pytest.mark.parametrize("session,start", [([], 100), (["unknown"], 100), ([100, "unknown"], 101)])
def test_fallback(client, session, start):
    result = post(client[0], session)
    assert result["source"] == "Most-popular baseline"
    assert [r["product_id"] for r in result["recommendations"]] == list(range(start, start + 10))


def test_repeatable(client):
    assert post(client[0], [100, 104]) == post(client[0], [100, 104])


def test_cpu_request(client):
    post(client[0], [102])  # Warm up the model outside the timed request.
    start = time.perf_counter()
    post(client[0], [102])
    assert time.perf_counter() - start < 5


def test_page_and_invalid_input(client):
    assert client[0].get("/").status_code == 200
    assert client[0].post("/recommend", json={"session": "100"}).status_code == 400


@pytest.mark.skipif(not os.getenv("REES46_RUN_DIR"), reason="Set REES46_RUN_DIR to test trained weights")
def test_trained_run():
    folder = Path(os.environ["REES46_RUN_DIR"])
    http = create_app(folder).test_client()
    with (folder / "validation_results.csv").open(encoding="utf-8-sig") as file:
        winner = select_model(list(csv.DictReader(file)))
    first = next(iter(json.loads((folder / "item_vocabulary.json").read_text())))
    expected = post(http, [first])
    start = time.perf_counter()
    result = post(http, [first])
    assert time.perf_counter() - start < 5
    assert result == expected and result["source"] == winner
    assert len(result["recommendations"]) == 10
