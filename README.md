# REES46 Flask recommender

The app loads one trained neural model on CPU per server process. It reads the revised notebook's validation_results.csv and selects the measured neural row with the highest Validation Recall@20. A tie selects GRU4Rec. Missing weights for the winner cause startup to fail. The page displays the measured table and chosen model under **Validation results and model selection**.

## Validation results

All rows use 20,261 eligible validation targets. GRU4Rec is the only neural model with a measured score. Its selected checkpoint is epoch 1, with embedding and hidden widths of 64, dropout 0.1 and no item2vec pretraining. The shared search budget was 60 minutes with a 12-epoch cap per trial.

| Model | Validation Recall@20 | Status |
| --- | ---: | --- |
| Most-popular baseline | 0.05503183455900498 | Measured |
| GRU4Rec | 0.40269483243670107 | Measured |
| SASRec | — | No fully validated epoch |

## Files

```text
app.py                       Flask routes and startup model selection
rees46_inference.py          Notebook architectures and CPU scoring
product_images.py            Stable category image lookup
report.py                    Read the measured table and report the winner
requirements.txt
templates/index.html         Clickable product catalogue and session
tests/test_app.py            Endpoint, inference and latency tests
static/images/placeholder.svg
static/images/<category>/pexels-<photo-id>.jpg   optional
static/images/credits.json                      optional
model_artifacts/             Bundled exports from the selected Drive run:
  validation_results.csv, model_settings.json, item_vocabulary.json
  most_popular.json, products.csv, GRU4Rec.pt
```

## Windows PowerShell

Extract the ZIP. Open PowerShell inside the folder containing app.py. Use Python 3.11. The run files are included in model_artifacts.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:REES46_RUN_DIR = (Resolve-Path .\model_artifacts).Path
.\.venv\Scripts\python report.py --readme
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m flask --app app run
```

Open http://127.0.0.1:5000 and click a browse card. Clicking a recommendation adds another view to the same browser session. Clear session restores the popularity ranking.

## Colab

Select a CPU runtime. Upload flask_rees46_trained.zip into /content using the Files sidebar. Run this cell.

```python
import os
!unzip -oq /content/flask_rees46_trained.zip -d /content/flask_rees46
%cd /content/flask_rees46
os.environ["REES46_RUN_DIR"] = "/content/flask_rees46/model_artifacts"
%pip install -q -r requirements.txt
!python report.py --readme
!python -m pytest -q
```

In a second cell, start the server once and open its Colab preview.

```python
from app import create_app
from google.colab import output
from threading import Thread
from werkzeug.serving import make_server

server = make_server("127.0.0.1", 5000, create_app())
Thread(target=server.serve_forever, daemon=True).start()
output.serve_kernel_port_as_iframe(5000, height=800)
```

## API and limitations

POST /recommend with JSON such as `{"session":[123,456]}` (use actual IDs). The response gives the serving source and up to ten ranked objects containing product_id, category, image_path and optional credit. Empty sessions and sessions containing any unknown ID use the exported popularity ranking. Both paths exclude all known products already viewed. Fewer than ten items are returned if fewer than ten remain eligible.

The model was developed on anonymous October 2019 REES46 view sessions with chronological validation and repeat-target exclusion. Recall@20 measures the notebook's validation task. The UI displays ten items. The bounded search and early stopping limit training. The measured report includes the selected epoch and configured epoch cap from the run. Validation performance does not establish performance on other stores, periods, or live users.

Category-level stock photos illustrate the product category. They do not depict verified individual products or affect model scores. For electronics.audio, save five to eight manually downloaded Pexels JPEGs in static/images/electronics/ with names matching pexels-*.jpg. Use static/images/credits.json keyed by relative path, for example `{"electronics/pexels-123.jpg":{"photographer":"Actual name","source_url":"Actual Pexels photo page URL"}}`. Missing photos use the placeholder. Keep files fixed for stable assignments.

Tests use tiny fixture models to exercise both architectures. Setting REES46_RUN_DIR also enables the real-checkpoint test. Five seconds is a warm single-request acceptance threshold, not a measured deployment latency.
