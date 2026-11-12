# VERITAS – Explainable Deepfake Detection System

**Detect. Explain. Verify.**

## Backend

The FastAPI backend loads each configured EfficientNet-B0 checkpoint once during application startup. `model_a` uses `checkpoints/best_model.pt`; `model_b` uses `checkpoints/best_model_b.pt`. Their serialization keys, preprocessing, Grad-CAM target, and decision thresholds are defined separately in `configs/`. A missing checkpoint disables that model without removing the other model.

Endpoints:

- `GET /api/health` — backend status and loaded model IDs.
- `GET /api/model-info` — selectable model details and availability.
- `GET /api/evaluation` — saved validation/test JSON, training-history CSV, dataset inventories, and explainability experiment metadata.
- `GET /api/history` — paginated history with filename search, prediction/model filters, and newest/oldest sort.
- `GET /api/history/{id}` — full saved prediction record and current Grad-CAM availability.
- `DELETE /api/history/{id}` and `DELETE /api/history` — delete one record or clear all history.
- `POST /api/predict` — multipart `file` and optional `model_id` (`model_a` by default); returns the prediction, class probabilities, selected model, threshold, and explanation URL.

Model A keeps its `0.5` threshold. Model B uses the separately configured validation-calibrated threshold. Missing Model B evaluation reports remain unavailable in `/api/evaluation`; validation loss is not treated as an evaluation metric.

The `checkpoint` paths in the model configs can be overridden locally with `DEEPFAKE_CHECKPOINT` (Model A) and `DEEPFAKE_MODEL_B_CHECKPOINT` (Model B).

Prediction metadata is persisted in `results/prediction_history.sqlite3`. Uploaded originals are not stored separately, but generated Grad-CAM panels include the source image and are retained for the history detail view. Explanation paths use validated generated filenames; panels are deleted when their history record is deleted or history is cleared.

Install the declared packages into the project environment with:

```powershell
python -m pip install -r backend\requirements.txt
```

Start from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation. The frontend origin defaults to `http://localhost:3000`; set `DEEPFAKE_CORS_ORIGINS` to a comma-separated list to change it. Uploaded images are limited to 10 MiB and supported formats are JPEG, PNG, and WebP. Generated explanation panels are stored locally under `results/predictions/`.
