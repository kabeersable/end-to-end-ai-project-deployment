# End-to-End AI Project Deployment (churn-predictor v1.0.0)

FastAPI churn prediction service using tenure_months and monthly_charges_usd, pure-NumPy inference (JsonLinearChurnModel), an embedded HTML UI at /, input/size guardrails (422 and 413), and a non-root Docker image (python:3.11-slim).

## Repository Structure

- api.py: FastAPI app serving GET /, GET /health, GET /ready, POST /predict, 422 validation errors, 413 payload size middleware, and request_id logs.
- engine.py: JsonLinearChurnModel and InferenceEngine with schema, type, finiteness, and feature-bound checks.
- model.json: Model metadata, feature list, min/max bounds, max_batch_size (100), and max_body_bytes (65536).
- model/churn_model.json: Serialized scaler mean, scaler scale, weights, intercept, and classification threshold.
- requirements-api.txt: Runtime dependencies (fastapi, pydantic, uvicorn, numpy).
- Dockerfile and .dockerignore: Builds non-root appuser image on port 8000 without training files or tests.
- tests/test_api.py: Pytest suite covering /health, /ready, valid /predict calls, 422 rejections, and 413 payload limits.
- verify_api.ps1: PowerShell script verifying /health, /ready, valid /predict, 422 rejections, and 413 rejection against a live server.
- training/: Offline training and export scripts (train_export.py, serialize_model.py, baseline.py, DATA_DICTIONARY.md, requirements.txt).

## Local Run and Tests

python training/train_export.py
python -m pytest -v
python -m uvicorn api:app --host 0.0.0.0 --port 8000

Open http://localhost:8000/ for the web UI or http://localhost:8000/docs for OpenAPI docs.

## Docker Build, Run, and Docker Hub

docker build -t churn-api:1.0.0 .
docker run -d --name churn-api -p 8000:8000 churn-api:1.0.0
docker logs churn-api

Published image: kabeersable/churn-api:1.0.0 and kabeersable/churn-api:latest.

## Endpoint Verification

.\verify_api.ps1 -BaseUrl "http://localhost:8000"

Example POST /predict payload:

{"records":[{"tenure_months":6,"monthly_charges_usd":185.0}]}

## Limitations

- Current weights in model/churn_model.json are generated for demonstration and verification; replace with production-trained weights and calibrated thresholds before real customer use.
- No secrets, credentials, or real customer records are included in this repository.