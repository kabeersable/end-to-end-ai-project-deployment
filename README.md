# End-to-End AI Deployment Capstone

## Self-contained starter
No training dataset is required. model.json contains explicitly hand-authored toy logistic coefficients plus preprocessing means/scales. This is not a trained or validated churn model. Replace it with your own previously trained model and its exact preprocessing to complete the capstone.

## Run only when you choose
1. Create a virtual environment and install requirements.txt.
2. Run `python baseline.py` for offline inference checks (no server).
3. Start API yourself: `python -m uvicorn api:app --host 0.0.0.0 --port 8000`.
4. In another terminal: `python -m streamlit run ui.py`. It sends requests to http://localhost:8000/predict by default; change API_URL if needed.
5. Test valid/invalid payloads at /docs and check /health. Example curl: `curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"tenure_months":12,"monthly_charges_usd":70}'`.
6. Docker: `docker build -t student-api .` then `docker run --rm -p 8000:8000 student-api`. API only is in this image; Streamlit runs separately.

## Tasks and deliverables
Swap in a trusted trained artifact with matching feature order/preprocessing; test /predict success, missing keys, extra keys, strings, infinities and boundary values using FastAPI TestClient. Add input-size limits, logging without sensitive payloads, model version metadata, health/readiness, error handling and an automated test command. Submit source, dependency manifest, Dockerfile, model provenance, demo and deployment instructions. A public URL is the original capstone requirement; obtaining a hosting account and deploying is a student action, not bundled in a ZIP.

## Limits
This starter uses JSON to avoid untrusted pickle loading. If using joblib/pickle later, load only your own trusted artifacts. No secrets, cloud accounts or real customers are included. Cloud pricing/configuration is not supplied or guaranteed. Do not present toy scores as actual retention predictions.

## Setup and submission
Extract the ZIP. Python 3.10+ is sufficient for `python baseline.py`, which produces predictions and evaluation metrics locally. Starter code is intentionally a baseline: complete the modeling and analysis tasks yourself. Optional packages: `python -m pip install -r requirements.txt`. Submit runnable code/notebook, prediction CSV, validation/test metrics and a short error analysis. No cloud account, paid API or instructor files are needed.

All records are synthetic educational examples. The compact data supports baseline exercises, not production validation, claimed ROI or large-model training. Original data/code/text are released under CC0 1.0; dependencies retain their own licenses.
