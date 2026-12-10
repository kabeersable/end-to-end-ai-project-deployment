from __future__ import annotations

import logging
import math
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from engine import InferenceEngine, ModelInputError, ModelNotReadyError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("capstone_api")

UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Churn Predictor — Inference UI</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --danger: #f87171;
      --ok: #34d399;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 2rem 1rem; }
    .container { max-width: 680px; margin: 0 auto; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.5rem;
      margin-bottom: 1.25rem;
    }
    h1 { margin: 0 0 0.4rem; font-size: 1.4rem; }
    p.sub { margin: 0 0 1rem; color: var(--muted); font-size: 0.92rem; }
    .status-bar { display: flex; gap: 0.75rem; flex-wrap: wrap; align-items: center; }
    .badge {
      padding: 0.3rem 0.7rem;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      background: #0f172a;
      border: 1px solid var(--border);
    }
    .badge.ok { color: var(--ok); border-color: rgba(52, 211, 153, 0.4); }
    .badge.err { color: var(--danger); border-color: rgba(248, 113, 113, 0.4); }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: 1rem 0; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 0.35rem; }
    input {
      width: 100%;
      padding: 0.65rem 0.75rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      font-size: 1rem;
    }
    .actions { display: flex; gap: 0.75rem; flex-wrap: wrap; margin-top: 0.75rem; }
    button {
      padding: 0.65rem 1.1rem;
      border: none;
      border-radius: 8px;
      font-weight: 600;
      cursor: pointer;
      background: var(--accent);
      color: #0f172a;
    }
    button.secondary {
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text);
    }
    .result {
      margin-top: 1rem;
      padding: 1rem;
      border-radius: 8px;
      background: #0f172a;
      border: 1px solid var(--border);
    }
    .metric { font-size: 1.25rem; font-weight: 700; margin-bottom: 0.35rem; }
    pre {
      margin: 0.75rem 0 0;
      padding: 0.75rem;
      background: #020617;
      border-radius: 8px;
      overflow-x: auto;
      font-size: 0.82rem;
      color: #cbd5e1;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Customer Churn Predictor</h1>
      <p class="sub">Real-time inference UI backed by FastAPI + JsonLinearChurnModel</p>
      <div class="status-bar">
        <span id="healthBadge" class="badge">Checking /ready...</span>
        <span id="versionBadge" class="badge">Model: —</span>
      </div>
    </div>

    <div class="card">
      <form id="predictForm">
        <div class="grid">
          <div>
            <label for="tenure">Tenure (months, 0–120)</label>
            <input id="tenure" type="number" step="any" min="0" max="120" value="6" required />
          </div>
          <div>
            <label for="charges">Monthly Charges (USD, 0–500)</label>
            <input id="charges" type="number" step="any" min="0" max="500" value="185.0" required />
          </div>
        </div>
        <div class="actions">
          <button type="submit">Predict Churn</button>
          <button type="button" class="secondary" id="sampleLow">Low Risk Sample</button>
          <button type="button" class="secondary" id="sampleHigh">High Risk Sample</button>
          <button type="button" class="secondary" id="testInvalid">Test 422 Guardrail</button>
        </div>
      </form>

      <div class="result" id="resultBox">
        <div class="metric" id="headline">Submit values to run prediction</div>
        <div id="subline" style="color: var(--muted); font-size: 0.9rem;"></div>
        <pre id="rawJson">{}</pre>
      </div>
    </div>
  </div>

  <script>
    async function checkReady() {
      const hb = document.getElementById("healthBadge");
      const vb = document.getElementById("versionBadge");
      try {
        const res = await fetch("/ready");
        const data = await res.json();
        if (res.ok && data.ready) {
          hb.textContent = "Status: READY";
          hb.className = "badge ok";
          vb.textContent = `Model: ${data.model_name} v${data.model_version}`;
        } else {
          hb.textContent = "Status: NOT READY";
          hb.className = "badge err";
        }
      } catch (e) {
        hb.textContent = "Status: UNREACHABLE";
        hb.className = "badge err";
      }
    }

    async function sendPayload(payload) {
      const headline = document.getElementById("headline");
      const subline = document.getElementById("subline");
      const rawJson = document.getElementById("rawJson");
      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        rawJson.textContent = JSON.stringify(data, null, 2);
        if (res.ok && data.predictions && data.predictions.length > 0) {
          const p = data.predictions[0];
          const pct = (p.churn_probability * 100).toFixed(2);
          const label = p.prediction === 1 ? "High Churn Risk (1)" : "Retained / Low Risk (0)";
          headline.textContent = `${label} — ${pct}% probability`;
          headline.style.color = p.prediction === 1 ? "var(--danger)" : "var(--ok)";
          subline.textContent = `Request ID: ${data.request_id}`;
        } else {
          headline.textContent = `Rejected (HTTP ${res.status}): ${data.error || "error"}`;
          headline.style.color = "var(--danger)";
          subline.textContent = `Request ID: ${data.request_id || "unknown"}`;
        }
      } catch (err) {
        headline.textContent = "Network error calling /predict";
        headline.style.color = "var(--danger)";
        rawJson.textContent = String(err);
      }
    }

    document.getElementById("predictForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const tenure = Number(document.getElementById("tenure").value);
      const charges = Number(document.getElementById("charges").value);
      sendPayload({ records: [{ tenure_months: tenure, monthly_charges_usd: charges }] });
    });

    document.getElementById("sampleLow").addEventListener("click", () => {
      document.getElementById("tenure").value = 60;
      document.getElementById("charges").value = 45.0;
      sendPayload({ records: [{ tenure_months: 60, monthly_charges_usd: 45.0 }] });
    });

    document.getElementById("sampleHigh").addEventListener("click", () => {
      document.getElementById("tenure").value = 3;
      document.getElementById("charges").value = 240.0;
      sendPayload({ records: [{ tenure_months: 3, monthly_charges_usd: 240.0 }] });
    });

    document.getElementById("testInvalid").addEventListener("click", () => {
      sendPayload({ records: [{ tenure_months: 150, monthly_charges_usd: 185.0 }] });
    });

    checkReady();
  </script>
</body>
</html>
"""


def _clean_non_finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _clean_non_finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_non_finite(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clean_non_finite(v) for v in value)
    return value


class RecordInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tenure_months: int | float = Field(..., ge=0, le=120)
    monthly_charges_usd: int | float = Field(..., ge=0, le=500)

    @field_validator("tenure_months", "monthly_charges_usd")
    @classmethod
    def must_be_finite_number(cls, v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("Value must be a number")
        fval = float(v)
        if not math.isfinite(fval):
            raise ValueError("Value must be finite")
        return fval


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    records: list[RecordInput] = Field(..., min_length=1, max_length=100)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = InferenceEngine()
    try:
        engine.load()
        logger.info(
            "event=startup status=ready model_name=%s model_version=%s",
            engine.model_name,
            engine.model_version,
        )
    except ModelNotReadyError as exc:
        logger.error("event=startup status=not_ready reason=%s", str(exc))
    app.state.engine = engine
    yield


app = FastAPI(title="Student deployment capstone", version="1.0.0", lifespan=lifespan)
app.state.engine = InferenceEngine()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _get_max_bytes(app_instance: FastAPI) -> int:
    eng: InferenceEngine | None = getattr(app_instance.state, "engine", None)
    return eng.max_body_bytes if eng else 65536


@app.middleware("http")
async def guard_and_log(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    max_bytes = _get_max_bytes(request.app)

    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                elapsed = round((time.perf_counter() - start) * 1000, 2)
                logger.warning(
                    "event=request request_id=%s method=%s path=%s status=413 latency_ms=%s reason=content_length_exceeded",
                    request_id,
                    request.method,
                    request.url.path,
                    elapsed,
                )
                return JSONResponse(
                    status_code=413,
                    content={"request_id": request_id, "error": "payload_too_large"},
                )
        except ValueError:
            pass

    body = await request.body()
    if len(body) > max_bytes:
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        logger.warning(
            "event=request request_id=%s method=%s path=%s status=413 latency_ms=%s reason=body_size_exceeded",
            request_id,
            request.method,
            request.url.path,
            elapsed,
        )
        return JSONResponse(
            status_code=413,
            content={"request_id": request_id, "error": "payload_too_large"},
        )

    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "event=request request_id=%s method=%s path=%s status=%s latency_ms=%s",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )
    return response


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.warning(
        "event=validation_error request_id=%s path=%s errors=%s",
        request_id,
        request.url.path,
        len(exc.errors()),
    )
    return JSONResponse(
        status_code=422,
        content={
            "request_id": request_id,
            "error": "validation_error",
            "detail": _clean_non_finite(exc.errors()),
        },
    )


@app.exception_handler(ModelInputError)
async def handle_model_input_error(request: Request, exc: ModelInputError):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.warning(
        "event=model_input_error request_id=%s path=%s reason=%s",
        request_id,
        request.url.path,
        str(exc),
    )
    return JSONResponse(
        status_code=400,
        content={
            "request_id": request_id,
            "error": "invalid_input",
            "message": str(exc),
        },
    )


@app.exception_handler(ModelNotReadyError)
async def handle_model_not_ready(request: Request, exc: ModelNotReadyError):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(
        "event=model_not_ready request_id=%s path=%s reason=%s",
        request_id,
        request.url.path,
        str(exc),
    )
    return JSONResponse(
        status_code=503,
        content={
            "request_id": request_id,
            "error": "service_unavailable",
            "message": "Model is not ready",
        },
    )


@app.get("/", response_class=HTMLResponse)
def ui_index():
    return HTMLResponse(content=UI_HTML)


@app.get("/health")
def health(request: Request):
    eng: InferenceEngine | None = getattr(request.app.state, "engine", None)
    return {
        "status": "ok",
        "ready": bool(eng and eng.ready),
        "model_version": eng.model_version if eng else "unknown",
    }


@app.get("/ready")
def ready(request: Request):
    eng: InferenceEngine | None = getattr(request.app.state, "engine", None)
    if not eng or not eng.ready:
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "ready": False,
                "model_version": eng.model_version if eng else "unknown",
                "request_id": request_id,
            },
        )
    return {
        "status": "ready",
        "ready": True,
        "model_name": eng.model_name,
        "model_version": eng.model_version,
    }


@app.post("/predict")
def predict_endpoint(payload: PredictRequest, request: Request):
    eng: InferenceEngine | None = getattr(request.app.state, "engine", None)
    if not eng:
        raise ModelNotReadyError("Engine not initialized")
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    records = [r.model_dump() for r in payload.records]
    preds = eng.predict_records(records)
    return {
        "request_id": request_id,
        "model_name": eng.model_name,
        "model_version": eng.model_version,
        "predictions": preds,
    }
