import json
import os
import re
import time
from collections import defaultdict, deque

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "model", "spam_model.joblib")
METRICS_PATH = os.path.join(BASE, "model", "metrics.json")

MIN_LEN = 3
MAX_LEN = 5000
RATE_LIMIT = 30          # max requests ...
RATE_WINDOW = 60         # ... per this many seconds, per IP

app = FastAPI(title="SpamShield", version="1.1.0",
              description="ML-powered spam detection API")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError("Model not found. Run: python train.py")
model = joblib.load(MODEL_PATH)

hits = defaultdict(deque)   # ip -> timestamps of recent requests


# ---------- Validation ----------
class Message(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def clean_and_check(cls, v: str) -> str:
        v = re.sub(r"\s+", " ", v).strip()          # collapse spaces/newlines
        if not v:
            raise ValueError("Message cannot be empty.")
        if len(v) < MIN_LEN:
            raise ValueError(f"Message is too short (minimum {MIN_LEN} characters).")
        if len(v) > MAX_LEN:
            raise ValueError(f"Message is too long (maximum {MAX_LEN} characters).")
        if not re.search(r"[A-Za-z\u0900-\u097F]", v):
            raise ValueError("Message must contain some text, not only numbers or symbols.")
        return v


class Prediction(BaseModel):
    label: str
    is_spam: bool
    confidence: float


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Return one clean, human-readable error instead of FastAPI's long default."""
    err = exc.errors()[0]
    loc = err.get("loc", [])
    if err["type"] == "missing":
        msg = "Field 'text' is required."
    elif err["type"] in ("string_type", "model_attributes_type", "json_invalid"):
        msg = "Send JSON like {\"text\": \"your message\"}; 'text' must be a string."
    else:
        msg = err["msg"].replace("Value error, ", "")
    return JSONResponse(status_code=422, content={"detail": msg, "field": loc[-1] if loc else None})


def check_rate_limit(ip: str):
    now = time.time()
    q = hits[ip]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return False
    q.append(now)
    return True


# ---------- Routes ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    if not os.path.exists(METRICS_PATH):
        return JSONResponse(status_code=404, content={"detail": "Metrics not available. Run train.py."})
    with open(METRICS_PATH) as f:
        return json.load(f)


@app.post("/predict", response_model=Prediction)
def predict(msg: Message, request: Request):
    ip = request.client.host if request.client else "unknown"
    if not check_rate_limit(ip):
        return JSONResponse(status_code=429,
                            content={"detail": f"Too many requests. Limit is {RATE_LIMIT} per minute."})
    spam_prob = float(model.predict_proba([msg.text])[0][1])
    is_spam = spam_prob >= 0.5
    return Prediction(
        label="Spam" if is_spam else "Not Spam",
        is_spam=is_spam,
        confidence=round(spam_prob if is_spam else 1 - spam_prob, 4),
    )


app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


@app.get("/")
def home():
    return FileResponse(os.path.join(BASE, "static", "index.html"))
