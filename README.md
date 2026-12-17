# 🛡️ SpamShield: ML Spam Detection Service
Live link : https://spamshield-r54b.onrender.com/

Paste an SMS or email, get **Spam / Not Spam** with a confidence score.
Built with scikit-learn, FastAPI, Docker and GitHub Actions CI/CD.

**Model:** TF-IDF (1-2 grams) + Logistic Regression, trained on the SMS Spam Collection (5,572 messages)
**Results:** see `model/metrics.json` after training (about 97-98% accuracy on a held-out 20% test set)

## Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py                 # trains and saves model/spam_model.joblib
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 (web UI) or http://127.0.0.1:8000/docs (API docs).

## Run tests

```bash
pytest -v
```

## Run with Docker

```bash
docker build -t spamshield .
docker run -p 8000:8000 spamshield
```

## API

`POST /predict`
```json
{ "text": "WINNER!! You won a prize. Call now!" }
```
Response:
```json
{ "label": "Spam", "is_spam": true, "confidence": 0.98 }
```

## Validation

| Layer | Checks |
|---|---|
| API (Pydantic) | required field, must be a string, 3-5000 chars, not empty/whitespace, must contain letters, extra spaces cleaned |
| API errors | clean `{"detail": "..."}` messages with HTTP 422 |
| Rate limiting | 30 requests/minute per IP, returns HTTP 429 |
| Web UI | live character counter, same rules checked before sending, friendly error messages |
| Training data | file exists, no empty rows or duplicates, only `ham`/`spam` labels, both classes present |

Other endpoints: `GET /health`, `GET /metrics`

## Deploy (free, ~5 minutes) on Render

1. Push this folder to a GitHub repo
2. Go to render.com, New, Web Service, connect the repo
3. Environment: **Docker** (it auto-detects the Dockerfile)
4. Deploy, then put the live URL in your resume and README

## Project structure

```
spamshield/
  app/main.py        FastAPI backend
  static/index.html  Web UI
  train.py           Model training script
  data/sms.tsv       Dataset
  tests/             API tests (pytest)
  Dockerfile
  .github/workflows/ci.yml   CI pipeline
```

## Future improvements
- Email dataset support, plus a user feedback button to retrain
- Rate limiting and API keys
- Show top spam keywords that triggered the verdict
