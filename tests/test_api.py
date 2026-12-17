import pytest
from fastapi.testclient import TestClient
from app import main
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_rate_limit():
    main.hits.clear()
    yield
    main.hits.clear()


def post(text):
    return client.post("/predict", json={"text": text})


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_spam_detected():
    r = post("WINNER!! You have won a £1000 prize. Call 09061701461 now to claim.")
    assert r.status_code == 200
    assert r.json()["is_spam"] is True
    assert 0.5 <= r.json()["confidence"] <= 1


def test_ham_detected():
    r = post("Hey, are we still meeting for lunch tomorrow?")
    assert r.status_code == 200
    assert r.json()["is_spam"] is False


# ---- validation ----
def test_empty_rejected():
    r = post("")
    assert r.status_code == 422
    assert "empty" in r.json()["detail"].lower()


def test_whitespace_only_rejected():
    assert post("     \n\t  ").status_code == 422


def test_too_short_rejected():
    r = post("hi")
    assert r.status_code == 422
    assert "short" in r.json()["detail"].lower()


def test_too_long_rejected():
    r = post("a" * 5001)
    assert r.status_code == 422
    assert "long" in r.json()["detail"].lower()


def test_only_numbers_or_symbols_rejected():
    assert post("12345 !!! 678").status_code == 422


def test_missing_field_rejected():
    r = client.post("/predict", json={})
    assert r.status_code == 422
    assert "required" in r.json()["detail"].lower()


def test_wrong_type_rejected():
    assert client.post("/predict", json={"text": 12345}).status_code == 422
    assert client.post("/predict", json={"text": ["a", "b"]}).status_code == 422


def test_invalid_json_rejected():
    r = client.post("/predict", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_extra_spaces_are_cleaned():
    assert post("   Free   entry   now!!   Call   today   ").status_code == 200


def test_rate_limit():
    for _ in range(main.RATE_LIMIT):
        assert post("Hello there, how are you?").status_code == 200
    assert post("Hello there, how are you?").status_code == 429
