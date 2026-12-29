import pytest
from fastapi.testclient import TestClient

from tagger.serve import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict(client):
    r = client.post("/predict", json={"title": "Object detection in images", "description": "YOLO"})
    assert r.status_code == 200
    assert r.json()["tag"] == "computer-vision"


@pytest.mark.parametrize("body", [{}, {"title": ""}, {"title": "x" * 301}])
def test_bad_input_is_rejected(client, body):
    assert client.post("/predict", json=body).status_code == 422
