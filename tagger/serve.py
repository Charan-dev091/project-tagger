"""API.   Run: uvicorn tagger.serve:app   then open http://localhost:8000/docs"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from tagger.predict import get_model, predict

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    get_model()   # fail at start-up, not on the first request
    yield


app = FastAPI(title="Project tagger", lifespan=lifespan)


class Project(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_tag(project: Project):
    result = predict(project.title, project.description)
    # Watching these over time shows when the model starts struggling
    log.info("tag=%s confidence=%s review=%s", result["tag"], result["confidence"], result["needs_review"])
    return result
