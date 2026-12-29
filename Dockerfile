FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.170.1 joblib==1.6.0 pandas==3.0.5 scikit-learn==1.9.1 uvicorn==0.54.0
COPY tagger tagger
COPY models/tagger.joblib models/
EXPOSE 8000
CMD ["uvicorn", "tagger.serve:app", "--host", "0.0.0.0", "--port", "8000"]
