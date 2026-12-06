# Serves the scoring API from the committed artifacts (no raw data in the image).
FROM python:3.13-slim
WORKDIR /app
# xgboost needs the OpenMP runtime, which slim images leave out
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY src src
COPY api api
COPY artifacts artifacts
RUN pip install --no-cache-dir -e . --no-deps
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
