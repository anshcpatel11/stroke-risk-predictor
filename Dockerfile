FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so Docker can cache this layer when only
# code (not requirements-api.txt) changes.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy only what the API actually needs at runtime.
COPY api.py .
COPY model/stroke_pipeline.pkl model/stroke_pipeline.pkl

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
