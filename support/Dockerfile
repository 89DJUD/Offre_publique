FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara poppler-utils \
    && rm -rf /var/lib/apt/lists/*
COPY support/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 1000 atelier \
    && mkdir -p /home/atelier/cache && chown atelier:atelier /home/atelier/cache
COPY support/*.py ./support/
COPY *.py config.yaml ./
ENV PYTHONPATH=/app HF_HOME=/home/atelier/cache PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_THREAD_LIMIT=1 HF_HUB_VERBOSITY=error
USER atelier
CMD ["uvicorn", "support.api:app", "--host", "0.0.0.0", "--port", "8000"]
