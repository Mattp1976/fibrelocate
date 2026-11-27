# FibreLocate web app
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY fibrelocate fibrelocate
COPY app app
# Reference map and jobs live here: mount a persistent volume at /data.
# First start downloads OS open data and builds the national reference (about 10 minutes, ~1 GB).
ENV FL_DATA=/data PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
