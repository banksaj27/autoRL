# PyBullet ships manylinux wheels for Linux + CPython 3.10–3.12.
# Use this if `pip install pybullet` tries to compile from source on your Mac.
# Build from repo root: docker build -f backend/Dockerfile .
FROM python:3.12-slim-bookworm

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend/ /app/backend/
COPY frontend/ /app/frontend/

WORKDIR /app/backend
ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
