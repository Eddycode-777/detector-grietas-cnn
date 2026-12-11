FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Construir desde la raíz del proyecto:
# docker build -f despliegue/cloudrun/Dockerfile -t api-grietas .
COPY api/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 300 -r requirements.txt

COPY api/app.py ./app.py
COPY api/modelo ./modelo

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]

