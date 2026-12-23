FROM node:22-alpine AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
RUN addgroup --system jobguard && adduser --system --ingroup jobguard jobguard
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py stage1.py ./
COPY agent ./agent
COPY rag ./rag
COPY stage2 ./stage2
COPY data/guidelines ./data/guidelines
COPY models ./models
COPY --from=frontend /build/dist ./frontend/dist
RUN chown -R jobguard:jobguard /app
USER jobguard
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).read()"]
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
