# Maintenance Graph RAG: one image for the API (default) and the Streamlit app.
#   docker build -t maintenance-graph-rag .
#   docker run -p 8000:8000 -e API_KEYS="tech-secret-1:technician" maintenance-graph-rag
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000

WORKDIR /app
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/state && chown app:app /app/state   # tickets, audit log, traces (a volume in compose)

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app:app config.yaml app.py ./
COPY --chown=app:app src/ src/
COPY --chown=app:app data/ data/
COPY --chown=app:app eval/ eval/
COPY --chown=app:app web/ web/

USER app
# Machine data: built from the real AI4I CSV if data/ai4i2020.csv was in the build folder
# (python data/sensor_data.py --download), otherwise generated from the dataset's failure rules.
RUN python data/sensor_data.py

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)"

# Behind a hosting proxy (Render) set FORWARDED_ALLOW_IPS='*' so rate limits see the visitor's address.
ENV FORWARDED_ALLOW_IPS=127.0.0.1
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips \"${FORWARDED_ALLOW_IPS}\""]
