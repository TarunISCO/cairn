FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
# Stateless image: all connectors installed, no database / index / model runs in this container.
RUN pip install ".[connectors,mcp]" && useradd -m -u 1000 cairn

USER cairn
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/livez')"
# API: `cairn serve` (default). Background ingestion: `cairn worker`. Schema upgrades: `cairn migrate`.
CMD ["cairn", "serve", "--host", "0.0.0.0", "--port", "8000"]
