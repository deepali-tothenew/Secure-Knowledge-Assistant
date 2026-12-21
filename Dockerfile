# syntax=docker/dockerfile:1

# Secure Knowledge Assistant: one image for both entry points.
#   REST API (default):  uvicorn app.main:app           (port 8000)
#   MCP stdio server:    python -m app.mcp_server       (see docker-compose.yml)
#
# Nothing secret is built in. OPENAI_API_KEY, API_KEYS, REVOKED_API_KEYS, OPENAI_CHAT_MODEL
# and MCP_API_KEY are read from the environment when the container starts.

# ---- build stage: install the pinned requirements into a virtualenv ----------------
FROM python:3.12-slim-bookworm AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install -r /tmp/requirements.txt

# ---- runtime stage ------------------------------------------------------------------
FROM python:3.12-slim-bookworm

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Unprivileged user. The application locates sample_docs/ and storage/ relative to its own
# package, so the layout below is /opt/ska/{app,sample_docs,storage}.
RUN useradd --system --uid 10001 --user-group --create-home --shell /usr/sbin/nologin app
WORKDIR /opt/ska

COPY --from=build /opt/venv /opt/venv
COPY app/ ./app/
COPY sample_docs/ ./sample_docs/

# The ChromaDB index lives in /opt/ska/storage. Create it owned by the app user so a named
# volume mounted there is initialised writable by that user. Code and documents stay
# root-owned and read-only to the application.
RUN mkdir -p storage/chroma && chown -R app:app storage

USER app
EXPOSE 8000

# Only meaningful for the REST API. For the MCP stdio server run with --no-healthcheck
# (docker-compose.yml already does).
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
