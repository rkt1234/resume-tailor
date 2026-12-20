# syntax=docker/dockerfile:1

# ---- 1. Python dependencies (uv) -------------------------------------------
FROM python:3.12-slim AS deps
COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
ARG INSTALL_DEV=false
RUN if [ "$INSTALL_DEV" = "true" ]; then uv sync --frozen --no-install-project; \
    else uv sync --frozen --no-install-project --no-dev; fi

# ---- 2. Tectonic (single static binary) -----------------------------------
FROM debian:bookworm-slim AS tectonic
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG TECTONIC_VERSION=0.17.0
ARG TARGETARCH
# Static musl builds exist for both amd64 and arm64 (no glibc arm64 build is published).
RUN case "$TARGETARCH" in \
        arm64) triple=aarch64-unknown-linux-musl ;; \
        *)     triple=x86_64-unknown-linux-musl ;; \
    esac \
    && curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/t.tgz \
        "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40${TECTONIC_VERSION}/tectonic-${TECTONIC_VERSION}-${triple}.tar.gz" \
    && tar -xzf /tmp/t.tgz -C /usr/local/bin tectonic && rm /tmp/t.tgz

# ---- 3. Runtime ------------------------------------------------------------
FROM python:3.12-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates fontconfig poppler-utils \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
COPY --from=deps /opt/venv /opt/venv
COPY --from=tectonic /usr/local/bin/tectonic /usr/local/bin/tectonic
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY --chown=app:app . .
RUN mkdir -p /app/artifacts && chown app:app /app /app/artifacts
USER app
# Warm Tectonic's package cache with the real template, so runtime compiles need no network
# and stay well inside the 30 s compile timeout.
RUN mkdir -p /tmp/warm && python -c "import json; \
from app.agent.schemas import MasterResume; \
from app.render.latex import document_from_master, render_tex; \
r = MasterResume.model_validate(json.load(open('data/sample_resume.json'))); \
open('/tmp/warm/resume.tex', 'w').write(render_tex(document_from_master(r)))" \
    && tectonic -X compile --untrusted /tmp/warm/resume.tex --outdir /tmp/warm \
    && rm -rf /tmp/warm
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
