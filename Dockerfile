FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    RPLAT_HOME=/data RPLAT_LOGIN=fake RPLAT_ALLOW_FAKE_LOGIN=1
# RPLAT_LOGIN=fake with RPLAT_ALLOW_FAKE_LOGIN=1 is temporary, until the real login adapter lands (A13).
# It covers the login slot only. Meta stays SQLite and blob stays a local folder, neither a fake.

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev \
 && useradd --system --uid 10001 --no-create-home rplat \
 && mkdir -p /data && chown rplat /data
USER rplat

EXPOSE 8000
CMD ["sh", "-c", "exec rplat serve --host 0.0.0.0 --port ${PORT:-8000}"]
