FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    RPLAT_HOME=/data RPLAT_LOGIN=fake RPLAT_ALLOW_FAKE_LOGIN=1
# RPLAT_LOGIN=fake with RPLAT_ALLOW_FAKE_LOGIN=1 is temporary, until the real login adapter lands (A13).
# It covers the login slot only. Meta stays SQLite and blob stays a local folder, neither a fake.

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev && mkdir -p /data

EXPOSE 8000
CMD ["sh", "-c", "exec rplat serve --host 0.0.0.0 --port ${PORT:-8000}"]
