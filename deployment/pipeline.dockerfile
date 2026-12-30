FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-group gpu --group cpu
COPY . .
RUN uv sync --frozen --no-group gpu --group cpu
ENTRYPOINT ["/opt/venv/bin/python", "scripts/run_all.py"]
