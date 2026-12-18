FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --no-cache

# GitHub starts the container inside the checked-out repository: never import modules from there.
ENV PYTHONSAFEPATH=1
ENTRYPOINT ["/app/.venv/bin/ai-reviewer"]
