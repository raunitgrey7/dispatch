# Multi-stage build: resolve and install the locked environment with uv, then copy
# only the virtual environment and the source into a slim runtime image that runs
# as an unprivileged user. Torch comes from the CPU wheel index (see pyproject).
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.13-slim AS runtime
RUN groupadd --system dispatch && useradd --system --gid dispatch --create-home dispatch
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --chown=dispatch:dispatch checkpoints ./checkpoints
COPY --chown=dispatch:dispatch src/dispatch/api/static ./static
ENV PATH="/app/.venv/bin:$PATH" \
    DISPATCH_CHECKPOINT=/app/checkpoints/ppo_baseline.pt \
    PYTHONUNBUFFERED=1
USER dispatch
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]
CMD ["uvicorn", "dispatch.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
