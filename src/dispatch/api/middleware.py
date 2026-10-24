"""Cross-cutting concerns: request ids, structured JSON logs, Prometheus metrics, API-key auth.

Each request gets an id (taken from ``X-Request-ID`` when the caller sends one),
which is echoed in the response and stamped on every log line emitted while
the request runs. Metrics use a registry per application instance so that
tests can build many apps in one process without duplicate-metric errors.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import Request, Response
from prometheus_client import CollectorRegistry, Counter, Histogram
from starlette.responses import JSONResponse

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

PUBLIC_PATHS = ("/health", "/metrics")


class JsonFormatter(logging.Formatter):
    """One JSON object per log line with the current request id."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class StderrHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is at emit time, so test capture and redirects work."""

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        pass


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Route the ``dispatch`` logger to stderr as JSON lines (idempotent)."""
    logger = logging.getLogger("dispatch")
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = StderrHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


class Metrics:
    """Prometheus collectors bound to one registry."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "dispatch_http_requests_total",
            "HTTP requests by method, route and status.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "dispatch_http_request_seconds",
            "HTTP request latency in seconds by route.",
            ["route"],
            registry=self.registry,
            buckets=(0.005, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
        )
        self.episodes = Counter(
            "dispatch_episodes_total",
            "Simulated episodes by scenario and policy.",
            ["scenario", "policy"],
            registry=self.registry,
        )


def route_template(request: Request) -> str:
    """The route pattern (``/api/episodes/{episode_id}``) rather than the raw path, to bound label cardinality."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path if isinstance(path, str) else "unmatched"


def install_middleware(app: Any, metrics: Metrics, api_key: str | None, logger: logging.Logger) -> None:
    """Attach the request-id, auth, metrics and access-log middleware to ``app``."""

    @app.middleware("http")
    async def _observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            if api_key and request.url.path.startswith("/api") and request.headers.get("x-api-key") != api_key:
                response: Response = JSONResponse({"detail": "invalid or missing API key"}, status_code=401)
            else:
                response = await call_next(request)
        finally:
            request_id_var.reset(token)
        elapsed = time.perf_counter() - started
        route = route_template(request)
        metrics.requests.labels(request.method, route, str(response.status_code)).inc()
        metrics.latency.labels(route).observe(elapsed)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request",
            extra={
                "extra_fields": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round(elapsed * 1000.0, 2),
                }
            },
        )
        return response
