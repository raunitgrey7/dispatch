"""FastAPI application factory.

``create_app`` wires the service, middleware and routes; ``app`` is the
module-level instance uvicorn serves. Settings come from the environment:
``APP_API_KEY`` turns on API-key authentication for ``/api/*`` routes.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from dispatch import __version__
from dispatch.api.middleware import Metrics, configure_logging, install_middleware
from dispatch.api.schemas import (
    CompareRequest,
    CompareResponse,
    EpisodeRequest,
    EpisodeResponse,
    HealthResponse,
    PolicyInfo,
    ScenarioInfo,
    WhatIfRequest,
    WhatIfResponse,
)
from dispatch.api.service import DispatchService, UnknownNameError
from dispatch.config import build_scenarios
from dispatch.policies import POLICY_NAMES, available_policies
from dispatch.policies.registry import POLICY_DESCRIPTIONS, ortools_available, ppo_available
from dispatch.sim.world import InvalidPlanError

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(api_key: str | None = None, service: DispatchService | None = None) -> FastAPI:
    """Build an application; tests pass their own ``api_key`` and service."""
    logger = configure_logging(logging.INFO)
    metrics = Metrics()
    svc = service or DispatchService()
    app = FastAPI(title="dispatch", version=__version__, docs_url="/docs", redoc_url=None)
    install_middleware(app, metrics, api_key, logger)
    _register_routes(app, svc, metrics, api_key)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _register_routes(app: FastAPI, svc: DispatchService, metrics: Metrics, api_key: str | None) -> None:
    _register_meta_routes(app, api_key, metrics)
    _register_episode_routes(app, svc, metrics)
    _register_analysis_routes(app, svc, metrics)


def _register_meta_routes(app: FastAPI, api_key: str | None, metrics: Metrics) -> None:
    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            policies=available_policies(),
            ortools=ortools_available(),
            ppo_checkpoint=ppo_available(),
            auth_required=api_key is not None,
        )

    @app.get("/metrics")
    def prometheus() -> PlainTextResponse:
        return PlainTextResponse(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/scenarios", response_model=list[ScenarioInfo])
    def scenarios() -> list[ScenarioInfo]:
        return [
            ScenarioInfo(
                name=cfg.name,
                description=cfg.description,
                n_vehicles=cfg.n_vehicles,
                capacity=cfg.capacity,
                expected_orders=cfg.expected_orders,
                depots=len(cfg.depots),
                speed_kmh=cfg.speed_kmh,
            )
            for cfg in build_scenarios().values()
        ]

    @app.get("/api/policies", response_model=list[PolicyInfo])
    def policies() -> list[PolicyInfo]:
        available = set(available_policies())
        return [PolicyInfo(name=n, description=POLICY_DESCRIPTIONS[n], available=n in available) for n in POLICY_NAMES]


def _register_episode_routes(app: FastAPI, svc: DispatchService, metrics: Metrics) -> None:
    @app.post("/api/episodes", response_model=EpisodeResponse)
    def run_episode(req: EpisodeRequest) -> EpisodeResponse:
        try:
            episode_id, result = svc.run(req.scenario, req.policy, req.seed, req.overrides)
        except UnknownNameError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except InvalidPlanError as exc:
            raise HTTPException(status_code=500, detail=f"policy produced an invalid plan: {exc}") from exc
        metrics.episodes.labels(req.scenario, req.policy).inc()
        return EpisodeResponse(
            episode_id=episode_id,
            scenario=result.scenario,
            policy=result.policy,
            seed=result.seed,
            metrics=result.metrics.as_dict(),
            n_decisions=result.n_decisions,
            decision_ms_mean=result.decision_ms_mean,
            wall_seconds=result.wall_seconds,
            digest=result.digest,
        )

    @app.get("/api/episodes/{episode_id}")
    def get_episode(episode_id: str) -> dict:
        item = svc.store.get(episode_id)
        if item is None:
            raise HTTPException(status_code=404, detail="unknown episode id")
        return item["result"]

    @app.get("/api/episodes/{episode_id}/replay")
    def get_replay(episode_id: str) -> dict:
        item = svc.store.get(episode_id)
        if item is None:
            raise HTTPException(status_code=404, detail="unknown episode id")
        return item["replay"]


def _register_analysis_routes(app: FastAPI, svc: DispatchService, metrics: Metrics) -> None:
    @app.post("/api/compare", response_model=CompareResponse)
    def compare(req: CompareRequest) -> CompareResponse:
        seeds = list(range(req.first_seed, req.first_seed + req.seeds))
        try:
            out = svc.compare(req.scenario, req.policy_a, req.policy_b, seeds, req.overrides)
        except UnknownNameError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        for name in (req.policy_a, req.policy_b):
            metrics.episodes.labels(req.scenario, name).inc(len(seeds))
        return CompareResponse(
            scenario=req.scenario,
            policy_a=req.policy_a,
            policy_b=req.policy_b,
            seeds=seeds,
            paired=out["paired"],
            per_seed=out["per_seed"],
        )

    @app.post("/api/whatif", response_model=WhatIfResponse)
    def what_if(req: WhatIfRequest) -> WhatIfResponse:
        seeds = list(range(req.first_seed, req.first_seed + req.seeds))
        try:
            out = svc.what_if(req.policy, req.scenarios, seeds)
        except UnknownNameError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        for name in req.scenarios:
            metrics.episodes.labels(name, req.policy).inc(len(seeds))
        return WhatIfResponse(policy=req.policy, seeds=seeds, scenarios=out)


app = create_app(api_key=os.environ.get("APP_API_KEY") or None)
