"""Shared fixtures: the tiny world, a finished greedy episode, API clients."""

from __future__ import annotations

import warnings

import pytest
from hypothesis import HealthCheck, settings

from dispatch.config import ScenarioConfig, tiny
from dispatch.policies.greedy import GreedyPolicy
from dispatch.sim.world import DispatchWorld

warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")

settings.register_profile("ci", deadline=None, suppress_health_check=[HealthCheck.too_slow], max_examples=40)
settings.load_profile("ci")

TEST_SEED = 1000


@pytest.fixture(scope="session")
def tiny_cfg() -> ScenarioConfig:
    return tiny()


@pytest.fixture
def world(tiny_cfg: ScenarioConfig) -> DispatchWorld:
    """A fresh tiny world advanced to its first decision."""
    w = DispatchWorld(tiny_cfg)
    w.reset(TEST_SEED)
    return w


def play_greedy(cfg: ScenarioConfig, seed: int = TEST_SEED) -> DispatchWorld:
    """Run the greedy policy to the end of an episode and return the world."""
    w = DispatchWorld(cfg)
    policy = GreedyPolicy()
    order = w.reset(seed)
    while order is not None:
        order = w.act(policy.decide(w, order))
    return w


@pytest.fixture
def finished(tiny_cfg: ScenarioConfig) -> DispatchWorld:
    return play_greedy(tiny_cfg)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from dispatch.api.app import create_app

    with TestClient(create_app()) as c:
        yield c


@pytest.fixture(scope="session")
def auth_client():
    from fastapi.testclient import TestClient

    from dispatch.api.app import create_app

    with TestClient(create_app(api_key="secret-key")) as c:
        yield c
