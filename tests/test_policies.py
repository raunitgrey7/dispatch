"""Policies: baselines, local search, OR-Tools, the PPO network and the registry."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dispatch.eval.runner import run_episode
from dispatch.policies import POLICY_NAMES, available_policies, make_policy
from dispatch.policies.greedy import GreedyPolicy, NearestPolicy
from dispatch.policies.local_search import LocalSearchPolicy, _precedence_ok
from dispatch.policies.ppo import DispatchNet, PPOPolicy, load_checkpoint, save_checkpoint
from dispatch.policies.registry import ortools_available
from dispatch.sim.features import N_GLOBAL_FEATURES, N_VEHICLE_FEATURES, VEHICLE_FEATURE_NAMES, greedy_choice
from dispatch.sim.plan import DELIVER, PICKUP, Stop
from dispatch.sim.world import Assign, DispatchWorld, Replan
from tests.conftest import TEST_SEED


def planned_cost(world: DispatchWorld, routes: dict[int, tuple[Stop, ...]]) -> float:
    return sum(world.ctx.evaluate(world.anchor(v), routes[v.id]).cost for v in world.vehicles)


def test_greedy_assigns_the_cheapest_vehicle(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    decision = GreedyPolicy().decide(world, order)
    assert isinstance(decision, Assign)
    assert decision.vehicle == greedy_choice(world.options(order))


def test_nearest_appends_to_the_closest_vehicle(world: DispatchWorld) -> None:
    order = world.pending
    assert order is not None
    decision = NearestPolicy().decide(world, order)
    assert isinstance(decision, Replan)
    chosen = [vid for vid, route in decision.routes.items() if route]
    assert len(chosen) == 1
    assert decision.routes[chosen[0]][-2:] == (Stop(PICKUP, order.id), Stop(DELIVER, order.id))
    world.act(decision)


def test_local_search_never_worsens_the_greedy_plan(tiny_cfg) -> None:
    w = DispatchWorld(tiny_cfg)
    policy = LocalSearchPolicy()
    order = w.reset(TEST_SEED)
    checked = 0
    while order is not None:
        options = w.options(order)
        chosen = greedy_choice(options)
        greedy_routes = {v.id: v.remainder for v in w.vehicles}
        greedy_routes[chosen] = options[chosen].route
        decision = policy.decide(w, order)
        assert isinstance(decision, Replan)
        assert planned_cost(w, decision.routes) <= planned_cost(w, greedy_routes) + 1e-9
        checked += 1
        order = w.act(decision)
    assert checked == len(w.orders) and w.done


def test_local_search_beats_greedy_on_the_test_seed(tiny_cfg) -> None:
    greedy, _ = run_episode(tiny_cfg, GreedyPolicy(), TEST_SEED)
    local, _ = run_episode(tiny_cfg, LocalSearchPolicy(), TEST_SEED)
    assert local.metrics.cost <= greedy.metrics.cost


def test_precedence_check() -> None:
    assert _precedence_ok([Stop(PICKUP, 1), Stop(DELIVER, 1)])
    assert not _precedence_ok([Stop(DELIVER, 1), Stop(PICKUP, 1)])
    assert _precedence_ok([Stop(DELIVER, 7)])


def test_registry_lists_core_policies_and_rejects_unknown() -> None:
    names = available_policies()
    assert names[:3] == ["nearest", "greedy", "local_search"]
    assert set(names) <= set(POLICY_NAMES)
    with pytest.raises(KeyError):
        make_policy("random_forest")
    for name in ("nearest", "greedy", "local_search"):
        assert make_policy(name).name == name


@pytest.mark.skipif(not ortools_available(), reason="ortools not installed")
def test_ortools_plans_are_accepted_and_deterministic(tiny_cfg) -> None:
    from dispatch.policies.ortools_vrp import ORToolsPolicy

    first, _ = run_episode(tiny_cfg, ORToolsPolicy(solution_limit=20), TEST_SEED)
    second, _ = run_episode(tiny_cfg, ORToolsPolicy(solution_limit=20), TEST_SEED)
    assert first.digest == second.digest
    assert first.metrics.n_delivered == first.metrics.n_orders


@pytest.mark.skipif(not ortools_available(), reason="ortools not installed")
def test_ortools_with_one_solution_reproduces_greedy(tiny_cfg) -> None:
    from dispatch.policies.ortools_vrp import ORToolsPolicy

    policy = ORToolsPolicy(solution_limit=1)
    ortools, _ = run_episode(tiny_cfg, policy, TEST_SEED)
    greedy, _ = run_episode(tiny_cfg, GreedyPolicy(), TEST_SEED)
    assert ortools.metrics.cost == pytest.approx(greedy.metrics.cost)
    assert policy.fallbacks == 0


def random_obs(n_vehicles: int, batch: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    obs = torch.rand(batch, n_vehicles * N_VEHICLE_FEATURES + N_GLOBAL_FEATURES, generator=gen)
    mask = torch.ones(batch, n_vehicles, dtype=torch.int8)
    return obs, mask


def test_network_shapes_and_masking() -> None:
    net = DispatchNet()
    obs, mask = random_obs(5)
    mask[:, 2] = 0
    logits, value = net(obs, mask)
    assert logits.shape == (4, 5) and value.shape == (4,)
    assert torch.all(logits[:, 2] < -1e8)


def test_fresh_network_reproduces_greedy_argmax() -> None:
    net = DispatchNet()
    obs, mask = random_obs(6, batch=16)
    rows, _ = net.split(obs)
    expected = torch.argmin(rows[..., VEHICLE_FEATURE_NAMES.index("delta_cost")], dim=-1)
    logits, _ = net(obs, mask)
    assert torch.equal(torch.argmax(logits, dim=-1), expected)


def test_network_is_permutation_equivariant() -> None:
    net = DispatchNet()
    torch.manual_seed(1)
    with torch.no_grad():
        net.score.weight.normal_()
    obs, mask = random_obs(4, batch=2)
    rows, glob = net.split(obs)
    perm = torch.tensor([2, 0, 3, 1])
    permuted = torch.cat([rows[:, perm].reshape(2, -1), glob], dim=-1)
    logits, value = net(obs, mask)
    logits_p, value_p = net(permuted, mask)
    assert torch.allclose(logits[:, perm], logits_p, atol=1e-6)
    assert torch.allclose(value, value_p, atol=1e-6)


def test_checkpoint_round_trip(tmp_path) -> None:
    net = DispatchNet(hidden=16)
    with torch.no_grad():
        net.score.weight.fill_(0.3)
    path = tmp_path / "net.pt"
    save_checkpoint(net, path, {"scenario": "tiny", "train_seed": 1})
    loaded, meta = load_checkpoint(path)
    assert meta["scenario"] == "tiny" and meta["train_seed"] == 1
    obs, mask = random_obs(3)
    assert torch.allclose(net(obs, mask)[0], loaded(obs, mask)[0])
    assert path.stat().st_size < 5 * 1024 * 1024


def test_ppo_policy_runs_and_is_deterministic(tiny_cfg) -> None:
    policy = PPOPolicy(net=DispatchNet(hidden=16))
    a, _ = run_episode(tiny_cfg, policy, TEST_SEED)
    b, _ = run_episode(tiny_cfg, policy, TEST_SEED)
    assert a.digest == b.digest
    assert a.metrics.n_delivered == a.metrics.n_orders


def test_fresh_ppo_policy_matches_greedy_trajectory(tiny_cfg) -> None:
    ppo, _ = run_episode(tiny_cfg, PPOPolicy(net=DispatchNet()), TEST_SEED)
    greedy, _ = run_episode(tiny_cfg, GreedyPolicy(), TEST_SEED)
    assert ppo.metrics.cost == pytest.approx(greedy.metrics.cost)


def test_missing_checkpoint_gives_clear_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="make train"):
        PPOPolicy(checkpoint=tmp_path / "missing.pt")


def test_act_batch_matches_decide(tiny_cfg) -> None:
    policy = PPOPolicy(net=DispatchNet())
    w = DispatchWorld(tiny_cfg)
    order = w.reset(TEST_SEED)
    assert order is not None
    from dispatch.sim.features import action_mask, observation

    options = w.options(order)
    direct = policy.act_batch(observation(w, order, options), action_mask(options))
    decision = policy.decide(w, order)
    assert isinstance(decision, Assign) and decision.vehicle == direct
    assert isinstance(np.int64(direct), np.integer)
