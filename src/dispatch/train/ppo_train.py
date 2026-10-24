"""Proximal policy optimisation for the dispatcher.

The trainer collects a fixed number of whole episodes per update (the episode
is the natural unit here: the final reward carries the cost of finishing all
deliveries), computes generalised advantage estimates, and runs clipped PPO
epochs over shuffled minibatches. Training seeds, validation seeds and the
benchmark's evaluation seeds are disjoint ranges so that no model selection
touches the numbers that are reported.

Runs are deterministic: every episode is seeded on its own (so rollouts may
be collected by any number of worker processes without changing the result),
torch uses a fixed thread count and deterministic algorithms, and the update
shuffles come from a seeded generator. A wall-clock cap exists
only as a safety net for slower machines; the configured number of updates is
what defines the run, and the log records how many actually completed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical

from dispatch import __version__
from dispatch.config import get_scenario
from dispatch.policies.ppo import DispatchNet, default_checkpoint_path, save_checkpoint
from dispatch.sim.env import DispatchEnv

TRAIN_SEED_BASE = 100_000
VALIDATION_SEED_BASE = 5_000


@dataclass(slots=True)
class TrainConfig:
    """Hyper-parameters of one training run."""

    scenario: str = "baseline"
    seed: int = 7
    updates: int = 120
    episodes_per_update: int = 8
    epochs: int = 4
    minibatch: int = 256
    lr: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    prior_scale: float = 5.0
    learn_prior: bool = False
    max_minutes: float = 4.0
    threads: int = 1
    validation_episodes: int = 10
    workers: int = 1
    out: str = field(default_factory=lambda: str(default_checkpoint_path()))


@dataclass(slots=True)
class Rollout:
    """One batch of trajectories as tensors."""

    obs: Tensor
    masks: Tensor
    actions: Tensor
    log_probs: Tensor
    advantages: Tensor
    returns: Tensor
    episode_costs: list[float]
    episode_on_time: list[float]


def set_determinism(seed: int, threads: int) -> None:
    """Pin every source of randomness the trainer uses."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def gae(rewards: list[float], values: list[float], gamma: float, lam: float) -> tuple[list[float], list[float]]:
    """Generalised advantage estimation for one finished episode (terminal value is zero)."""
    advantages = [0.0] * len(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * last
        advantages[t] = last
    returns = [a + v for a, v in zip(advantages, values, strict=True)]
    return advantages, returns


@dataclass(slots=True)
class EpisodeData:
    """Arrays from one episode, produced by ``collect_episode`` (possibly in a worker)."""

    obs: np.ndarray
    masks: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    cost: float
    on_time: float


_WORKER_ENVS: dict[str, DispatchEnv] = {}
_WORKER_NETS: dict[tuple[int, int, int, bool], DispatchNet] = {}


def _worker_env(scenario: str) -> DispatchEnv:
    env = _WORKER_ENVS.get(scenario)
    if env is None:
        env = DispatchEnv(get_scenario(scenario))
        _WORKER_ENVS[scenario] = env
    return env


def _worker_net(arch: dict[str, Any], state: dict[str, Tensor]) -> DispatchNet:
    key = (arch["n_vehicle_features"], arch["n_global"], arch["hidden"], bool(arch["learn_prior"]))
    net = _WORKER_NETS.get(key)
    if net is None:
        net = DispatchNet(**arch)
        _WORKER_NETS[key] = net
    net.load_state_dict(state)
    net.eval()
    return net


def collect_episode(task: tuple[str, int, dict[str, Any], dict[str, Tensor], float, float]) -> EpisodeData:
    """Play one episode with the stochastic policy; seeded per episode so workers are interchangeable."""
    scenario, seed, arch, state, gamma, lam = task
    env = _worker_env(scenario)
    net = _worker_net(arch, state)
    torch.manual_seed(seed)
    obs, info = env.reset(seed=seed)
    obs_buf: list[np.ndarray] = []
    mask_buf: list[np.ndarray] = []
    act_buf: list[int] = []
    logp_buf: list[float] = []
    rewards: list[float] = []
    values: list[float] = []
    done = False
    while not done:
        mask = info["action_mask"]
        with torch.no_grad():
            logits, value = net(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
            dist = Categorical(logits=logits)
            action = dist.sample()
            logp = dist.log_prob(action)
        obs_buf.append(obs)
        mask_buf.append(mask)
        act_buf.append(int(action.item()))
        logp_buf.append(float(logp.item()))
        values.append(float(value.item()))
        obs, reward, terminated, truncated, info = env.step(int(action.item()))
        rewards.append(float(reward))
        done = terminated or truncated
    adv, ret = gae(rewards, values, gamma, lam)
    return EpisodeData(
        obs=np.stack(obs_buf),
        masks=np.stack(mask_buf),
        actions=np.array(act_buf, dtype=np.int64),
        log_probs=np.array(logp_buf, dtype=np.float32),
        advantages=np.array(adv, dtype=np.float32),
        returns=np.array(ret, dtype=np.float32),
        cost=float(info["metrics"]["cost"]),
        on_time=float(info["metrics"]["on_time_rate"]),
    )


def _init_worker(threads: int) -> None:
    torch.set_num_threads(threads)


def collect(net: DispatchNet, cfg: TrainConfig, first_seed: int, pool: Any | None) -> Rollout:
    """Play ``episodes_per_update`` episodes, in this process or across a worker pool."""
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    tasks = [
        (cfg.scenario, first_seed + ep, net.metadata(), state, cfg.gamma, cfg.gae_lambda)
        for ep in range(cfg.episodes_per_update)
    ]
    episodes = (
        list(pool.map(collect_episode, tasks, chunksize=1)) if pool is not None else [collect_episode(t) for t in tasks]
    )
    return Rollout(
        obs=torch.from_numpy(np.concatenate([e.obs for e in episodes])),
        masks=torch.from_numpy(np.concatenate([e.masks for e in episodes])),
        actions=torch.from_numpy(np.concatenate([e.actions for e in episodes])),
        log_probs=torch.from_numpy(np.concatenate([e.log_probs for e in episodes])),
        advantages=torch.from_numpy(np.concatenate([e.advantages for e in episodes])),
        returns=torch.from_numpy(np.concatenate([e.returns for e in episodes])),
        episode_costs=[e.cost for e in episodes],
        episode_on_time=[e.on_time for e in episodes],
    )


def ppo_update(
    net: DispatchNet, optimiser: torch.optim.Optimizer, batch: Rollout, cfg: TrainConfig, gen: torch.Generator
) -> dict[str, float]:
    """Clipped surrogate objective over several epochs of shuffled minibatches."""
    n = batch.actions.shape[0]
    adv = batch.advantages
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_fraction": 0.0}
    steps = 0
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, cfg.minibatch):
            idx = perm[start : start + cfg.minibatch]
            logits, values = net(batch.obs[idx], batch.masks[idx])
            dist = Categorical(logits=logits)
            logp = dist.log_prob(batch.actions[idx])
            ratio = torch.exp(logp - batch.log_probs[idx])
            surrogate = torch.min(ratio * adv[idx], torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv[idx])
            policy_loss = -surrogate.mean()
            value_loss = 0.5 * (values - batch.returns[idx]).pow(2).mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            optimiser.step()
            stats["policy_loss"] += float(policy_loss.item())
            stats["value_loss"] += float(value_loss.item())
            stats["entropy"] += float(entropy.item())
            stats["clip_fraction"] += float((torch.abs(ratio - 1.0) > cfg.clip).float().mean().item())
            steps += 1
    return {k: v / max(steps, 1) for k, v in stats.items()}


def validate(env: DispatchEnv, net: DispatchNet, episodes: int) -> dict[str, float]:
    """Deterministic (argmax) policy on the validation seeds; never the evaluation seeds."""
    costs: list[float] = []
    on_time: list[float] = []
    for ep in range(episodes):
        obs, info = env.reset(seed=VALIDATION_SEED_BASE + ep)
        done = False
        while not done:
            with torch.no_grad():
                logits, _ = net(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(info["action_mask"]).unsqueeze(0))
            obs, _, terminated, truncated, info = env.step(int(torch.argmax(logits, dim=-1).item()))
            done = terminated or truncated
        costs.append(float(info["metrics"]["cost"]))
        on_time.append(float(info["metrics"]["on_time_rate"]))
    return {"validation_cost": float(np.mean(costs)), "validation_on_time": float(np.mean(on_time))}


def train(cfg: TrainConfig) -> dict[str, Any]:
    """Run PPO and write the checkpoint plus a JSON log next to it. Returns the summary."""
    set_determinism(cfg.seed, cfg.threads)
    scenario = get_scenario(cfg.scenario)
    env = DispatchEnv(scenario)
    net = DispatchNet(hidden=cfg.hidden, prior_scale=cfg.prior_scale, learn_prior=cfg.learn_prior)
    optimiser = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(cfg.seed)
    started = time.perf_counter()
    history: list[dict[str, Any]] = []
    total_steps = 0
    before = validate(env, net, cfg.validation_episodes)
    pool = (
        mp.get_context("spawn").Pool(cfg.workers, initializer=_init_worker, initargs=(cfg.threads,))
        if cfg.workers > 1
        else None
    )
    for update in range(cfg.updates):
        batch = collect(net, cfg, TRAIN_SEED_BASE + update * cfg.episodes_per_update, pool)
        total_steps += int(batch.actions.shape[0])
        stats = ppo_update(net, optimiser, batch, cfg, gen)
        elapsed = time.perf_counter() - started
        history.append(
            {
                "update": update + 1,
                "steps": total_steps,
                "mean_cost": float(np.mean(batch.episode_costs)),
                "mean_on_time": float(np.mean(batch.episode_on_time)),
                "prior_scale": float(torch.exp(net.log_prior_scale).item()),
                "elapsed_seconds": elapsed,
                **stats,
            }
        )
        if elapsed > cfg.max_minutes * 60.0:
            break
    if pool is not None:
        pool.close()
        pool.join()
    after = validate(env, net, cfg.validation_episodes)
    summary = {
        "package_version": __version__,
        "torch_version": torch.__version__,
        "config": asdict(cfg),
        "updates_completed": len(history),
        "total_steps": total_steps,
        "train_seconds": time.perf_counter() - started,
        "validation_before": before,
        "validation_after": after,
        "history": history,
    }
    _write_outputs(net, cfg, summary)
    return summary


def _write_outputs(net: DispatchNet, cfg: TrainConfig, summary: dict[str, Any]) -> None:
    """Save the checkpoint and the JSON training log next to it."""
    out = Path(cfg.out)
    save_checkpoint(
        net,
        out,
        {
            "scenario": cfg.scenario,
            "train_seed": cfg.seed,
            "updates_completed": summary["updates_completed"],
            "total_steps": summary["total_steps"],
            "package_version": __version__,
        },
    )
    out.with_suffix(".train.json").write_text(json.dumps(summary, indent=2))


def _parse_bool(text: str) -> bool:
    return text.strip().lower() in {"1", "true", "yes", "on"}


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    """Command-line arguments mirror ``TrainConfig`` fields."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train the PPO dispatcher.")
    for name, value in asdict(defaults).items():
        kind = _parse_bool if isinstance(value, bool) else type(value)
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind, default=value)
    ns = parser.parse_args(argv)
    return TrainConfig(**vars(ns))


def main(argv: list[str] | None = None) -> int:
    """Train and print a one-paragraph summary."""
    cfg = parse_args(argv)
    summary = train(cfg)
    last = summary["history"][-1] if summary["history"] else {}
    print(
        json.dumps(
            {
                "checkpoint": cfg.out,
                "updates_completed": summary["updates_completed"],
                "total_steps": summary["total_steps"],
                "train_seconds": round(summary["train_seconds"], 1),
                "validation_before": summary["validation_before"],
                "validation_after": summary["validation_after"],
                "last_update": last,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
