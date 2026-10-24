"""PPO trainer: advantage estimation, one update, reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from dispatch.policies.ppo import load_checkpoint
from dispatch.train.ppo_train import TrainConfig, gae, parse_args, train


def test_gae_matches_hand_computation() -> None:
    rewards = [1.0, 1.0]
    values = [0.5, 0.5]
    adv, ret = gae(rewards, values, gamma=1.0, lam=1.0)
    assert adv == [1.5, 0.5]
    assert ret == [2.0, 1.0]


def test_gae_with_zero_lambda_is_one_step_td() -> None:
    adv, _ = gae([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], gamma=0.5, lam=0.0)
    assert adv == [0.5, 1.5, 2.0]


def _tiny_config(out: Path, **changes) -> TrainConfig:
    base = {
        "scenario": "tiny",
        "updates": 2,
        "episodes_per_update": 2,
        "validation_episodes": 1,
        "minibatch": 64,
        "hidden": 16,
        "out": str(out),
    }
    base.update(changes)
    return TrainConfig(**base)


def test_train_writes_checkpoint_and_log(tmp_path: Path) -> None:
    summary = train(_tiny_config(tmp_path / "ppo.pt"))
    assert summary["updates_completed"] == 2 and summary["total_steps"] > 0
    _, meta = load_checkpoint(tmp_path / "ppo.pt")
    assert meta["scenario"] == "tiny" and meta["updates_completed"] == 2
    log = json.loads((tmp_path / "ppo.train.json").read_text())
    assert len(log["history"]) == 2 and "validation_after" in log
    assert (tmp_path / "ppo.pt").stat().st_size < 5 * 1024 * 1024


def test_training_is_reproducible(tmp_path: Path) -> None:
    train(_tiny_config(tmp_path / "a.pt"))
    train(_tiny_config(tmp_path / "b.pt"))
    a = torch.load(tmp_path / "a.pt", weights_only=True)["state_dict"]
    b = torch.load(tmp_path / "b.pt", weights_only=True)["state_dict"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_training_changes_the_policy_parameters(tmp_path: Path) -> None:
    train(_tiny_config(tmp_path / "c.pt", lr=0.01))
    state = torch.load(tmp_path / "c.pt", weights_only=True)["state_dict"]
    assert torch.any(state["score.weight"] != 0.0)


def test_parse_args_round_trips_fields() -> None:
    cfg = parse_args(["--updates", "3", "--workers", "2", "--scenario", "tiny"])
    assert cfg.updates == 3 and cfg.workers == 2 and cfg.scenario == "tiny"
