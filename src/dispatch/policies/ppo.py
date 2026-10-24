"""The learned dispatcher: a permutation-equivariant actor-critic.

Each vehicle row of the observation (its insertion deltas, workload and
position, concatenated with the global features) passes through one shared
encoder, and a linear head turns the embedding into a logit. Sharing weights
across vehicles means the policy is independent of vehicle numbering and of
fleet size. The logit also contains a prior term, minus a learned positive
scale times the vehicle's normalised insertion cost, and the residual head is
zero-initialised. At initialisation the greedy policy's argmax is therefore
recovered exactly, and PPO can only move away from it where that pays. The
prior scale can be learned or frozen; when it is learned the optimiser tends to
sharpen the prior rather than change decisions, so the trainer freezes it by
default and lets the residual head carry every deviation from greedy. The
critic pools the embeddings (mean and max) with the global features.

Checkpoints hold only tensors and plain metadata so they load with
``weights_only=True``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from dispatch.policies.base import Policy
from dispatch.sim.demand import Order
from dispatch.sim.features import (
    N_GLOBAL_FEATURES,
    N_VEHICLE_FEATURES,
    VEHICLE_FEATURE_NAMES,
    action_mask,
    observation,
)
from dispatch.sim.world import Assign, Decision, DispatchWorld

DELTA_COST_INDEX = VEHICLE_FEATURE_NAMES.index("delta_cost")
CHECKPOINT_ENV = "DISPATCH_CHECKPOINT"
CHECKPOINT_VERSION = 1
MASKED_LOGIT = -1e9


def default_checkpoint_path() -> Path:
    """``$DISPATCH_CHECKPOINT`` if set, otherwise ``checkpoints/ppo_baseline.pt`` in the repo."""
    override = os.environ.get(CHECKPOINT_ENV)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[3] / "checkpoints" / "ppo_baseline.pt"


class DispatchNet(nn.Module):
    """Shared per-vehicle encoder with a greedy prior on the actor and a pooled critic."""

    def __init__(
        self,
        n_vehicle_features: int = N_VEHICLE_FEATURES,
        n_global: int = N_GLOBAL_FEATURES,
        hidden: int = 64,
        prior_scale: float = 5.0,
        learn_prior: bool = True,
    ) -> None:
        super().__init__()
        self.n_vehicle_features = n_vehicle_features
        self.n_global = n_global
        self.hidden = hidden
        self.learn_prior = learn_prior
        self.encoder = nn.Sequential(
            nn.Linear(n_vehicle_features + n_global, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.score = nn.Linear(hidden, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        log_scale = torch.tensor(math.log(prior_scale))
        if learn_prior:
            self.log_prior_scale = nn.Parameter(log_scale)
        else:
            self.register_buffer("log_prior_scale", log_scale)
        self.critic = nn.Sequential(
            nn.Linear(2 * hidden + n_global, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def split(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Reshape a flat observation batch into vehicle rows and global features."""
        n_vehicles = (obs.shape[-1] - self.n_global) // self.n_vehicle_features
        rows = obs[..., : n_vehicles * self.n_vehicle_features].reshape(
            *obs.shape[:-1], n_vehicles, self.n_vehicle_features
        )
        return rows, obs[..., n_vehicles * self.n_vehicle_features :]

    def forward(self, obs: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Masked logits over vehicles and the state value."""
        rows, glob = self.split(obs)
        expanded = glob.unsqueeze(-2).expand(*rows.shape[:-1], glob.shape[-1])
        h = self.encoder(torch.cat([rows, expanded], dim=-1))
        prior = -torch.exp(self.log_prior_scale) * rows[..., DELTA_COST_INDEX]
        logits = prior + self.score(h).squeeze(-1)
        logits = torch.where(mask.bool(), logits, torch.full_like(logits, MASKED_LOGIT))
        pooled = torch.cat([h.mean(dim=-2), h.max(dim=-2).values, glob], dim=-1)
        return logits, self.critic(pooled).squeeze(-1)

    def metadata(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild the network."""
        return {
            "n_vehicle_features": self.n_vehicle_features,
            "n_global": self.n_global,
            "hidden": self.hidden,
            "prior_scale": float(torch.exp(self.log_prior_scale).item()),
            "learn_prior": self.learn_prior,
        }


def save_checkpoint(net: DispatchNet, path: Path, extra: dict[str, Any]) -> None:
    """Write weights plus plain metadata; ``extra`` must be JSON-like scalars and strings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": CHECKPOINT_VERSION,
        "state_dict": net.state_dict(),
        "arch": net.metadata(),
        **extra,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path) -> tuple[DispatchNet, dict[str, Any]]:
    """Rebuild a network from a checkpoint; returns the network and the metadata."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version {payload.get('version')!r}")
    net = DispatchNet(**payload["arch"])
    net.load_state_dict(payload["state_dict"])
    net.eval()
    meta = {k: v for k, v in payload.items() if k not in {"state_dict", "arch"}}
    return net, meta


class PPOPolicy(Policy):
    """Deterministic (argmax) dispatcher driven by a trained ``DispatchNet``."""

    name = "ppo"

    def __init__(self, net: DispatchNet | None = None, checkpoint: Path | None = None) -> None:
        if net is None:
            path = checkpoint or default_checkpoint_path()
            if not path.exists():
                raise FileNotFoundError(f"no PPO checkpoint at {path}; run `make train` first")
            net, self.meta = load_checkpoint(path)
        else:
            self.meta = {}
        self.net = net.eval()

    @torch.no_grad()
    def decide(self, world: DispatchWorld, order: Order) -> Decision:
        options = world.options(order)
        obs = torch.from_numpy(observation(world, order, options)).unsqueeze(0)
        mask = torch.from_numpy(action_mask(options)).unsqueeze(0)
        logits, _ = self.net(obs, mask)
        return Assign(int(torch.argmax(logits, dim=-1).item()))

    def act_batch(self, obs: np.ndarray, mask: np.ndarray) -> int:
        """Greedy action for one flat observation, used by tests and the trainer."""
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(obs).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0))
        return int(torch.argmax(logits, dim=-1).item())
