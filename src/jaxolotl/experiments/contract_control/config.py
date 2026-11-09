"""Explicit, validated demonstration settings; reference configurations stay intact."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from jaxolotl.experiments.contract_control.contracts import get_contract


@dataclass(frozen=True)
class PPOConfig:
    """One fixed-contract run; budgets count executed physical transitions."""

    contract_id: str = "phi2"
    seed: int = 0
    num_envs: int = 4
    num_steps: int = 16
    num_minibatches: int = 4
    update_epochs: int = 1
    total_updates: int = 2
    save_every_updates: int = 1
    max_compile_seconds: float = 300.0
    max_training_seconds: float = 300.0
    max_physical_transitions: int = 128
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.05
    vf_coef: float = 0.5
    lr: float = 0.0003
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-8
    tensorboard_enabled: bool = True

    def __post_init__(self) -> None:
        get_contract(self.contract_id)
        if type(self.tensorboard_enabled) is not bool:
            raise ValueError("tensorboard_enabled must be a boolean")
        for name in (
            "num_envs",
            "num_steps",
            "num_minibatches",
            "update_epochs",
            "total_updates",
            "save_every_updates",
            "max_physical_transitions",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a uint32-compatible integer")
        if self.num_envs * self.num_steps % self.num_minibatches:
            raise ValueError("Rollout transitions must divide evenly into minibatches")
        for name in ("gamma", "gae_lambda", "ent_coef"):
            if type(getattr(self, name)) not in (int, float):
                raise ValueError(f"{name} must be a real numeric coefficient")
        if self.gamma != 1:
            raise ValueError(
                "This specialist's approved acceptance objective requires gamma=1"
            )
        if (
            self.total_updates * self.transitions_per_update
            > self.max_physical_transitions
        ):
            raise ValueError("Requested updates exceed the physical-transition cap")
        for name in (
            "max_compile_seconds",
            "max_training_seconds",
            "lr",
            "adam_eps",
            "max_grad_norm",
            "clip_eps",
            "vf_coef",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < float("inf"):
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.gae_lambda <= 1 or not 0 <= self.ent_coef < float("inf"):
            raise ValueError("Invalid GAE or entropy coefficient")

    @property
    def transitions_per_update(self) -> int:
        """Number of physical transitions collected by one native PPO rollout."""
        return self.num_envs * self.num_steps

    @property
    def content_hash(self) -> str:
        """SHA256 of the exact resolved configuration, including all caps."""
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode()
        ).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "PPOConfig":
        """Read JSON configuration; unknown keys and invalid values are errors."""
        return cls(**json.loads(path.read_text()))
