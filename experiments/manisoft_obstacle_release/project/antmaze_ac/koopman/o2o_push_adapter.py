"""Frozen h0 ManiSoft Koopman lift for the 62-D obstacle-push task."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import load_checkpoint


class FrozenManiSoftPushKoopman(nn.Module):
    """Lift the 45-D arm state and append normalized 17-D task context.

    Only the physical lift is propagated by the learned linear dynamics.  The
    wall, goal, object, velocity, distance and contact fields condition the
    actor and critic, but are deliberately not represented as autonomous
    Koopman states.
    """

    INPUT_OBSERVATION_DIM = 62
    PHYSICAL_STATE_DIM = 45
    TASK_CONTEXT_DIM = 17

    def __init__(
        self,
        path: str | Path,
        context_center: np.ndarray | torch.Tensor,
        context_scale: np.ndarray | torch.Tensor,
    ) -> None:
        super().__init__()
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        model, payload = load_checkpoint(self.path, map_location="cpu")
        if (model.state_dim, model.action_dim) != (45, 18):
            raise ValueError("Push adapter requires a 45-D/18-D Koopman model")
        if int(getattr(model, "history_steps", 0)) != 0:
            raise ValueError("Push adapter requires the requested h0 Koopman model")
        self.physical_model = model.float().eval().requires_grad_(False)

        state_normalizer = payload.get("normalizers", {}).get("state", {})
        physical_center = torch.as_tensor(
            state_normalizer.get("mean"), dtype=torch.float32
        )
        physical_scale = torch.as_tensor(
            state_normalizer.get("std"), dtype=torch.float32
        )
        if physical_center.shape != (45,) or physical_scale.shape != (45,):
            raise ValueError("Koopman checkpoint has an invalid state normalizer")
        physical_scale = physical_scale.clamp_min(1e-6)

        context_center = torch.as_tensor(context_center, dtype=torch.float32)
        context_scale = torch.as_tensor(context_scale, dtype=torch.float32)
        if context_center.shape != (17,) or context_scale.shape != (17,):
            raise ValueError("Push task context normalizer must have shape (17,)")
        if not torch.isfinite(context_center).all() or not torch.isfinite(context_scale).all():
            raise ValueError("Push task context normalizer contains NaN or Inf")

        self.state_dim = self.INPUT_OBSERVATION_DIM
        self.action_dim = 18
        self.lift_dim = int(model.lift_dim)
        self.physical_lifted_dim = int(model.lifted_dim)
        self.lifted_dim = self.physical_lifted_dim + self.TASK_CONTEXT_DIM
        self.history_steps = 0
        self.register_buffer("physical_center", physical_center)
        self.register_buffer("physical_scale", physical_scale)
        self.register_buffer("context_center", context_center)
        self.register_buffer("context_scale", context_scale.clamp_min(1e-6))
        self.register_buffer("A", model.A.detach().clone())
        self.register_buffer("B", model.B.detach().clone())
        self.register_buffer("C", model.C.detach().clone())

        digest = hashlib.sha256()
        with self.path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        self.sha256 = digest.hexdigest()
        normalizer_digest = hashlib.sha256()
        normalizer_digest.update(context_center.numpy().tobytes())
        normalizer_digest.update(self.context_scale.numpy().tobytes())
        self.context_normalizer_sha256 = normalizer_digest.hexdigest()
        self.metadata = {
            "kind": "manisoft_push_h0_koopman_task_context_adapter_v1",
            "architecture": dict(payload["architecture"]),
            "best_validation": float(payload.get("best_validation", float("nan"))),
            "epoch": int(payload.get("epoch", -1)),
        }
        self.requires_grad_(False)

    def lift(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != self.INPUT_OBSERVATION_DIM:
            raise ValueError(
                f"Push lift expects 62 inputs, got {observation.shape[-1]}"
            )
        physical = (
            observation[..., :45] - self.physical_center
        ) / self.physical_scale
        context = (
            observation[..., 45:] - self.context_center
        ) / self.context_scale
        return torch.cat((self.physical_model.lift(physical), context), dim=-1)

    def split_lifted(
        self, lifted_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if lifted_state.shape[-1] != self.lifted_dim:
            raise ValueError("Wrong push lifted-state dimension")
        return (
            lifted_state[..., : self.physical_lifted_dim],
            lifted_state[..., self.physical_lifted_dim :],
        )

    def step(self, lifted_state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        physical, context = self.split_lifted(lifted_state)
        following = F.linear(physical, self.A) + F.linear(action, self.B)
        return torch.cat((following, context), dim=-1)

    def reconstruct_normalized(self, lifted_state: torch.Tensor) -> torch.Tensor:
        physical, context = self.split_lifted(lifted_state)
        return torch.cat((F.linear(physical, self.C), context), dim=-1)

    def identity(self) -> dict[str, Any]:
        return {
            "kind": self.metadata["kind"],
            "path": str(self.path),
            "sha256": self.sha256,
            "architecture": self.metadata["architecture"],
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "lift_dim": self.lift_dim,
            "physical_lifted_dim": self.physical_lifted_dim,
            "task_context_dim": self.TASK_CONTEXT_DIM,
            "context_normalizer_sha256": self.context_normalizer_sha256,
        }
