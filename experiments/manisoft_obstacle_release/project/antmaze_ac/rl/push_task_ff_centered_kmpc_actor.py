"""FF-centred residual Q,p-KMPC actor for the ManiSoft push task.

The actor observes the Koopman lift and the task context only.  A fixed
18-D ``u_ff`` is an engineering prior held inside the controller; it is not a
reference trajectory and is never appended to the actor observation.  The
learned head emits cost-map corrections around the Koopman prediction obtained
by applying ``u_ff`` over the current horizon.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.dmc.o2o.networks import LOG_STD_MIN, atanh_clipped
from antmaze_ac.koopman.o2o_push_adapter import FrozenManiSoftPushKoopman


class FFCenteredPushKMPCTanhGaussianActor(nn.Module):
    """Task-conditioned residual cost-map actor with absolute-action output.

    The QP decision variable is ``Delta U``.  Koopman dynamics still receive
    absolute ``U_ff + Delta U``; the nominal state stack is recomputed online
    from the current lifted state and the fixed feed-forward action.
    """

    def __init__(
        self,
        koopman: FrozenManiSoftPushKoopman,
        u_ff: np.ndarray | torch.Tensor,
        *,
        horizon: int = 5,
        solver_iterations: int = 5,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
        action_limit: float = 0.6,
        state_center_correction_scale: float = 0.3,
        action_center_correction_scale: float = 0.3,
        base_action_r_scale: float = 1.0,
        quadratic_log_scale: float = 1.5,
        log_std_init: float = 0.0,
        log_std_max: float = 2.0,
    ) -> None:
        super().__init__()
        if horizon < 1 or solver_iterations < 1:
            raise ValueError("horizon and solver_iterations must be positive")
        if not 0 < action_limit <= 0.6:
            raise ValueError("Physical action limit must lie in (0, 0.6]")
        if state_center_correction_scale <= 0 or action_center_correction_scale <= 0:
            raise ValueError("Correction authority scales must be positive")
        if base_action_r_scale <= 0:
            raise ValueError("Base action-cost scale must be positive")
        if quadratic_log_scale <= 0:
            raise ValueError("quadratic_log_scale must be positive")
        if not LOG_STD_MIN <= log_std_init <= log_std_max:
            raise ValueError("Invalid log-std bounds")
        if koopman.action_dim != 18 or koopman.PHYSICAL_STATE_DIM != 45:
            raise ValueError("ManiSoft FF-centred actor expects 45-D/18-D Koopman")
        u_ff_t = torch.as_tensor(u_ff, dtype=torch.float32)
        if u_ff_t.shape != (18,) or not torch.isfinite(u_ff_t).all():
            raise ValueError("u_ff must be a finite vector with shape (18,)")
        if bool((u_ff_t.abs() > action_limit + 1e-6).any()):
            raise ValueError("u_ff must lie inside the physical action box")

        self.koopman = koopman
        self.action_dim = 18
        self.physical_dim = 45
        self.horizon = int(horizon)
        self.solver_iterations = int(solver_iterations)
        self.action_limit = float(action_limit)
        self.state_center_correction_scale = float(state_center_correction_scale)
        self.action_center_correction_scale = float(action_center_correction_scale)
        self.base_action_r_scale = float(base_action_r_scale)
        self.quadratic_log_scale = float(quadratic_log_scale)
        self.log_std_min = float(LOG_STD_MIN)
        self.log_std_max = float(log_std_max)
        # Optional engineering constraint on the *absolute* action change.
        # It is deliberately not part of the policy observation: callers pass
        # the actually applied u_{t-1} alongside each state.  Keeping this
        # constraint inside the distribution makes collection, Bellman actor
        # samples, deterministic evaluation, and data log-probabilities use
        # the same feasible action box as the environment.
        self.max_action_delta: float | None = None
        device = koopman.A.device
        self.register_buffer("u_ff", u_ff_t.to(device=device))
        self.register_buffer(
            "base_state_q",
            torch.ones(self.physical_dim, dtype=koopman.A.dtype, device=device),
        )
        self.register_buffer(
            "base_action_r",
            torch.full(
                (self.action_dim,),
                self.base_action_r_scale,
                dtype=koopman.A.dtype,
                device=device,
            ),
        )

        # S and G map the current physical lift and an absolute action plan to
        # the future physical cost-state stack X=[x1,...,xH].
        lifted_power = torch.eye(koopman.physical_lifted_dim, device=device)
        lifted_action = torch.zeros(
            koopman.physical_lifted_dim,
            self.horizon * self.action_dim,
            device=device,
        )
        state_rows: list[torch.Tensor] = []
        action_rows: list[torch.Tensor] = []
        for step in range(self.horizon):
            lifted_power = koopman.A @ lifted_power
            lifted_action = koopman.A @ lifted_action
            cols = slice(step * self.action_dim, (step + 1) * self.action_dim)
            lifted_action[:, cols] += koopman.B
            state_rows.append(koopman.C @ lifted_power)
            action_rows.append((koopman.C @ lifted_action).clone())
        self.register_buffer("state_map", torch.cat(state_rows, dim=0))
        self.register_buffer("action_map", torch.cat(action_rows, dim=0))

        output_dim = self.horizon * (self.physical_dim + self.physical_dim + self.action_dim)
        layers: list[nn.Module] = []
        input_dim = int(koopman.lifted_dim)
        for _ in range(int(hidden_layers)):
            layers.extend((nn.Linear(input_dim, int(hidden_dim)), nn.GELU()))
            input_dim = int(hidden_dim)
        layers.append(nn.Linear(input_dim, output_dim))
        self.controller = nn.Sequential(*layers).to(device=device, dtype=koopman.A.dtype)
        # Zero mean correction, while retaining a full-capacity random trunk.
        nn.init.zeros_(self.controller[-1].weight)
        nn.init.zeros_(self.controller[-1].bias)
        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), float(log_std_init), device=device)
        )

    def _nominal_state(self, physical: torch.Tensor) -> torch.Tensor:
        """Compute D_nom = S z_t + G U_ff (no environment rollout)."""
        batch = physical.shape[:-1]
        ff = self.u_ff.to(dtype=physical.dtype, device=physical.device)
        ff_flat = ff.repeat(self.horizon).expand(*batch, self.horizon * self.action_dim)
        return F.linear(physical, self.state_map) + F.linear(ff_flat, self.action_map)

    def _terms(self, lifted_state: torch.Tensor):
        physical, _context = self.koopman.split_lifted(lifted_state)
        batch = lifted_state.shape[:-1]
        raw = self.controller(lifted_state).reshape(
            *batch, self.horizon, self.physical_dim * 2 + self.action_dim
        )
        raw_q = torch.tanh(raw[..., : self.physical_dim])
        raw_q = raw_q - raw_q.mean(dim=-1, keepdim=True)
        q_state = torch.exp(self.quadratic_log_scale * raw_q) * self.base_state_q
        delta_d = self.state_center_correction_scale * torch.tanh(
            raw[..., self.physical_dim : 2 * self.physical_dim]
        )
        d_action = self.action_center_correction_scale * torch.tanh(
            raw[..., 2 * self.physical_dim :]
        )
        d_nom = self._nominal_state(physical).reshape(*batch, self.horizon, self.physical_dim)
        d_center = d_nom + delta_d
        return physical, q_state, d_nom, d_center, d_action

    def _solve(self, lifted_state: torch.Tensor):
        physical, q_state, d_nom, d_center, d_action = self._terms(lifted_state)
        batch = lifted_state.shape[:-1]
        q = q_state.reshape(*batch, self.horizon * self.physical_dim)
        delta_d = (d_center - d_nom).reshape(*batch, self.horizon * self.physical_dim)
        p_state = -q_state * d_center
        p_action = -self.base_action_r * d_action
        g = self.action_map
        r = self.base_action_r
        hessian = g.mT @ (q.unsqueeze(-1) * g)
        hessian = hessian + torch.diag_embed(
            r.repeat(self.horizon).expand(*batch, self.horizon * self.action_dim)
        )
        linear = -(q * delta_d).unsqueeze(-2) @ g
        linear = linear.squeeze(-2) - (
            r.repeat(self.horizon) * d_action.reshape(*batch, self.horizon * self.action_dim)
        )
        ff = self.u_ff.to(dtype=lifted_state.dtype, device=lifted_state.device)
        lower = (-self.action_limit - ff).repeat(self.horizon).expand(*batch, -1)
        upper = (self.action_limit - ff).repeat(self.horizon).expand(*batch, -1)
        lipschitz = hessian.abs().sum(dim=-1).amax(dim=-1)
        step = 0.95 / (lipschitz + 1e-6)
        current = torch.zeros_like(linear)
        extrapolated = current
        momentum = 1.0
        for _ in range(self.solver_iterations):
            gradient = (hessian @ extrapolated.unsqueeze(-1)).squeeze(-1) + linear
            following = torch.maximum(
                torch.minimum(extrapolated - step.unsqueeze(-1) * gradient, upper), lower
            )
            next_momentum = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * momentum * momentum))
            extrapolated = following + ((momentum - 1.0) / next_momentum) * (following - current)
            current = following
            momentum = next_momentum
        residual_plan = current.reshape(*batch, self.horizon, self.action_dim)
        ff_plan = ff.expand(*batch, self.action_dim).unsqueeze(-2).expand(
            *batch, self.horizon, self.action_dim
        )
        absolute_plan = torch.clamp(ff_plan + residual_plan, -self.action_limit, self.action_limit)
        return {
            "residual": residual_plan[..., 0, :],
            "residual_plan": residual_plan,
            "action": absolute_plan[..., 0, :],
            "action_plan": absolute_plan,
            "q_state": q_state,
            "d_nom": d_nom,
            "d_center": d_center,
            "d_action": d_action,
            "p_state": p_state,
            "p_action": p_action,
            "hessian": hessian,
            "linear": linear,
        }

    def set_max_action_delta(self, value: float | None) -> None:
        if value is not None and not 0.0 < float(value) <= self.action_limit:
            raise ValueError("max_action_delta must lie in (0, action_limit]")
        self.max_action_delta = None if value is None else float(value)

    def _project_adjacent_action(
        self,
        action: torch.Tensor,
        lifted_state: torch.Tensor,
        previous_action: torch.Tensor | None,
    ) -> torch.Tensor:
        """Hard-limit applied u while retaining a straight-through gradient."""

        if self.max_action_delta is None:
            return action
        shape = (*lifted_state.shape[:-1], self.action_dim)
        if previous_action is None:
            raise ValueError(
                "previous_action is required when max_action_delta is enabled"
            )
        previous = previous_action.to(
            dtype=lifted_state.dtype,
            device=lifted_state.device,
        )
        if previous.shape != shape:
            raise ValueError(
                f"previous_action has shape {previous.shape}, expected {shape}"
            )
        while previous.ndim < action.ndim:
            previous = previous.unsqueeze(0)
        projected = torch.maximum(
            torch.minimum(action, previous + self.max_action_delta),
            previous - self.max_action_delta,
        )
        # The physical command is exactly projected in the forward pass.  The
        # straight-through derivative prevents an out-of-bound raw actor from
        # receiving a permanently zero policy gradient at the engineering
        # limiter.  Log-probability remains in the original absolute-action
        # coordinate, preserving the offline checkpoint's SAC entropy scale.
        return action + (projected - action).detach()

    def distribution(self, lifted_state: torch.Tensor, previous_action=None):
        del previous_action
        solved = self._solve(lifted_state)
        residual = solved["residual"]
        ff = self.u_ff.to(dtype=lifted_state.dtype, device=lifted_state.device)
        lower = -self.action_limit - ff
        upper = self.action_limit - ff
        midpoint = 0.5 * (lower + upper)
        half_range = 0.5 * (upper - lower)
        location = atanh_clipped((residual - midpoint) / half_range)
        log_std = self.log_std.clamp(self.log_std_min, self.log_std_max).expand_as(location)
        return location, log_std, solved

    def sample(self, lifted_state: torch.Tensor, *, deterministic=False, samples=1,
               return_plan=False, generator=None, previous_action=None):
        location, log_std, solved = self.distribution(lifted_state, previous_action)
        ff = self.u_ff.to(dtype=lifted_state.dtype, device=lifted_state.device)
        lower = -self.action_limit - ff
        upper = self.action_limit - ff
        midpoint = 0.5 * (lower + upper)
        half_range = 0.5 * (upper - lower)
        sample_shape = () if samples == 1 else (samples,)
        loc = location.expand(*sample_shape, *location.shape)
        std = log_std.expand_as(loc).exp()
        if deterministic:
            pre_tanh = loc
        else:
            noise = torch.randn(loc.shape, dtype=loc.dtype, device=loc.device, generator=generator)
            pre_tanh = loc + std * noise
        residual = midpoint + half_range * torch.tanh(pre_tanh)
        action = residual + ff
        action = self._project_adjacent_action(
            action, lifted_state, previous_action
        )
        normal = -0.5 * (((pre_tanh - loc) / std).square() + 2.0 * log_std.expand_as(loc) + math.log(2.0 * math.pi))
        correction = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        log_prob = (normal - correction - half_range.log()).sum(dim=-1)
        return action, log_prob, solved if return_plan else None

    def data_action_log_prob(self, lifted_state, action, previous_action=None):
        location, log_std, _ = self.distribution(lifted_state, previous_action)
        ff = self.u_ff.to(dtype=action.dtype, device=action.device)
        lower = -self.action_limit - ff
        upper = self.action_limit - ff
        midpoint = 0.5 * (lower + upper)
        half_range = 0.5 * (upper - lower)
        pre_tanh = atanh_clipped((action - ff - midpoint) / half_range)
        normal = -0.5 * (((pre_tanh - location) / log_std.exp()).square() + 2.0 * log_std + math.log(2.0 * math.pi))
        correction = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        return (normal - correction - half_range.log()).sum(dim=-1)

    def behavior_action(self, lifted_state: torch.Tensor) -> torch.Tensor:
        """Return the deterministic pre-rate-limit QP action for BC anchoring.

        This deliberately does not consume ``u_{t-1}``: it regularizes the
        learned state-to-QP map against replay actions, rather than repeating
        the hidden previous-action policy-distribution experiment.
        """

        return self._solve(lifted_state)["action"]

    def sample_uniform_actions(self, lifted_state, *, samples, generator=None):
        ff = self.u_ff.to(dtype=lifted_state.dtype, device=lifted_state.device)
        lower = -self.action_limit - ff
        upper = self.action_limit - ff
        shape = (samples, *lifted_state.shape[:-1], self.action_dim)
        residual = lower + (upper - lower) * torch.rand(shape, dtype=lifted_state.dtype, device=lifted_state.device, generator=generator)
        action = residual + ff
        density = -self.action_dim * math.log(2.0 * self.action_limit)
        return action, torch.full(shape[:-1], density, dtype=lifted_state.dtype, device=lifted_state.device)

    def cost_map_anchor(self, lifted_state):
        _physical, q, _nom, center, da = self._terms(lifted_state)
        return torch.log(q).square().mean(), (center - _nom).square().mean() + da.square().mean()

    @torch.no_grad()
    def diagnostics(self, lifted_state: torch.Tensor) -> dict[str, torch.Tensor]:
        solved = self._solve(lifted_state)
        residual = solved["residual_plan"].reshape(*lifted_state.shape[:-1], -1)
        gradient = (solved["hessian"] @ residual.unsqueeze(-1)).squeeze(-1) + solved["linear"]
        return {
            "delta_u": solved["residual"],
            "delta_u_plan": solved["residual_plan"],
            "action": solved["action"],
            "d_nom": solved["d_nom"],
            "d_center": solved["d_center"],
            "solver_residual": gradient.abs().amax(dim=-1),
            "physical_saturation": (solved["action"].abs() >= self.action_limit - 1e-6).float().mean(dim=-1),
        }
