"""Hopper/Walker-style absolute-action KMPC for ManiSoft obstacle pushing."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.dmc.o2o.networks import LOG_STD_MIN, atanh_clipped

from antmaze_ac.koopman.o2o_push_adapter import FrozenManiSoftPushKoopman
from antmaze_ac.rl.koopman_mpc_actor import KoopmanMPCActor


class NominalCancelledKoopmanMPCActor(KoopmanMPCActor):
    r"""Original diagonal Q,p cost with an analytic zero-action baseline.

    The learned network still emits the four original cost blocks
    ``Q_state, p_state, Q_action, p_action``.  The state linear term is
    interpreted as a learned residual and combined with

        p_state_actual = -Q_state * (S z_t) + p_state_learned.

    Consequently the free-response term cancels exactly in the condensed QP.
    A zero-initialized p head therefore produces ``f=0`` and an exact
    zero-action solution, without x_ref, u_ff, or residual-action semantics.
    """

    def residual_cost_terms(
        self,
        lifted_state: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return super().cost_terms(lifted_state, context=context)

    def cost_terms(
        self,
        lifted_state: torch.Tensor,
        context: torch.Tensor | None = None,
        physical_reference: torch.Tensor | None = None,
        action_reference: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if physical_reference is not None or action_reference is not None:
            raise ValueError(
                "Nominal-cancelled Q,p KMPC does not accept explicit references"
            )
        quadratic, learned_linear = self.residual_cost_terms(
            lifted_state, context=context
        )
        batch_shape = lifted_state.shape[:-1]
        free_physical = (lifted_state @ self.state_map.mT).reshape(
            *batch_shape, self.horizon, self.physical_dim
        )
        q_state = quadratic[..., : self.physical_dim]
        actual_state_linear = (
            learned_linear[..., : self.physical_dim]
            - q_state * free_physical
        )
        actual_linear = torch.cat(
            (actual_state_linear, learned_linear[..., self.physical_dim :]),
            dim=-1,
        )
        return quadratic, actual_linear


class PushTaskKMPCTanhGaussianActor(nn.Module):
    """Learn Q,p and directly solve for an absolute physical action plan."""

    def __init__(
        self,
        koopman: FrozenManiSoftPushKoopman,
        *,
        horizon: int = 5,
        solver_iterations: int = 20,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
        action_limit: float = 0.6,
        log_std_init: float = 0.0,
        log_std_max: float = 2.0,
        smoothness_weight: float = 0.0,
        linear_scale: float = 10.0,
        nominal_state_cancellation: bool = False,
    ) -> None:
        super().__init__()
        if not 0 < action_limit <= 0.6:
            raise ValueError("Physical action limit must lie in (0, 0.6]")
        if not LOG_STD_MIN <= log_std_init <= log_std_max:
            raise ValueError("Invalid push KMPC log-std bounds")
        if smoothness_weight != 0.0:
            raise ValueError(
                "This absolute-u actor uses the current box-QP solver, which "
                "does not expose the legacy smoothness constructor option"
            )
        self.koopman = koopman
        self.action_dim = koopman.action_dim
        self.action_limit = float(action_limit)
        self.log_std_min = float(LOG_STD_MIN)
        self.log_std_max = float(log_std_max)
        controller_type = (
            NominalCancelledKoopmanMPCActor
            if nominal_state_cancellation
            else KoopmanMPCActor
        )
        self.controller = controller_type(
            koopman.A,
            koopman.B,
            koopman.C,
            horizon=int(horizon),
            context_dim=koopman.TASK_CONTEXT_DIM,
            hidden_dims=(int(hidden_dim),) * int(hidden_layers),
            activation="gelu",
            action_low=-self.action_limit,
            action_high=self.action_limit,
            physical_quadratic_scale=1.0,
            action_quadratic_scale=1.0,
            quadratic_log_scale=1.5,
            linear_scale=float(linear_scale),
            solver_iterations=int(solver_iterations),
        )
        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), float(log_std_init))
        )

    @property
    def horizon(self) -> int:
        return self.controller.horizon

    @property
    def solver_iterations(self) -> int:
        return self.controller.solver_iterations

    def distribution(
        self, lifted_state: torch.Tensor,
        previous_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        physical, context = self.koopman.split_lifted(lifted_state)
        # Match the Hopper/Walker AC-KMPC parameterization: the zeroed cost
        # head yields Q=I,p=0 and the QP directly optimizes absolute U.  There
        # is no x-ref, feedforward action, residual action, or delta-u block.
        output = self.controller(physical, context=context, previous_action=previous_action)
        plan = output.action_sequence
        normalized_mean = (
            output.action / self.action_limit
        ).clamp(-0.999, 0.999)
        location = atanh_clipped(normalized_mean)
        log_std = self.log_std.clamp(
            self.log_std_min, self.log_std_max
        ).expand_as(location)
        return location, log_std, plan

    def sample(
        self,
        lifted_state: torch.Tensor,
        *,
        deterministic: bool = False,
        samples: int = 1,
        return_plan: bool = False,
        generator: torch.Generator | None = None,
        previous_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        location, log_std, plan = self.distribution(lifted_state, previous_action)
        sample_shape = () if samples == 1 else (samples,)
        expanded_location = location.expand(*sample_shape, *location.shape)
        expanded_log_std = log_std.expand_as(expanded_location)
        if deterministic:
            pre_tanh = expanded_location
        else:
            noise = torch.randn(
                expanded_location.shape,
                dtype=expanded_location.dtype,
                device=expanded_location.device,
                generator=generator,
            )
            pre_tanh = expanded_location + expanded_log_std.exp() * noise
        action = self.action_limit * torch.tanh(pre_tanh)
        normal_log_prob = -0.5 * (
            ((pre_tanh - expanded_location) / expanded_log_std.exp()).square()
            + 2.0 * expanded_log_std
            + math.log(2.0 * math.pi)
        )
        correction = 2.0 * (
            math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh)
        )
        log_prob = (
            normal_log_prob - correction - math.log(self.action_limit)
        ).sum(dim=-1)
        return action, log_prob, plan if return_plan else None

    def data_action_log_prob(
        self, lifted_state: torch.Tensor, action: torch.Tensor,
        previous_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        location, log_std, _ = self.distribution(lifted_state, previous_action)
        pre_tanh = atanh_clipped(action / self.action_limit)
        normal_log_prob = -0.5 * (
            ((pre_tanh - location) / log_std.exp()).square()
            + 2.0 * log_std
            + math.log(2.0 * math.pi)
        )
        correction = 2.0 * (
            math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh)
        )
        return (
            normal_log_prob - correction - math.log(self.action_limit)
        ).sum(dim=-1)

    def sample_uniform_actions(
        self,
        lifted_state: torch.Tensor,
        *,
        samples: int,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (samples, *lifted_state.shape[:-1], self.action_dim)
        action = torch.empty(
            shape, dtype=lifted_state.dtype, device=lifted_state.device
        ).uniform_(-self.action_limit, self.action_limit, generator=generator)
        log_density = torch.full(
            (samples, *lifted_state.shape[:-1]),
            -self.action_dim * math.log(2.0 * self.action_limit),
            dtype=lifted_state.dtype,
            device=lifted_state.device,
        )
        return action, log_density

    def cost_map_anchor(
        self, lifted_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        physical, context = self.koopman.split_lifted(lifted_state)
        quadratic, linear = self.controller.cost_terms(physical, context=context)
        neutral = torch.cat(
            (
                torch.ones_like(quadratic[..., :45]),
                torch.ones_like(quadratic[..., 45:]),
            ),
            dim=-1,
        )
        return (
            torch.log(quadratic / neutral).square().mean(),
            linear.square().mean(),
        )


class NominalCancelledPushTaskKMPCTanhGaussianActor(
    PushTaskKMPCTanhGaussianActor
):
    """Absolute-u ManiSoft Q,p actor with zero-action-preserving init."""

    def __init__(
        self,
        koopman: FrozenManiSoftPushKoopman,
        *,
        horizon: int = 5,
        solver_iterations: int = 20,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
        action_limit: float = 0.6,
        log_std_init: float = 0.0,
        log_std_max: float = 2.0,
        smoothness_weight: float = 0.0,
        linear_scale: float = 0.3,
    ) -> None:
        super().__init__(
            koopman,
            horizon=horizon,
            solver_iterations=solver_iterations,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            action_limit=action_limit,
            log_std_init=log_std_init,
            log_std_max=log_std_max,
            smoothness_weight=smoothness_weight,
            linear_scale=linear_scale,
            nominal_state_cancellation=True,
        )

    def cost_map_anchor(
        self, lifted_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        physical, context = self.koopman.split_lifted(lifted_state)
        quadratic, learned_linear = self.controller.residual_cost_terms(
            physical, context=context
        )
        neutral = torch.ones_like(quadratic)
        return (
            torch.log(quadratic / neutral).square().mean(),
            learned_linear.square().mean(),
        )
