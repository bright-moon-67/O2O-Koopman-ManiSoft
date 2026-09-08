#!/usr/bin/env python3
"""Offline AWAC-KMPC or Cal-RLPD-KMPC for 62-D ManiSoft pushing."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch


SCRIPT_REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(os.environ.get("ACMPC_MAIN_REPO", SCRIPT_REPO)).resolve()
for candidate in (MAIN_REPO, MAIN_REPO / "manisoft_port"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import experiments.dmc.o2o.config as config_module  # noqa: E402
import experiments.dmc.o2o.learner as learner_module  # noqa: E402
from experiments.dmc.o2o.learner import O2OLearner, TensorBatch  # noqa: E402
from antmaze_ac.koopman.o2o_push_adapter import (  # noqa: E402
    FrozenManiSoftPushKoopman,
)
from antmaze_ac.rl.push_task_kmpc_actor import (  # noqa: E402
    NominalCancelledPushTaskKMPCTanhGaussianActor,
    PushTaskKMPCTanhGaussianActor,
)
from antmaze_ac.rl.push_task_ff_centered_kmpc_actor import (  # noqa: E402
    FFCenteredPushKMPCTanhGaussianActor,
)


ACTION_LIMIT = 0.6
OBSERVATION_DIM = 62
ACTION_DIM = 18
COMPATIBILITY_TASK = "manisoft_circle"
FORMAL_METHODS = ("AWAC-KMPC", "Cal-RLPD-KMPC", "IQL-KMPC")
_BASE_BUILD_ACTOR = learner_module.build_actor


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ManiSoftPushOfflineDataset:
    """Validated sampler for complete real reset-to-done rollout episodes."""

    def __init__(
        self,
        path: str | Path,
        *,
        gamma: float = 0.99,
        behavior_clone_success_only: bool = False,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.sha256 = sha256(self.path)
        with np.load(self.path, allow_pickle=False) as archive:
            required = (
                "observations",
                "actions",
                "rewards",
                "next_observations",
                "terminals",
                "timeouts",
                "episode_id",
            )
            missing = [key for key in required if key not in archive]
            if missing:
                raise ValueError(f"Push buffer is missing {missing}")
            self.observation = np.asarray(
                archive["observations"], dtype=np.float32
            )
            stored_action = np.asarray(archive["actions"], dtype=np.float32)
            # FF-centred archives store residual actions in ``actions`` but
            # retain the physical replay command explicitly.  Critics and
            # environment rollouts remain in the agreed absolute-u space.
            if "absolute_actions" in archive:
                self.residual_action = stored_action
                self.action = np.asarray(archive["absolute_actions"], dtype=np.float32)
            else:
                self.residual_action = None
                self.action = stored_action
            self.reward = np.asarray(archive["rewards"], dtype=np.float32)
            self.next_observation = np.asarray(
                archive["next_observations"], dtype=np.float32
            )
            self.terminal = np.asarray(archive["terminals"], dtype=np.float32)
            self.timeout = np.asarray(archive["timeouts"], dtype=np.float32)
            self.episode_id = np.asarray(archive["episode_id"], dtype=np.int64)
            transition_success = (
                np.asarray(archive["success"], dtype=bool)
                if "success" in archive
                else None
            )
        count = self.reward.shape[0]
        expected = {
            "observation": (count, OBSERVATION_DIM),
            "next_observation": (count, OBSERVATION_DIM),
            "action": (count, ACTION_DIM),
            "terminal": (count,),
            "timeout": (count,),
            "episode_id": (count,),
        }
        for name, shape in expected.items():
            value = getattr(self, name)
            if value.shape != shape:
                raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
            if not np.isfinite(value).all():
                raise FloatingPointError(f"{name} contains NaN or Inf")
        if not np.isfinite(self.reward).all():
            raise FloatingPointError("reward contains NaN or Inf")
        if np.max(np.abs(self.action)) > ACTION_LIMIT + 1e-6:
            raise ValueError("Push buffer action exceeds the physical +/-0.6 box")
        if count < 1 or self.episode_id[0] != 0:
            raise ValueError("Push buffer must begin at episode zero")

        boundary = np.r_[self.episode_id[1:] != self.episode_id[:-1], True]
        starts = np.r_[0, np.flatnonzero(boundary)[:-1] + 1]
        ends = np.flatnonzero(boundary)
        ids = self.episode_id[starts]
        if not np.array_equal(ids, np.arange(len(ids), dtype=ids.dtype)):
            raise ValueError("Push episode ids must be contiguous from zero")
        for left, right in zip(starts, ends, strict=True):
            if right > left and not np.array_equal(
                self.next_observation[left:right, :61],
                self.observation[left + 1 : right + 1, :61],
            ):
                raise ValueError(
                    f"Episode {self.episode_id[left]} has discontinuous physical/task transitions"
                )
            if not (self.terminal[right] > 0.5 or self.timeout[right] > 0.5):
                raise ValueError(
                    f"Episode {self.episode_id[left]} does not end in done/timeout"
                )
        self.episodes = len(ids)
        self.behavior_clone_mask = np.ones(count, dtype=np.float32)
        if behavior_clone_success_only:
            if transition_success is None:
                raise ValueError(
                    "Success-only behavior cloning requires a success field"
                )
            self.behavior_clone_mask.fill(0.0)
            for left, right in zip(starts, ends, strict=True):
                if bool(transition_success[left : right + 1].any()):
                    self.behavior_clone_mask[left : right + 1] = 1.0
            if not bool(self.behavior_clone_mask.any()):
                raise ValueError("No successful episodes available for BC")
        self.next_contact_corrections = 0
        # The source builder recorded ``next_contact_locked`` before the
        # following observation's latch refresh in a small number of rows.
        # Physical state and every other task field are exactly continuous.
        # Canonicalize only this binary Markov flag in memory so Bellman
        # targets use the actual next observation, while retaining an explicit
        # audit count in run metadata.
        for left, right in zip(starts, ends, strict=True):
            if right <= left:
                continue
            actual = self.observation[left + 1 : right + 1, 61]
            stored = self.next_observation[left:right, 61]
            self.next_contact_corrections += int(np.count_nonzero(stored != actual))
            self.next_observation[left:right, 61] = actual
        self.discount = np.ones(count, dtype=np.float32)
        self.discount[np.maximum(self.terminal, self.timeout) > 0.5] = 0.0
        self.discount[ends] = 0.0
        self.previous_action = np.zeros_like(self.action)
        continuation = self.episode_id[1:] == self.episode_id[:-1]
        self.previous_action[1:][continuation] = self.action[:-1][continuation]
        self.mc_return = np.empty(count, dtype=np.float32)
        for left, right in zip(starts, ends, strict=True):
            running = 0.0
            for index in range(int(right), int(left) - 1, -1):
                running = float(self.reward[index]) + gamma * running
                self.mc_return[index] = running
        context = self.observation[:, 45:].astype(np.float64)
        self.context_center = context.mean(axis=0).astype(np.float32)
        self.context_scale = np.maximum(context.std(axis=0), 1e-6).astype(np.float32)

    def __len__(self) -> int:
        return self.reward.shape[0]

    def sample(
        self, size: int, generator: np.random.Generator
    ) -> dict[str, np.ndarray]:
        index = generator.integers(0, len(self), size=int(size))
        return {
            "observation": self.observation[index],
            "action": self.action[index],
            "reward": self.reward[index],
            "discount": self.discount[index],
            "next_observation": self.next_observation[index],
            "mc_return": self.mc_return[index],
            "offline_mask": np.ones(len(index), dtype=np.float32),
            "previous_action": self.previous_action[index],
            "next_previous_action": self.action[index],
            "behavior_clone_mask": self.behavior_clone_mask[index],
        }


def register_push_method(method: str) -> None:
    if method not in FORMAL_METHODS:
        raise ValueError(f"Expected one of {FORMAL_METHODS}, got {method!r}")
    if "AWAC-KMPC" not in config_module.TRAIN_METHOD_SPECS:
        source = config_module.TRAIN_METHOD_SPECS["AWAC"]
        spec = replace(
            source,
            name="AWAC-KMPC",
            representation="koopman_lifted",
            actor="ac_kmpc",
            profile="manisoft_push_awac_absolute_u_qp_kmpc_h0_task_context_v1",
            controller_hidden_dim=256,
            controller_hidden_layers=2,
        )
        config_module.STANDALONE_METHOD_SPECS["AWAC-KMPC"] = spec
        config_module.TRAIN_METHOD_SPECS["AWAC-KMPC"] = spec
        config_module.TRAIN_METHODS = tuple(config_module.TRAIN_METHOD_SPECS)
    if method == "IQL-KMPC" and "IQL-KMPC" not in config_module.TRAIN_METHOD_SPECS:
        source = config_module.TRAIN_METHOD_SPECS["IQL"]
        spec = replace(
            source,
            name="IQL-KMPC",
            representation="koopman_lifted",
            actor="ac_kmpc",
            profile="manisoft_push_iql_absolute_u_qp_kmpc_h0_task_context_v1",
            controller_hidden_dim=256,
            controller_hidden_layers=2,
        )
        config_module.STANDALONE_METHOD_SPECS["IQL-KMPC"] = spec
        config_module.TRAIN_METHOD_SPECS["IQL-KMPC"] = spec
        config_module.TRAIN_METHODS = tuple(config_module.TRAIN_METHOD_SPECS)
    if method == "Cal-RLPD-KMPC":
        source = config_module.TRAIN_METHOD_SPECS["Cal-RLPD-KMPC"]
        if source.profile != "manisoft_push_cal_rlpd_absolute_u_qp_kmpc_h0_task_context_v1":
            spec = replace(
                source,
                profile="manisoft_push_cal_rlpd_absolute_u_qp_kmpc_h0_task_context_v1",
                backup_entropy=False,
            )
            config_module.STANDALONE_METHOD_SPECS["Cal-RLPD-KMPC"] = spec
            config_module.TRAIN_METHOD_SPECS["Cal-RLPD-KMPC"] = spec
            config_module.TRAIN_METHODS = tuple(config_module.TRAIN_METHOD_SPECS)


_FF_CENTERED = False
_NOMINAL_CANCELLED_QP = False
_U_FF: np.ndarray | None = None
_STATE_CENTER_SCALE = 0.3
_ACTION_CENTER_SCALE = 0.3
_BASE_ACTION_R_SCALE = 1.0
_QP_LINEAR_SCALE = 0.3


def install_push_actor_factory(
    *,
    ff_centered: bool = False,
    nominal_cancelled_qp: bool = False,
    u_ff: np.ndarray | None = None,
    state_center_correction_scale: float = 0.3,
    action_center_correction_scale: float = 0.3,
    base_action_r_scale: float = 1.0,
    qp_linear_scale: float = 0.3,
) -> None:
    global _FF_CENTERED, _NOMINAL_CANCELLED_QP, _U_FF
    global _STATE_CENTER_SCALE, _ACTION_CENTER_SCALE
    global _BASE_ACTION_R_SCALE, _QP_LINEAR_SCALE
    _FF_CENTERED = bool(ff_centered)
    _NOMINAL_CANCELLED_QP = bool(nominal_cancelled_qp)
    if _FF_CENTERED and _NOMINAL_CANCELLED_QP:
        raise ValueError("FF-centred and nominal-cancelled Q,p modes are exclusive")
    _U_FF = None if u_ff is None else np.asarray(u_ff, dtype=np.float32)
    _STATE_CENTER_SCALE = float(state_center_correction_scale)
    _ACTION_CENTER_SCALE = float(action_center_correction_scale)
    _BASE_ACTION_R_SCALE = float(base_action_r_scale)
    _QP_LINEAR_SCALE = float(qp_linear_scale)

    def build_actor(method: str, koopman: Any, **kwargs: Any):
        if method not in FORMAL_METHODS:
            return _BASE_BUILD_ACTOR(method, koopman, **kwargs)
        if not isinstance(koopman, FrozenManiSoftPushKoopman):
            raise TypeError("Push KMPC requires FrozenManiSoftPushKoopman")
        if _FF_CENTERED:
            if _U_FF is None:
                raise RuntimeError("FF-centred actor requires u_ff")
            return FFCenteredPushKMPCTanhGaussianActor(
                koopman,
                _U_FF,
                horizon=int(kwargs["kmpc_horizon"]),
                solver_iterations=int(kwargs["kmpc_solver_iterations"]),
                hidden_dim=int(kwargs["controller_hidden_dim"]),
                hidden_layers=int(kwargs["controller_hidden_layers"]),
                action_limit=ACTION_LIMIT,
                state_center_correction_scale=_STATE_CENTER_SCALE,
                action_center_correction_scale=_ACTION_CENTER_SCALE,
                base_action_r_scale=_BASE_ACTION_R_SCALE,
                log_std_init=float(kwargs["kmpc_log_std_init"]),
                log_std_max=float(kwargs["kmpc_log_std_max"]),
            )
        actor_type = (
            NominalCancelledPushTaskKMPCTanhGaussianActor
            if _NOMINAL_CANCELLED_QP
            else PushTaskKMPCTanhGaussianActor
        )
        actor_kwargs = {}
        if _NOMINAL_CANCELLED_QP:
            actor_kwargs["linear_scale"] = _QP_LINEAR_SCALE
        actor = actor_type(
            koopman,
            horizon=int(kwargs["kmpc_horizon"]),
            solver_iterations=int(kwargs["kmpc_solver_iterations"]),
            hidden_dim=int(kwargs["controller_hidden_dim"]),
            hidden_layers=int(kwargs["controller_hidden_layers"]),
            action_limit=ACTION_LIMIT,
            log_std_init=float(kwargs["kmpc_log_std_init"]),
            log_std_max=float(kwargs["kmpc_log_std_max"]),
            **actor_kwargs,
        )
        hard = float(os.environ.get("MANISOFT_HARD_MAX_DELTA", "0"))
        if hard > 0:
            controller = actor.controller
            controller.max_delta = hard
            integration = torch.tril(torch.ones(controller.horizon, controller.horizon, device=controller.A.device, dtype=controller.A.dtype))
            controller.delta_to_action = hard * torch.kron(integration, torch.eye(controller.action_dim, device=controller.A.device, dtype=controller.A.dtype))
        return actor

    learner_module.build_actor = build_actor


def make_config(
    method: str,
    *,
    seed: int,
    device: str,
    updates: int,
    batch_size: int,
    horizon: int,
    solver_iterations: int,
    discount: float = 0.99,
    actor_update_interval: int = 1,
    offline_behavior_clone_weight: float = 0.0,
    q_cost_anchor_weight: float = 0.0,
) -> config_module.O2OConfig:
    register_push_method(method)
    if _FF_CENTERED or _NOMINAL_CANCELLED_QP:
        source = config_module.TRAIN_METHOD_SPECS[method]
        if _NOMINAL_CANCELLED_QP:
            profile_name = {
                "AWAC-KMPC": "manisoft_push_awac_nominal_cancelled_absolute_qp_h0_v1",
                "Cal-RLPD-KMPC": "manisoft_push_cal_rlpd_nominal_cancelled_absolute_qp_h0_v1",
                "IQL-KMPC": "manisoft_push_iql_nominal_cancelled_absolute_qp_h0_v1",
            }[method]
        else:
            profile_name = {
                "AWAC-KMPC": "manisoft_push_awac_ff_centered_residual_qp_kmpc_h0_v1",
                "Cal-RLPD-KMPC": "manisoft_push_cal_rlpd_ff_centered_residual_qp_kmpc_h0_v1",
                "IQL-KMPC": "manisoft_push_iql_ff_centered_residual_qp_kmpc_h0_v1",
            }[method]
        config_module.STANDALONE_METHOD_SPECS[method] = replace(
            source, profile=profile_name
        )
        config_module.TRAIN_METHOD_SPECS[method] = config_module.STANDALONE_METHOD_SPECS[method]
    return config_module.O2OConfig(
        task=COMPATIBILITY_TASK,
        method=method,
        seed=int(seed),
        device=str(device),
        offline_updates=int(updates),
        online_steps=0,
        batch_size=int(batch_size),
        discount=float(discount),
        actor_learning_rate=1e-4,
        critic_learning_rate=1e-4,
        temperature_learning_rate=1e-4,
        actor_update_interval=int(actor_update_interval),
        offline_behavior_clone_weight=float(offline_behavior_clone_weight),
        q_cost_anchor_weight=float(q_cost_anchor_weight),
        kmpc_horizon=int(horizon),
        kmpc_solver_iterations=int(solver_iterations),
        kmpc_log_std_init=0.0,
        kmpc_log_std_max=2.0,
        offline_replay_ratio=1.0,
        online_utd=1,
        online_warmup_steps=0,
        num_envs=1,
        env_workers=1,
        eval_episodes=2,
        offline_eval_interval_updates=5_000,
        checkpoint_interval_updates=5_000,
        log_interval_updates=500,
        backup_entropy=False,
        mpve_total_horizon=min(5, int(horizon)),
    )


def build_learner(
    method: str,
    koopman_path: Path,
    dataset: ManiSoftPushOfflineDataset,
    *,
    seed: int,
    device: str,
    updates: int,
    batch_size: int,
    horizon: int,
    solver_iterations: int,
    discount: float = 0.99,
    ff_centered: bool = False,
    nominal_cancelled_qp: bool = False,
    u_ff: np.ndarray | None = None,
    state_center_correction_scale: float = 0.3,
    action_center_correction_scale: float = 0.3,
    base_action_r_scale: float = 1.0,
    qp_linear_scale: float = 0.3,
    actor_update_interval: int = 1,
    offline_behavior_clone_weight: float = 0.0,
    q_cost_anchor_weight: float = 0.0,
) -> tuple[config_module.O2OConfig, FrozenManiSoftPushKoopman, O2OLearner]:
    install_push_actor_factory(
        ff_centered=ff_centered,
        nominal_cancelled_qp=nominal_cancelled_qp,
        u_ff=u_ff,
        state_center_correction_scale=state_center_correction_scale,
        action_center_correction_scale=action_center_correction_scale,
        base_action_r_scale=base_action_r_scale,
        qp_linear_scale=qp_linear_scale,
    )
    config = make_config(
        method,
        seed=seed,
        device=device,
        updates=updates,
        batch_size=batch_size,
        horizon=horizon,
        solver_iterations=solver_iterations,
        discount=discount,
        actor_update_interval=actor_update_interval,
        offline_behavior_clone_weight=offline_behavior_clone_weight,
        q_cost_anchor_weight=q_cost_anchor_weight,
    )
    koopman = FrozenManiSoftPushKoopman(
        koopman_path, dataset.context_center, dataset.context_scale
    )
    learner = O2OLearner(config, koopman, torch.device(device))
    return config, koopman, learner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=FORMAL_METHODS, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--koopman", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--updates", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--solver-iterations", type=int, required=True)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-interval", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000)
    parser.add_argument("--eval-interval", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument("--hard-max-delta", type=float, default=None)
    parser.add_argument(
        "--ff-centered-residual",
        action="store_true",
        help="Use the isolated fixed-u_ff centred residual Q,p-KMPC actor",
    )
    parser.add_argument(
        "--nominal-cancelled-qp",
        action="store_true",
        help=(
            "Use absolute-u Q_state,p_state,Q_action,p_action KMPC with "
            "analytic free-response cancellation and exact zero-action init"
        ),
    )
    parser.add_argument("--u-ff", type=Path)
    parser.add_argument("--state-center-correction-scale", type=float, default=0.3)
    parser.add_argument("--action-center-correction-scale", type=float, default=0.3)
    parser.add_argument(
        "--base-action-r-scale",
        type=float,
        default=1.0,
        help="Isolated FF-centred QP base action-cost multiplier; default preserves prior runs.",
    )
    parser.add_argument(
        "--qp-linear-scale",
        type=float,
        default=0.3,
        help="Bound for learned p_state and p_action in nominal-cancelled Q,p mode.",
    )
    parser.add_argument(
        "--offline-behavior-clone-weight",
        type=float,
        default=0.0,
        help=(
            "Isolated offline-only squared-error anchor from the deterministic "
            "pre-rate-limit QP action to replay actions; zero preserves prior runs."
        ),
    )
    parser.add_argument("--behavior-clone-success-only", action="store_true")
    parser.add_argument("--q-cost-anchor-weight", type=float, default=0.0)
    parser.add_argument(
        "--eval-hard-max-delta",
        type=float,
        default=None,
        help=(
            "Evaluation environment-only action-rate limit; unlike "
            "--hard-max-delta it is not passed into the actor or AC updates."
        ),
    )
    parser.add_argument("--eval-muscle-torque-scale", type=float, default=30.0)
    parser.add_argument("--eval-synchronize-contact-phase", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run four tiny updates, save a final checkpoint, and skip rollout evaluation.",
    )
    return parser.parse_args()


def save_immutable(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable result {path}")
    temporary = path.with_suffix(path.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if not 0.0 < args.discount <= 1.0:
        raise ValueError("--discount must lie in (0, 1]")
    if args.ff_centered_residual and args.nominal_cancelled_qp:
        raise ValueError(
            "--ff-centered-residual and --nominal-cancelled-qp are exclusive"
        )
    if args.qp_linear_scale <= 0:
        raise ValueError("--qp-linear-scale must be positive")
    if args.updates != 50_000 and not args.smoke:
        print(f"warning: non-formal update count {args.updates}", flush=True)
    if args.horizon != 5:
        raise ValueError("Formal push KMPC freezes prediction horizon at 5")
    if args.eval_interval != 5_000 or args.checkpoint_interval != 5_000:
        raise ValueError("Formal checkpoints and real rollout evaluation are every 5k")
    if args.eval_episodes != 2:
        raise ValueError("Formal real rollout evaluation uses exactly two episodes")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "offline_metrics.jsonl"
    if metrics_path.exists() and args.resume is None:
        raise FileExistsError(f"Output already contains metrics: {metrics_path}")

    dataset = ManiSoftPushOfflineDataset(
        args.dataset,
        gamma=args.discount,
        behavior_clone_success_only=args.behavior_clone_success_only,
    )
    formal_updates = 4 if args.smoke else int(args.updates)
    formal_batch_size = 8 if args.smoke else int(args.batch_size)
    u_ff = None
    if args.ff_centered_residual:
        if args.u_ff is None:
            raise ValueError("--ff-centered-residual requires --u-ff")
        u_ff = np.asarray(np.load(args.u_ff.expanduser().resolve()), dtype=np.float32)
        if u_ff.shape != (ACTION_DIM,) or not np.isfinite(u_ff).all():
            raise ValueError("--u-ff must be a finite (18,) .npy vector")
    config, koopman, learner = build_learner(
        args.method,
        args.koopman.expanduser().resolve(),
        dataset,
        seed=args.seed,
        device=args.device,
        updates=formal_updates,
        batch_size=formal_batch_size,
        horizon=args.horizon,
        solver_iterations=args.solver_iterations,
        discount=args.discount,
        ff_centered=args.ff_centered_residual,
        nominal_cancelled_qp=args.nominal_cancelled_qp,
        u_ff=u_ff,
        state_center_correction_scale=args.state_center_correction_scale,
        action_center_correction_scale=args.action_center_correction_scale,
        base_action_r_scale=args.base_action_r_scale,
        qp_linear_scale=args.qp_linear_scale,
        offline_behavior_clone_weight=args.offline_behavior_clone_weight,
        q_cost_anchor_weight=args.q_cost_anchor_weight,
    )
    set_max_action_delta = getattr(learner.actor, "set_max_action_delta", None)
    if callable(set_max_action_delta):
        set_max_action_delta(args.hard_max_delta)
    start_update = 0
    if args.resume is not None:
        resume = torch.load(
            args.resume.expanduser().resolve(), map_location="cpu", weights_only=False
        )
        learner.load_state_dict(resume["learner"])
        start_update = int(resume["update"])

    run = {
        "kind": "manisoft_push_offline_kmpc_formal_v1",
        "task": "fixed_wall_obstacle_object_push",
        "method": args.method,
        "seed": args.seed,
        "dataset": str(dataset.path),
        "dataset_sha256": dataset.sha256,
        "transitions": len(dataset),
        "episodes": dataset.episodes,
        "in_memory_next_contact_corrections": dataset.next_contact_corrections,
        "observation": {
            "raw_dim": 62,
            "physical_dim": 45,
            "physical_lifted_dim": koopman.physical_lifted_dim,
            "task_context_dim": 17,
            "critic_actor_input_dim": koopman.lifted_dim,
            "task_context": "wall AABB, goal/object centers, object velocity, tip-object distance, contact",
        },
        "action": "18-D absolute activation in [-0.6,0.6]",
        "controller_parameterization": (
            "ff_centered_residual_qp_kmpc_v1"
            if args.ff_centered_residual
            else (
                "nominal_cancelled_absolute_u_q_state_p_state_q_action_p_action_v1"
                if args.nominal_cancelled_qp
                else "hopper_walker_standard_absolute_u_qp"
            )
        ),
        "cost_initialization": (
            "delta_q=0, DeltaD=0, d_action=0; Q=Q_base, D_center=D_nom, u=u_ff"
            if args.ff_centered_residual
            else (
                "Q_state=Q_action=I, learned p_state=p_action=0; "
                "actual p_state=-Q_state*S*z; exact absolute U=0"
                if args.nominal_cancelled_qp
                else "Q=I,p=0; not zero-action-preserving"
            )
        ),
        "koopman": koopman.identity(),
        "no_xref": True,
        "no_u_ff": not args.ff_centered_residual,
        "ff_centered_residual": bool(args.ff_centered_residual),
        "nominal_cancelled_qp": bool(args.nominal_cancelled_qp),
        "u_ff": None if u_ff is None else u_ff.tolist(),
        "state_center_correction_scale": float(args.state_center_correction_scale) if args.ff_centered_residual else None,
        "action_center_correction_scale": float(args.action_center_correction_scale) if args.ff_centered_residual else None,
        "base_action_r_scale": float(args.base_action_r_scale) if args.ff_centered_residual else None,
        "qp_linear_scale": (
            float(args.qp_linear_scale) if args.nominal_cancelled_qp else None
        ),
        "offline_only": True,
        "updates": formal_updates,
        "batch_size": formal_batch_size,
        "discount": float(args.discount),
        "smoke": bool(args.smoke),
        "learning_rates": {"actor": 1e-4, "critic": 1e-4, "temperature": 1e-4},
        "kmpc_horizon": args.horizon,
        "kmpc_solver_iterations": args.solver_iterations,
        "checkpoint_interval": args.checkpoint_interval,
        "real_rollout": {"interval": args.eval_interval, "episodes": 2, "gifs": 1},
        "hard_max_delta": None if args.hard_max_delta is None else float(args.hard_max_delta),
        "offline_behavior_clone_weight": float(
            args.offline_behavior_clone_weight
        ),
        "behavior_clone_success_only": bool(args.behavior_clone_success_only),
        "q_cost_anchor_weight": float(args.q_cost_anchor_weight),
        "eval_hard_max_delta": (
            None
            if args.eval_hard_max_delta is None
            else float(args.eval_hard_max_delta)
        ),
        "eval_muscle_torque_scale": float(args.eval_muscle_torque_scale),
        "eval_synchronize_contact_phase": bool(args.eval_synchronize_contact_phase),
        "config": asdict(config),
        "started_at": time.time(),
        "resume": None if args.resume is None else str(args.resume.resolve()),
    }
    run_path = output / "run.json"
    if run_path.exists() and args.resume is None:
        raise FileExistsError(f"Refusing to overwrite {run_path}")
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    def checkpoint(update: int) -> Path:
        path = output / f"checkpoint_{update:06d}.pt"
        payload = {
            "kind": "manisoft_push_offline_kmpc_checkpoint_v1",
            "update": update,
            "method": args.method,
            "seed": args.seed,
            "dataset": str(dataset.path),
            "dataset_sha256": dataset.sha256,
            "koopman": koopman.identity(),
            "scenario": str(args.scenario.expanduser().resolve()),
            "config": asdict(config),
            "solver_iterations": args.solver_iterations,
            "ff_centered_residual": bool(args.ff_centered_residual),
            "nominal_cancelled_qp": bool(args.nominal_cancelled_qp),
            "u_ff": None if u_ff is None else u_ff.tolist(),
            "state_center_correction_scale": float(args.state_center_correction_scale),
            "action_center_correction_scale": float(args.action_center_correction_scale),
            "base_action_r_scale": float(args.base_action_r_scale),
            "qp_linear_scale": float(args.qp_linear_scale),
            "offline_behavior_clone_weight": float(
                args.offline_behavior_clone_weight
            ),
            "behavior_clone_success_only": bool(
                args.behavior_clone_success_only
            ),
            "q_cost_anchor_weight": float(args.q_cost_anchor_weight),
            "learner": learner.state_dict(),
        }
        save_immutable(path, payload)
        return path

    def rollout_evaluate(update: int, checkpoint_path: Path) -> None:
        evaluation_dir = output / "rollout_evaluations"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        report = evaluation_dir / f"eval_{update:06d}.json"
        gif = evaluation_dir / f"eval_{update:06d}_episode0.gif"
        if report.exists() or gif.exists():
            raise FileExistsError("Refusing to overwrite an intermediate rollout result")
        evaluator = Path(__file__).with_name("evaluate_manisoft_push_offline_kmpc.py")
        command = [
            sys.executable,
            str(evaluator),
            "--checkpoint",
            str(checkpoint_path),
            "--scenario",
            str(args.scenario.expanduser().resolve()),
            "--output",
            str(report),
            "--gif",
            str(gif),
            "--episodes",
            "2",
            "--steps",
            "2000",
            "--seed",
            # Keep reset jitter identical at every checkpoint so changes in
            # rollout metrics reflect policy updates, not different episodes.
            str(args.seed),
            "--device",
            args.device,
        ]
        if args.hard_max_delta is not None:
            command += ["--hard-max-delta", str(args.hard_max_delta)]
        if args.eval_hard_max_delta is not None:
            command += [
                "--environment-hard-max-delta",
                str(args.eval_hard_max_delta),
            ]
        command += ["--muscle-torque-scale", str(args.eval_muscle_torque_scale)]
        if args.eval_synchronize_contact_phase:
            command += ["--synchronize-contact-phase"]
        environment = dict(os.environ)
        environment["ACMPC_MAIN_REPO"] = str(MAIN_REPO)
        result = subprocess.run(
            command, env=environment, capture_output=True, text=True, check=False
        )
        if result.returncode:
            error = evaluation_dir / f"eval_{update:06d}.error.log"
            error.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
            raise RuntimeError(f"Real rollout evaluation failed; see {error}")
        print(
            json.dumps({"update": update, "rollout_json": str(report), "gif": str(gif)}),
            flush=True,
        )

    started = time.time()
    for update in range(start_update + 1, formal_updates + 1):
        batch = TensorBatch.from_numpy(
            dataset.sample(formal_batch_size, np_rng), learner.device
        )
        metrics = learner.update(batch, utd=1, phase="offline")
        if update == 1 or update % args.log_interval == 0:
            row = {
                "update": update,
                "elapsed_seconds": time.time() - started,
                **metrics,
            }
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        milestone = update % args.checkpoint_interval == 0 or (
            args.smoke and update == formal_updates
        )
        if milestone:
            saved = checkpoint(update)
            if not args.smoke and update % args.eval_interval == 0:
                rollout_evaluate(update, saved)

    run.update(
        completed=True,
        finished_at=time.time(),
        wall_time_seconds=time.time() - started,
        final_checkpoint=str(output / f"checkpoint_{formal_updates:06d}.pt"),
    )
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
