#!/usr/bin/env python3
"""Online Cal-RLPD-KMPC fine-tuning for the 62-D ManiSoft push task.

The runner restores the complete offline learner, collects real reset-to-done
simulator transitions, and performs standard RLPD 50/50 offline/online updates.
The simulator remains on CPU while actor/critic updates run on CUDA.

This isolated variant also restores the nominal-cancelled absolute-action
Q,p-KMPC checkpoints.  The legacy FF-centred path remains supported.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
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


os.environ.setdefault("MUJOCO_GL", "egl")
SCRIPT_REPO = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_REPO = Path(os.environ.get("ACMPC_MAIN_REPO", SCRIPT_REPO)).resolve()
for candidate in (MAIN_REPO, MAIN_REPO / "manisoft_port"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from experiments.dmc.o2o.learner import TensorBatch  # noqa: E402

# The archived ManiSoft reproduction tree contains the task-specific
# ``antmaze_ac`` implementation, while the live top-level repository owns the
# shared ``experiments.dmc`` learner. Import the latter first, then prioritize
# the reproduction tree for the task/evaluator modules below.
for candidate in (SCRIPT_REPO, SCRIPT_REPO / "manisoft_port"):
    if str(candidate) in sys.path:
        sys.path.remove(str(candidate))
    sys.path.insert(0, str(candidate))
# Keep task-local scripts ahead of same-named legacy entry points in MAIN_REPO.
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_manisoft_push_offline_kmpc import (  # noqa: E402
    ManiSoftKinematicPushEnv,
    minimum_clearance,
    task_state,
)
from train_manisoft_push_offline_kmpc import (  # noqa: E402
    ACTION_LIMIT,
    ManiSoftPushOfflineDataset,
    build_learner,
)
from collect_manisoft_kmpc_recovery_rollouts import RecoveryExpert  # noqa: E402


FIELDS = (
    "observation",
    "action",
    "reward",
    "discount",
    "next_observation",
    "mc_return",
    "offline_mask",
    "previous_action",
    "next_previous_action",
)


class OnlineReplay:
    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.size = 0
        self.rows: dict[str, np.ndarray] = {
            "observation": np.empty((capacity, 62), dtype=np.float32),
            "action": np.empty((capacity, 18), dtype=np.float32),
            "reward": np.empty(capacity, dtype=np.float32),
            "discount": np.empty(capacity, dtype=np.float32),
            "next_observation": np.empty((capacity, 62), dtype=np.float32),
            "mc_return": np.empty(capacity, dtype=np.float32),
            "offline_mask": np.zeros(capacity, dtype=np.float32),
            "previous_action": np.empty((capacity, 18), dtype=np.float32),
            "next_previous_action": np.empty((capacity, 18), dtype=np.float32),
            # Collection provenance is checkpointed for auditing, but is not
            # passed to the learner.  Expert interventions therefore provide
            # real recovery transitions without silently becoming a BC loss.
            "behavior_source": np.zeros(capacity, dtype=np.int8),
            "expert_mask": np.zeros(capacity, dtype=np.float32),
            "episode_id": np.empty(capacity, dtype=np.int32),
            "episode_step": np.empty(capacity, dtype=np.int32),
            "intervention_step": np.empty(capacity, dtype=np.int32),
        }

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        discount: float,
        next_observation: np.ndarray,
        previous_action: np.ndarray,
        behavior_source: int,
        episode_id: int,
        episode_step: int,
        intervention_step: int | None,
    ) -> None:
        values: dict[str, np.ndarray | float] = {
            "observation": np.asarray(observation, dtype=np.float32).copy(),
            "action": np.asarray(action, dtype=np.float32).copy(),
            "reward": float(reward),
            "discount": float(discount),
            "next_observation": np.asarray(
                next_observation, dtype=np.float32
            ).copy(),
            # Cal-RLPD does not use completed Monte-Carlo returns online.
            "mc_return": float(reward),
            "offline_mask": 0.0,
            "previous_action": np.asarray(
                previous_action, dtype=np.float32
            ).copy(),
            "next_previous_action": np.asarray(action, dtype=np.float32).copy(),
            "behavior_source": int(behavior_source),
            "expert_mask": float(behavior_source == 1),
            "episode_id": int(episode_id),
            "episode_step": int(episode_step),
            "intervention_step": (
                -1 if intervention_step is None else int(intervention_step)
            ),
        }
        if self.size >= self.capacity:
            raise RuntimeError("Online replay capacity exhausted")
        for key in self.rows:
            self.rows[key][self.size] = values[key]
        self.size += 1

    def sample(
        self, size: int, generator: np.random.Generator
    ) -> dict[str, np.ndarray]:
        if not self:
            raise RuntimeError("Online replay is empty")
        index = generator.integers(0, len(self), size=int(size))
        return {key: self.rows[key][index] for key in FIELDS}

    def state_dict(self) -> dict[str, np.ndarray]:
        return {key: value[: self.size].copy() for key, value in self.rows.items()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        missing = set(self.rows) - set(state)
        if missing:
            raise ValueError(f"Online replay is missing fields: {sorted(missing)}")
        sizes = {len(np.asarray(state[key])) for key in self.rows}
        if len(sizes) != 1:
            raise ValueError("Online replay fields have inconsistent lengths")
        size = sizes.pop()
        if size > self.capacity:
            raise ValueError(
                f"Online replay has {size} rows but capacity is {self.capacity}"
            )
        for key, destination in self.rows.items():
            value = np.asarray(state[key], dtype=destination.dtype)
            if value.shape[1:] != destination.shape[1:]:
                raise ValueError(
                    f"Online replay field {key!r} has shape {value.shape}; "
                    f"expected (*, {destination.shape[1:]})"
                )
            destination[:size] = value
        self.size = size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--offline-dataset",
        type=Path,
        help=(
            "Optional reward-relabelled offline dataset. When omitted, use "
            "the dataset path recorded by --checkpoint."
        ),
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help=(
            "Restore the cumulative online replay and NumPy RNG state from a "
            "previous online_resume_*.pt/latest_resume.pt. The checkpoint must "
            "match that resume snapshot's model_checkpoint."
        ),
    )
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--online-steps", type=int, default=50_000)
    parser.add_argument("--episode-steps", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--utd", type=int, default=20)
    parser.add_argument("--actor-learning-rate", type=float, default=None)
    parser.add_argument("--critic-learning-rate", type=float, default=None)
    parser.add_argument("--temperature-learning-rate", type=float, default=None)
    parser.add_argument(
        "--disable-online-actor-entropy",
        action="store_true",
        help="Optimize -Q during online actor updates and freeze temperature.",
    )
    parser.add_argument(
        "--enable-backup-entropy",
        action="store_true",
        help="Use the soft-SAC entropy term in online Bellman targets.",
    )
    parser.add_argument(
        "--unbounded-actor-update-rate",
        action="store_true",
        help=(
            "Do not project stochastic actor-loss samples through the adjacent-action "
            "bound; Bellman targets, collection, and evaluation remain bounded."
        ),
    )
    parser.add_argument(
        "--unbounded-training-action-rate",
        action="store_true",
        help=(
            "Disable the adjacent-action bound for all training-time actor samples "
            "and for the real collection environment. Evaluation remains bounded."
        ),
    )
    parser.add_argument(
        "--online-warmup-steps",
        type=int,
        default=0,
        help="Collect real transitions without learner updates for this many steps.",
    )
    parser.add_argument(
        "--actor-update-interval",
        type=int,
        default=1,
        help="Apply the actor/temperature update every N critic updates.",
    )
    parser.add_argument(
        "--actor-freeze-steps",
        type=int,
        default=0,
        help="Online steps that update only the critic before actor updates begin.",
    )
    parser.add_argument(
        "--warmup-delta-decay-near-mm",
        type=float,
        default=100.0,
        help="During warmup, zero residual delta-u at or below this tip/object distance.",
    )
    parser.add_argument(
        "--warmup-delta-decay-far-mm",
        type=float,
        default=300.0,
        help="During warmup, retain full residual delta-u at or above this distance.",
    )
    parser.add_argument("--offline-ratio", type=float, default=0.5)
    parser.add_argument(
        "--success-offline-fraction",
        type=float,
        default=0.5,
        help="Fraction of offline samples drawn from episodes with success reward.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hard-max-delta", type=float, default=0.1)
    parser.add_argument(
        "--disable-action-rate-limit",
        action="store_true",
        help=(
            "Keep actor sampling, real collection, and evaluation free of an "
            "adjacent-action limit. This matches nominal-cancelled offline runs "
            "whose checkpoint/evaluation hard_max_delta is None."
        ),
    )
    parser.add_argument("--muscle-torque-scale", type=float, default=45.0)
    parser.add_argument("--synchronize-contact-phase", action="store_true")
    parser.add_argument("--log-interval", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000)
    parser.add_argument("--eval-interval", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=2)
    parser.add_argument(
        "--eval-seed-base",
        type=int,
        default=None,
        help=(
            "Optional fixed evaluation seed base reused at every milestone. "
            "When omitted, preserve the legacy step-dependent seed schedule."
        ),
    )
    parser.add_argument(
        "--route-side",
        type=int,
        default=1,
        choices=(-1, 1),
        help="Route side covered by the successful expert data.",
    )
    parser.add_argument(
        "--jitter-mm",
        type=float,
        default=0.0,
        help="Uniform XY jitter for object/goal initialization.",
    )
    parser.add_argument(
        "--exploration-noise",
        type=float,
        default=0.01,
        help="Small Gaussian noise added to the absolute command during collection.",
    )
    parser.add_argument(
        "--deterministic-collection",
        action="store_true",
        help="Use the deterministic KMPC actor plus exploration noise for collection.",
    )
    parser.add_argument(
        "--expert-intervention-probability",
        type=float,
        default=0.0,
        help="Probability that an online episode uses an expert takeover suffix.",
    )
    parser.add_argument(
        "--expert-intervention-period",
        type=int,
        default=0,
        help="If positive, intervene on episode 0 and every Nth episode thereafter.",
    )
    parser.add_argument(
        "--expert-takeover-steps",
        type=int,
        nargs="+",
        default=(200, 400, 600),
        help="Candidate episode-local steps for an enabled expert takeover.",
    )
    parser.add_argument("--teacher-task-config", type=Path)
    parser.add_argument("--teacher-episode", type=Path)
    parser.add_argument("--expert-model", type=Path)
    parser.add_argument("--expert-vecnormalize", type=Path)
    parser.add_argument("--teacher-residual-action-scale", type=float, default=0.01)
    parser.add_argument("--expert-max-delta", type=float, default=0.008)
    parser.add_argument("--expert-to-task-action-scale", type=float, default=1.0)
    parser.add_argument("--expert-device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def immutable_torch_save(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if not 0.0 < args.offline_ratio < 1.0:
        raise ValueError("Online Cal-RLPD requires a mixed replay ratio")
    if not args.disable_action_rate_limit and not (
        0.0 < args.hard_max_delta <= ACTION_LIMIT
    ):
        raise ValueError("hard_max_delta must lie in (0, action_limit]")
    if args.jitter_mm < 0 or args.jitter_mm > 5.0:
        raise ValueError("jitter-mm must lie in [0, 5]")
    if args.exploration_noise < 0:
        raise ValueError("exploration-noise must be non-negative")
    if args.online_warmup_steps < 0:
        raise ValueError("online-warmup-steps must be non-negative")
    if args.actor_update_interval <= 0:
        raise ValueError("actor-update-interval must be positive")
    if args.actor_freeze_steps < 0:
        raise ValueError("actor-freeze-steps must be non-negative")
    if args.muscle_torque_scale <= 0:
        raise ValueError("muscle-torque-scale must be positive")
    if not 0.0 <= args.expert_intervention_probability <= 1.0:
        raise ValueError("expert-intervention-probability must lie in [0, 1]")
    if args.expert_intervention_period < 0:
        raise ValueError("expert-intervention-period must be non-negative")
    if not args.expert_takeover_steps or min(args.expert_takeover_steps) < 0:
        raise ValueError("expert-takeover-steps must be non-negative")
    expert_paths = (
        args.teacher_task_config,
        args.teacher_episode,
        args.expert_model,
        args.expert_vecnormalize,
    )
    intervention_enabled = bool(
        args.expert_intervention_probability > 0
        or args.expert_intervention_period > 0
    )
    if intervention_enabled:
        if any(path is None for path in expert_paths):
            raise ValueError("Expert intervention requires all four expert paths")
        for path in expert_paths:
            if not path.expanduser().resolve().is_file():
                raise FileNotFoundError(path)
        scaled_expert_max_delta = (
            args.expert_max_delta * args.expert_to_task_action_scale
        )
        if scaled_expert_max_delta <= 0:
            raise ValueError("scaled expert delta must be positive")
        if (
            not args.disable_action_rate_limit
            and scaled_expert_max_delta > args.hard_max_delta
        ):
            raise ValueError("scaled expert delta must not exceed hard-max-delta")
    for name in (
        "actor_learning_rate",
        "critic_learning_rate",
        "temperature_learning_rate",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if args.warmup_delta_decay_near_mm < 0:
        raise ValueError("warmup-delta-decay-near-mm must be non-negative")
    if args.warmup_delta_decay_far_mm <= args.warmup_delta_decay_near_mm:
        raise ValueError("warmup-delta-decay-far-mm must exceed near-mm")
    if not 0.0 <= args.success_offline_fraction <= 1.0:
        raise ValueError("success-offline-fraction must lie in [0, 1]")
    if not args.smoke:
        if args.checkpoint_interval <= 0 or args.eval_interval <= 0:
            raise ValueError("checkpoint/eval intervals must be positive")
        if args.eval_episodes != 2:
            raise ValueError("Formal online evaluation uses two episodes")

    resume = None
    if args.resume_from is not None:
        resume = torch.load(
            args.resume_from.expanduser().resolve(),
            map_location="cpu",
            weights_only=False,
        )
        if resume.get("kind") != "manisoft_push_online_resume_v1":
            raise ValueError("--resume-from is not an online resume snapshot")
        resume_model = Path(resume["model_checkpoint"]).expanduser().resolve()
        if resume_model != args.checkpoint.expanduser().resolve():
            raise ValueError(
                "--checkpoint must equal resume snapshot model_checkpoint: "
                f"{resume_model}"
            )

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    generator = np.random.default_rng(args.seed)
    if resume is not None:
        generator.bit_generator.state = resume["numpy_rng_state"]
    source = torch.load(
        args.checkpoint.expanduser().resolve(),
        map_location="cpu",
        weights_only=False,
    )
    if source.get("method") != "Cal-RLPD-KMPC":
        raise ValueError("Online runner requires a Cal-RLPD-KMPC checkpoint")
    ff_centered = bool(source.get("ff_centered_residual", False))
    nominal_cancelled_qp = bool(source.get("nominal_cancelled_qp", False))
    if ff_centered == nominal_cancelled_qp:
        raise ValueError(
            "Online runner requires exactly one supported actor mode: "
            "FF-centered or nominal-cancelled absolute Q,p"
        )
    config_payload = source["config"]
    discount = float(config_payload.get("discount", 0.99))
    dataset_path = (
        Path(source["dataset"])
        if args.offline_dataset is None
        else args.offline_dataset.expanduser().resolve()
    )
    dataset = ManiSoftPushOfflineDataset(dataset_path, gamma=discount)
    # A uniform 200k transition draw contains very few terminal success
    # rewards.  Preserve the real episodes but oversample their transitions in
    # the offline part of online batches so the actor can learn the
    # closed-loop-to-zero / fixed-u_ff behavior rather than only penalties.
    success_episode_ids = np.unique(
        dataset.episode_id[dataset.reward > 50.0]
    )
    success_indices = np.flatnonzero(
        np.isin(dataset.episode_id, success_episode_ids)
    )
    if args.success_offline_fraction > 0 and len(success_indices) == 0:
        raise ValueError("Requested success oversampling but no success episodes found")
    u_ff = (
        None
        if source.get("u_ff") is None
        else np.asarray(source["u_ff"], dtype=np.float32)
    )
    config, _, learner = build_learner(
        source["method"],
        Path(source["koopman"]["path"]),
        dataset,
        seed=int(source["seed"]),
        device=args.device,
        updates=int(config_payload["offline_updates"]),
        batch_size=int(config_payload["batch_size"]),
        horizon=int(config_payload["kmpc_horizon"]),
        solver_iterations=int(source["solver_iterations"]),
        discount=discount,
        ff_centered=ff_centered,
        nominal_cancelled_qp=nominal_cancelled_qp,
        u_ff=u_ff,
        state_center_correction_scale=float(
            source.get("state_center_correction_scale") or 0.3
        ),
        action_center_correction_scale=float(
            source.get("action_center_correction_scale") or 0.3
        ),
        base_action_r_scale=float(source.get("base_action_r_scale") or 1.0),
        qp_linear_scale=float(source.get("qp_linear_scale") or 0.3),
        q_cost_anchor_weight=float(
            source.get("q_cost_anchor_weight", config_payload.get("q_cost_anchor_weight", 0.0))
        ),
        offline_behavior_clone_weight=float(
            source.get(
                "offline_behavior_clone_weight",
                config_payload.get("offline_behavior_clone_weight", 0.0),
            )
        ),
        actor_update_interval=int(args.actor_update_interval),
    )
    learner.load_state_dict(
        source["learner"], restore_sampling_rng=resume is not None
    )
    if args.enable_backup_entropy:
        learner.config = replace(learner.config, backup_entropy=True)
    learner.actor_entropy_enabled = not args.disable_online_actor_entropy
    learner.actor_update_unbounded_action_rate = bool(
        args.unbounded_actor_update_rate
    )
    optimizer_learning_rates = (
        (learner.actor_optimizer, args.actor_learning_rate),
        (learner.critic_optimizer, args.critic_learning_rate),
        (learner.temperature_optimizer, args.temperature_learning_rate),
    )
    for optimizer, learning_rate in optimizer_learning_rates:
        if learning_rate is not None:
            for group in optimizer.param_groups:
                group["lr"] = float(learning_rate)
    set_max_action_delta = getattr(learner.actor, "set_max_action_delta", None)
    training_max_action_delta = (
        None
        if args.disable_action_rate_limit or args.unbounded_training_action_rate
        else args.hard_max_delta
    )
    evaluation_max_action_delta = (
        None if args.disable_action_rate_limit else float(args.hard_max_delta)
    )
    if callable(set_max_action_delta):
        set_max_action_delta(training_max_action_delta)
    elif training_max_action_delta is not None:
        raise RuntimeError(
            "This KMPC actor cannot apply the requested adjacent-action bound"
        )
    learner.actor.train()

    expert = None
    if intervention_enabled:
        expert = RecoveryExpert(
            model_path=args.expert_model.expanduser().resolve(),
            vecnormalize_path=args.expert_vecnormalize.expanduser().resolve(),
            teacher_path=args.teacher_episode.expanduser().resolve(),
            teacher_task_path=args.teacher_task_config.expanduser().resolve(),
            device=args.expert_device,
            residual_scale=args.teacher_residual_action_scale,
            max_delta=args.expert_max_delta,
            action_scale=args.expert_to_task_action_scale,
            search_before=150,
            search_after=250,
        )

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "online_metrics.jsonl"
    run_path = output / "run.json"
    if metrics_path.exists() or run_path.exists():
        raise FileExistsError("Online output already contains a run")
    formal_steps = 4 if args.smoke else int(args.online_steps)
    starting_online_step = 0 if resume is None else int(resume["online_step"])
    utd = max(1, min(2, int(args.utd))) if args.smoke else int(args.utd)
    batch_size = 8 if args.smoke else int(args.batch_size)
    episode_steps = 20 if args.smoke else int(args.episode_steps)
    run = {
        "kind": "manisoft_push_cal_rlpd_kmpc_online_v1",
        "method": "Cal-RLPD-KMPC",
        "source_checkpoint": str(args.checkpoint.resolve()),
        "resume_from": (
            None
            if args.resume_from is None
            else str(args.resume_from.expanduser().resolve())
        ),
        "starting_online_step": starting_online_step,
        "source_offline_update": int(source["update"]),
        "discount": discount,
        "controller_parameterization": source.get("controller_parameterization"),
        "ff_centered_residual": ff_centered,
        "nominal_cancelled_qp": nominal_cancelled_qp,
        "qp_linear_scale": source.get("qp_linear_scale"),
        "dataset": str(dataset.path),
        "online_steps": formal_steps,
        "batch_size": batch_size,
        "utd": utd,
        "online_warmup_steps": int(args.online_warmup_steps),
        "actor_update_interval": int(args.actor_update_interval),
        "actor_freeze_steps": int(args.actor_freeze_steps),
        "online_actor_entropy_enabled": not args.disable_online_actor_entropy,
        "backup_entropy": bool(learner.config.backup_entropy),
        "actor_update_unbounded_action_rate": bool(
            args.unbounded_actor_update_rate
        ),
        "training_action_rate_bounded": training_max_action_delta is not None,
        "training_max_action_delta": training_max_action_delta,
        "evaluation_max_action_delta": evaluation_max_action_delta,
        "warmup_delta_decay_near_mm": float(args.warmup_delta_decay_near_mm),
        "warmup_delta_decay_far_mm": float(args.warmup_delta_decay_far_mm),
        "offline_ratio": float(args.offline_ratio),
        "online_ratio": float(1.0 - args.offline_ratio),
        "success_offline_fraction": float(args.success_offline_fraction),
        "success_episode_count": int(len(success_episode_ids)),
        "success_transition_count": int(len(success_indices)),
        "hard_max_delta": evaluation_max_action_delta,
        "route_side": int(args.route_side),
        "jitter_mm": float(args.jitter_mm),
        "exploration_noise": float(args.exploration_noise),
        "deterministic_collection": bool(args.deterministic_collection),
        "expert_intervention": {
            "probability": float(args.expert_intervention_probability),
            "period": int(args.expert_intervention_period),
            "takeover_steps": [int(x) for x in args.expert_takeover_steps],
            "teacher_task_config": (
                None if args.teacher_task_config is None
                else str(args.teacher_task_config.expanduser().resolve())
            ),
            "teacher_episode": (
                None if args.teacher_episode is None
                else str(args.teacher_episode.expanduser().resolve())
            ),
            "expert_model": (
                None if args.expert_model is None
                else str(args.expert_model.expanduser().resolve())
            ),
            "expert_vecnormalize": (
                None if args.expert_vecnormalize is None
                else str(args.expert_vecnormalize.expanduser().resolve())
            ),
            "expert_max_delta": float(args.expert_max_delta),
            "expert_to_task_action_scale": float(args.expert_to_task_action_scale),
        },
        "muscle_torque_scale": float(args.muscle_torque_scale),
        "synchronize_contact_phase": bool(args.synchronize_contact_phase),
        "device": args.device,
        "simulator_device": "cpu",
        "learning_rates": {
            "actor": float(learner.actor_optimizer.param_groups[0]["lr"]),
            "critic": float(learner.critic_optimizer.param_groups[0]["lr"]),
            "temperature": float(
                learner.temperature_optimizer.param_groups[0]["lr"]
            ),
        },
        "checkpoint_interval": args.checkpoint_interval,
        "real_rollout": {
            "interval": args.eval_interval,
            "episodes": args.eval_episodes,
            "gifs": 1,
            "seed_base": (
                None if args.eval_seed_base is None else int(args.eval_seed_base)
            ),
        },
        "started_at": time.time(),
        "smoke": bool(args.smoke),
    }
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    restored_replay_size = (
        0
        if resume is None
        else len(np.asarray(resume["online_replay"]["reward"]))
    )
    replay = OnlineReplay(restored_replay_size + formal_steps)
    if resume is not None:
        replay.load_state_dict(resume["online_replay"])
    run["starting_replay_size"] = len(replay)
    episode = 0
    if len(replay):
        episode = int(np.max(replay.rows["episode_id"][: len(replay)])) + 1
    initial_resume_payload = {
        "kind": "manisoft_push_online_resume_v1",
        "online_step": starting_online_step,
        "source_checkpoint": str(args.checkpoint.resolve()),
        "model_checkpoint": str(args.checkpoint.expanduser().resolve()),
        "online_replay": replay.state_dict(),
        "numpy_rng_state": generator.bit_generator.state,
        "scenario": str(args.scenario.expanduser().resolve()),
        "replay_size": len(replay),
        "episode": episode,
    }
    immutable_torch_save(
        output / f"online_resume_{starting_online_step:06d}.pt",
        initial_resume_payload,
    )
    torch.save(initial_resume_payload, output / "latest_resume.pt")
    environment = ManiSoftKinematicPushEnv(
        args.scenario.expanduser().resolve(),
        episode_steps=episode_steps,
        absolute_action_limit=ACTION_LIMIT,
        max_action_delta=training_max_action_delta,
        muscle_torque_scale=args.muscle_torque_scale,
        synchronize_contact_phase=args.synchronize_contact_phase,
    )

    def mixed_update(step: int) -> dict[str, float]:
        total = batch_size * utd
        offline_count = int(round(total * args.offline_ratio))
        online_count = total - offline_count
        if offline_count and args.success_offline_fraction:
            success_count = int(round(offline_count * args.success_offline_fraction))
            regular_count = offline_count - success_count
            success_index = generator.integers(
                0, len(success_indices), size=success_count
            )
            success_batch = {
                key: value[success_indices[success_index]]
                for key, value in {
                    "observation": dataset.observation,
                    "action": dataset.action,
                    "reward": dataset.reward,
                    "discount": dataset.discount,
                    "next_observation": dataset.next_observation,
                    "mc_return": dataset.mc_return,
                    "offline_mask": np.ones(len(dataset), dtype=np.float32),
                    "previous_action": dataset.previous_action,
                    "next_previous_action": dataset.action,
                }.items()
            }
            regular = dataset.sample(regular_count, generator)
            offline = {
                key: np.concatenate((success_batch[key], regular[key]), axis=0)
                for key in FIELDS
            }
        else:
            offline = dataset.sample(offline_count, generator)
        online = replay.sample(online_count, generator)
        batch: dict[str, np.ndarray] = {}
        for key in FIELDS:
            value = np.concatenate((offline[key], online[key]), axis=0)
            batch[key] = value
        permutation = generator.permutation(total)
        batch = {key: value[permutation] for key, value in batch.items()}
        return learner.update(
            TensorBatch.from_numpy(batch, learner.device),
            utd=utd,
            phase="online",
            actor_updates_enabled=step > args.actor_freeze_steps,
        )

    def model_checkpoint(step: int) -> Path:
        checkpoint = dict(source)
        checkpoint.update(
            kind="manisoft_push_cal_rlpd_kmpc_online_checkpoint_v1",
            update=step,
            offline_update=int(source["update"]),
            online_step=step,
            hard_max_delta=evaluation_max_action_delta,
            training_max_action_delta=training_max_action_delta,
            evaluation_max_action_delta=evaluation_max_action_delta,
            online_utd=int(utd),
            online_warmup_steps=int(args.online_warmup_steps),
            online_offline_ratio=float(args.offline_ratio),
            online_learning_rates=dict(run["learning_rates"]),
            online_actor_entropy_enabled=not args.disable_online_actor_entropy,
            config={
                **source["config"],
                "backup_entropy": bool(learner.config.backup_entropy),
            },
            dataset=str(dataset.path),
            dataset_sha256=dataset.sha256,
            actor_update_unbounded_action_rate=bool(
                args.unbounded_actor_update_rate
            ),
            learner=learner.state_dict(),
        )
        path = output / f"online_checkpoint_{step:06d}.pt"
        immutable_torch_save(path, checkpoint)
        return path

    def evaluate(step: int, checkpoint: Path) -> None:
        evaluation_dir = output / "rollout_evaluations"
        evaluation_dir.mkdir(parents=True, exist_ok=True)
        report = evaluation_dir / f"eval_{step:06d}.json"
        gif = evaluation_dir / f"eval_{step:06d}_episode0.gif"
        command = [
            sys.executable,
            str(Path(__file__).with_name("evaluate_manisoft_push_offline_kmpc.py")),
            "--checkpoint",
            str(checkpoint),
            "--scenario",
            str(args.scenario.resolve()),
            "--output",
            str(report),
            "--gif",
            str(gif),
            "--episodes",
            str(args.eval_episodes),
            "--steps",
            str(args.episode_steps),
            "--seed",
            str(
                args.seed + 200_000 + step
                if args.eval_seed_base is None
                else args.eval_seed_base
            ),
            "--device",
            args.device,
            "--muscle-torque-scale",
            str(args.muscle_torque_scale),
        ]
        if evaluation_max_action_delta is not None:
            command.extend(
                ["--hard-max-delta", str(evaluation_max_action_delta)]
            )
        if args.synchronize_contact_phase:
            command.append("--synchronize-contact-phase")
        result = subprocess.run(
            command,
            env={**os.environ, "ACMPC_MAIN_REPO": str(MAIN_REPO)},
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            error = evaluation_dir / f"eval_{step:06d}.error.log"
            error.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
            raise RuntimeError(f"Online rollout evaluation failed; see {error}")

    def reset(episode: int) -> tuple[np.ndarray, None, np.ndarray, bool, int | None]:
        rng = np.random.default_rng(args.seed + episode)
        jitter = float(args.jitter_mm) / 1000.0
        target = environment.push_config.target_initial_center.copy()
        goal = environment.push_config.goal_center.copy()
        if jitter:
            target[:2] += rng.uniform(-jitter, jitter, 2)
            goal[:2] += rng.uniform(-jitter, jitter, 2)
        observation, _ = environment.reset(
            seed=args.seed + episode,
            options={
                "route_side": int(args.route_side),
                "target_center": target,
                "goal_center": goal,
            },
        )
        assisted = bool(
            expert is not None
            and (
                episode % args.expert_intervention_period == 0
                if args.expert_intervention_period > 0
                else generator.random() < args.expert_intervention_probability
            )
        )
        takeover_step = (
            int(generator.choice(args.expert_takeover_steps)) if assisted else None
        )
        return observation, None, np.zeros(18, dtype=np.float32), assisted, takeover_step

    observation, previous_object, previous_action, assisted, takeover_step = reset(episode)
    episode_return = 0.0
    episode_length = 0
    episode_collision = False
    episode_ground = False
    episode_success = False
    episode_expert_steps = 0
    expert_active = False
    started = time.time()
    try:
        for local_step in range(1, formal_steps + 1):
            step = starting_online_step + local_step
            state, current_object = task_state(
                observation, environment, previous_object
            )
            if assisted and not expert_active and episode_length == takeover_step:
                expert.align(environment, episode_length)
                expert_active = True
            behavior_source = int(expert_active)
            if expert_active:
                requested, _, _ = expert.action(
                    # RecoveryExpert consumes the 45-D physical state; the
                    # policy observation additionally contains the 17-D task
                    # context appended by task_state().
                    environment, observation[:45], previous_action
                )
                episode_expert_steps += 1
            else:
                state_tensor = torch.as_tensor(
                    state, dtype=torch.float32, device=learner.device
                ).unsqueeze(0)
                previous_tensor = torch.as_tensor(
                    previous_action, dtype=torch.float32, device=learner.device
                ).unsqueeze(0)
                with torch.no_grad():
                    lifted = learner._encode(state_tensor)
                    requested_tensor, _, _ = learner.actor.sample(
                        lifted,
                        deterministic=bool(args.deterministic_collection),
                        previous_action=previous_tensor,
                        generator=learner.training_generator,
                    )
                requested = requested_tensor[0].detach().cpu().numpy().astype(np.float32)
                if args.exploration_noise:
                    requested = requested + generator.normal(
                        0.0, args.exploration_noise, size=requested.shape
                    ).astype(np.float32)
                    requested = np.clip(requested, -ACTION_LIMIT, ACTION_LIMIT)
            warmup_decay = 1.0
            if local_step <= args.online_warmup_steps and not expert_active:
                # The initial policy can leave the expert manifold before it
                # has any representative online replay.  During warmup only,
                # attenuate the *absolute-action delta* as the tip approaches
                # the object, reaching zero at the near threshold.  This is a
                # collection safety gate; it is not part of the learner state
                # or reward and is disabled after warmup.
                tip_object_mm = 1000.0 * float(np.linalg.norm(
                    observation[30:33].astype(np.float32)
                    - environment.target_center.astype(np.float32)
                ))
                warmup_decay = float(np.clip(
                    (tip_object_mm - args.warmup_delta_decay_near_mm)
                    / (args.warmup_delta_decay_far_mm - args.warmup_delta_decay_near_mm),
                    0.0,
                    1.0,
                ))
                requested = previous_action + warmup_decay * (requested - previous_action)
                requested = np.clip(requested, -ACTION_LIMIT, ACTION_LIMIT)
            next_observation, reward, terminated, truncated, info = environment.step(
                requested
            )
            applied = np.asarray(
                info.get("applied_absolute_action", requested), dtype=np.float32
            )
            applied_delta = applied - previous_action
            next_state, _ = task_state(next_observation, environment, current_object)
            _, ground = minimum_clearance(environment)
            if ground and not terminated:
                reward += float(environment.push_config.collision_reward)
                terminated = True
            done = bool(terminated or truncated)
            replay.add(
                state,
                applied,
                float(reward),
                0.0 if done else 1.0,
                next_state,
                previous_action,
                behavior_source,
                episode,
                episode_length,
                takeover_step,
            )
            if local_step <= args.online_warmup_steps:
                # Do not let the first few failure/ground transitions
                # overwrite a useful offline policy before the online replay
                # has a representative mixture of complete episodes.
                metrics = {
                    "warmup": 1.0,
                    "actor_update_applied": 0.0,
                    "actor_frozen": 1.0,
                    "critic_update_applied": 0.0,
                    "offline_batch_fraction": 0.0,
                    "online_batch_fraction": 0.0,
                }
            else:
                metrics = mixed_update(local_step)
            episode_return += float(reward)
            episode_length += 1
            episode_collision |= bool(info.get("collision", False))
            episode_ground |= bool(ground)
            episode_success |= bool(info.get("is_success", False))

            if done:
                append_jsonl(
                    metrics_path,
                    {
                        "kind": "online_episode",
                        "online_step": step,
                        "episode": episode,
                        "episode_return": episode_return,
                        "episode_length": episode_length,
                        "success": episode_success,
                        "assisted": bool(assisted),
                        "expert_takeover_step": takeover_step,
                        "expert_steps": int(episode_expert_steps),
                        "collision": episode_collision,
                        "ground_violation": episode_ground,
                        "goal_distance_m": float(environment.task.goal_distance),
                        "replay_size": len(replay),
                    },
                )
                episode += 1
                observation, previous_object, previous_action, assisted, takeover_step = reset(episode)
                episode_return = 0.0
                episode_length = 0
                episode_collision = False
                episode_ground = False
                episode_success = False
                episode_expert_steps = 0
                expert_active = False
            else:
                observation = next_observation
                previous_object = current_object
                previous_action = applied

            if (
                local_step == 1
                or local_step % args.log_interval == 0
                or local_step == formal_steps
            ):
                row = {
                    "kind": "online_update",
                    "online_step": step,
                    "elapsed_seconds": time.time() - started,
                    "replay_size": len(replay),
                    "configured_offline_fraction": float(args.offline_ratio),
                    "configured_online_fraction": float(1.0 - args.offline_ratio),
                    "requested_applied_max_abs_error": float(
                        np.max(np.abs(requested - applied))
                    ),
                    "warmup_delta_decay": float(warmup_decay),
                    "applied_max_abs_delta": float(
                        np.max(np.abs(applied_delta))
                    ),
                    **metrics,
                }
                append_jsonl(metrics_path, row)
                print(json.dumps(row), flush=True)

            milestone = (
                local_step % args.checkpoint_interval == 0
                or local_step == formal_steps
            )
            if milestone:
                checkpoint = model_checkpoint(step)
                resume_payload = {
                    "kind": "manisoft_push_online_resume_v1",
                    "online_step": step,
                    "source_checkpoint": str(args.checkpoint.resolve()),
                    "model_checkpoint": str(checkpoint),
                    "online_replay": replay.state_dict(),
                    "numpy_rng_state": generator.bit_generator.state,
                    "scenario": str(args.scenario.expanduser().resolve()),
                    "replay_size": len(replay),
                    "episode": episode,
                }
                immutable_torch_save(
                    output / f"online_resume_{step:06d}.pt", resume_payload
                )
                temporary_latest = output / "latest_resume.pt.partial"
                torch.save(resume_payload, temporary_latest)
                os.replace(temporary_latest, output / "latest_resume.pt")
                if not args.smoke and local_step % args.eval_interval == 0:
                    evaluate(step, checkpoint)
    finally:
        environment.close()

    run.update(
        completed=True,
        finished_at=time.time(),
        wall_time_seconds=time.time() - started,
        online_steps_completed=formal_steps,
        cumulative_online_steps_completed=starting_online_step + formal_steps,
        replay_size=len(replay),
        online_episodes_completed=episode,
    )
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
