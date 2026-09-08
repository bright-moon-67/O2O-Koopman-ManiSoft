#!/usr/bin/env python3
"""Collect real reset-to-done recovery rollouts for the ManiSoft push task.

Each attempt first diagnoses a deterministic KMPC rollout.  A recovery rollout
then resets the real simulator with the same geometry, replays the diagnosed
*applied* action prefix, and lets the validated teacher-tracking SAC executor
take over before the diagnosed failure.  Only clean successful recovery
episodes are written as NPZ files; every attempt remains in metadata.json.

No simulator state is spliced and no transition is relabelled.  The saved
``expert_mask`` marks only the executor-controlled suffix, so callers must not
mistake the checkpoint-controlled prefix for expert behavior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import imageio.v2 as imageio  # imported before ManiSoft to match evaluator
import numpy as np
import torch
import yaml


SCRIPT_REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(os.environ.get("ACMPC_MAIN_REPO", SCRIPT_REPO)).resolve()
for candidate in (MAIN_REPO, MAIN_REPO / "manisoft_port", SCRIPT_REPO):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
for candidate in (
    SCRIPT_REPO.parent / "ManiSoft",
    Path("/root/autodl-tmp/ManiSoft"),
    Path("/root/autodl-tmp/ManiSoft/third_party/pyelastica"),
    Path("/root/autodl-tmp/ManiSoft/third_party/liegroups"),
):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

try:
    from stable_baselines3 import SAC
    from stable_baselines3.common.save_util import load_from_pkl
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("stable-baselines3 is required") from exc

import antmaze_ac  # noqa: E402
import antmaze_ac.envs  # noqa: E402
import antmaze_ac.koopman  # noqa: E402
import antmaze_ac.rl  # noqa: E402
import experiments  # noqa: E402

main_experiments = MAIN_REPO / "experiments"
if main_experiments.is_dir() and str(main_experiments) not in experiments.__path__:
    experiments.__path__.append(str(main_experiments))
port_package = MAIN_REPO / "manisoft_port" / "antmaze_ac"
if port_package.is_dir() and str(port_package) not in antmaze_ac.__path__:
    antmaze_ac.__path__.append(str(port_package))
for package, subdir in ((antmaze_ac.koopman, "koopman"), (antmaze_ac.rl, "rl")):
    candidate = port_package / subdir
    if candidate.is_dir() and str(candidate) not in package.__path__:
        package.__path__.append(str(candidate))
task_package = SCRIPT_REPO / "antmaze_ac"
if task_package.is_dir() and str(task_package) not in antmaze_ac.__path__:
    antmaze_ac.__path__.append(str(task_package))
task_env_package = task_package / "envs"
if task_env_package.is_dir() and str(task_env_package) not in antmaze_ac.envs.__path__:
    antmaze_ac.envs.__path__.append(str(task_env_package))

from antmaze_ac.data.wall_route_episodes import WallRouteGeometry  # noqa: E402
from antmaze_ac.envs.manisoft_kinematic_push_env import ManiSoftKinematicPushEnv  # noqa: E402
from antmaze_ac.envs.manisoft_teacher_tracking_sac_env import (  # noqa: E402
    load_smooth_wall_teacher_episode,
)
from antmaze_ac.envs.manisoft_wall_crossing_sac_env import wall_crossing_metrics  # noqa: E402
from antmaze_ac.envs.table_entry_bank import restore_rod_internal_state  # noqa: E402
from evaluate_manisoft_push_offline_kmpc import (  # noqa: E402
    minimum_clearance,
    render_gif,
    task_state,
)
from train_manisoft_push_offline_kmpc import (  # noqa: E402
    ACTION_LIMIT,
    ManiSoftPushOfflineDataset,
    build_learner,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--teacher-task-config", type=Path, required=True)
    parser.add_argument("--teacher-episode", type=Path, required=True)
    parser.add_argument("--expert-model", type=Path, required=True)
    parser.add_argument("--expert-vecnormalize", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes-per-checkpoint", type=int, default=4)
    parser.add_argument("--episode-steps", type=int, default=2000)
    parser.add_argument("--branch-offsets", type=int, nargs="+", default=(100, 50, 25))
    parser.add_argument(
        "--branch-steps",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit takeover steps; useful for recovery-basin diagnostics.",
    )
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--route-side", type=int, choices=(-1, 1), default=None)
    parser.add_argument("--target-jitter", type=float, default=0.005)
    parser.add_argument("--goal-jitter", type=float, default=0.005)
    parser.add_argument("--environment-max-delta", type=float, default=0.1)
    parser.add_argument("--task-muscle-torque-scale", type=float, default=30.0)
    parser.add_argument("--expert-max-delta", type=float, default=0.008)
    parser.add_argument(
        "--expert-to-task-action-scale",
        type=float,
        default=1.5,
        help="Torque-equivalent activation scale: expert torque scale / task torque scale.",
    )
    parser.add_argument("--teacher-residual-action-scale", type=float, default=0.01)
    parser.add_argument("--reference-search-before", type=int, default=150)
    parser.add_argument("--reference-search-after", type=int, default=250)
    parser.add_argument("--expert-device", default="cpu")
    parser.add_argument("--kmpc-device", default="cuda")
    parser.add_argument("--gif-fps", type=int, default=15)
    parser.add_argument("--save-first-success-gif", action="store_true")
    parser.add_argument(
        "--initial-state",
        choices=("natural", "teacher0"),
        default="natural",
        help="teacher0 is a diagnostic control matching the original expert collector.",
    )
    args = parser.parse_args()
    if args.episodes_per_checkpoint < 1 or args.episode_steps < 1:
        parser.error("episode counts and lengths must be positive")
    if not args.branch_offsets or min(args.branch_offsets) < 1:
        parser.error("branch offsets must be positive")
    if args.branch_steps is not None and min(args.branch_steps) < 0:
        parser.error("branch steps must be non-negative")
    if min(args.target_jitter, args.goal_jitter) < 0:
        parser.error("geometry jitter must be non-negative")
    if args.expert_to_task_action_scale <= 0 or args.task_muscle_torque_scale <= 0:
        parser.error("expert-to-task action scale must be positive")
    if not (
        0 < args.expert_max_delta * args.expert_to_task_action_scale
        <= args.environment_max_delta <= ACTION_LIMIT
    ):
        parser.error(
            "require 0 < scaled expert max delta <= environment max delta <= action limit"
        )
    return args


def _load_kmpc(checkpoint_path: Path, device: str, max_delta: float):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    dataset = ManiSoftPushOfflineDataset(Path(payload["dataset"]))
    config_payload = payload["config"]
    implicit_xyz = bool(payload.get("implicit_xyz_ff_centered", False))
    u_ff = None if payload.get("u_ff") is None else np.asarray(payload["u_ff"], np.float32)
    _, _, learner = build_learner(
        payload["method"],
        Path(payload["koopman"]["path"]),
        dataset,
        seed=int(payload["seed"]),
        device=device,
        updates=int(config_payload["offline_updates"]),
        batch_size=int(config_payload["batch_size"]),
        horizon=int(config_payload["kmpc_horizon"]),
        solver_iterations=int(payload["solver_iterations"]),
        ff_centered=bool(payload.get("ff_centered_residual", False)),
        implicit_xyz=implicit_xyz,
        u_ff=u_ff,
        state_center_correction_scale=float(payload.get("state_center_correction_scale") or 0.3),
        action_center_correction_scale=float(payload.get("action_center_correction_scale") or 0.3),
        base_action_r_scale=float(payload.get("base_action_r_scale") or 1.0),
        d_xyz_scale_m=(
            None
            if payload.get("implicit_xyz_d_scale_m") is None
            else np.asarray(payload["implicit_xyz_d_scale_m"], dtype=np.float32)
        ),
        velocity_cost_scale=float(
            payload.get("implicit_xyz_velocity_cost_scale") or 0.05
        ),
        q_log_upper_bound=float(payload.get("implicit_xyz_q_log_upper") or 1.8),
    )
    learner.load_state_dict(payload["learner"], restore_sampling_rng=False)
    learner.actor.eval()
    setter = getattr(learner.actor, "set_max_action_delta", None)
    if callable(setter):
        setter(max_delta)
    return payload, learner


def _rod_arrays(environment: ManiSoftKinematicPushEnv) -> tuple[np.ndarray, np.ndarray]:
    rod = environment.sim._backend._softrobot
    return (
        rod.position_collection.T.astype(np.float64, copy=False),
        rod.velocity_collection.T.astype(np.float64, copy=False),
    )


class RecoveryExpert:
    def __init__(
        self,
        *,
        model_path: Path,
        vecnormalize_path: Path,
        teacher_path: Path,
        teacher_task_path: Path,
        device: str,
        residual_scale: float,
        max_delta: float,
        action_scale: float,
        search_before: int,
        search_after: int,
    ) -> None:
        self.model = SAC.load(str(model_path), device=device, print_system_info=False)
        self.normalizer = load_from_pkl(str(vecnormalize_path))
        self.teacher = load_smooth_wall_teacher_episode(teacher_path)
        task_payload = yaml.safe_load(teacher_task_path.read_text(encoding="utf-8"))
        self.geometry = WallRouteGeometry.from_dict(task_payload["task"])
        self.residual_scale = float(residual_scale)
        self.max_delta = float(max_delta)
        self.action_scale = float(action_scale)
        self.search_before = int(search_before)
        self.search_after = int(search_after)
        self.reference_index = 0

    def align(self, environment: ManiSoftKinematicPushEnv, nominal_step: int) -> dict[str, float]:
        nodes, velocities = _rod_arrays(environment)
        count = self.teacher.transition_count
        lo = max(0, int(nominal_step) - self.search_before)
        hi = min(count, int(nominal_step) + self.search_after + 1)
        candidates = np.arange(lo, hi, dtype=np.int64)
        node_rmse = np.sqrt(np.mean(np.sum(
            (self.teacher.node_positions[candidates] - nodes[None]) ** 2, axis=2
        ), axis=1))
        tip_error = np.linalg.norm(
            self.teacher.node_positions[candidates, -1] - nodes[-1], axis=1
        )
        velocity_rmse = np.sqrt(np.mean(np.sum(
            (self.teacher.node_velocities[candidates] - velocities[None]) ** 2, axis=2
        ), axis=1))
        score = node_rmse / 0.035 + tip_error / 0.025 + 0.20 * velocity_rmse / 0.20
        local = int(np.argmin(score))
        self.reference_index = int(candidates[local])
        return {
            "reference_index": self.reference_index,
            "node_rmse_m": float(node_rmse[local]),
            "tip_error_m": float(tip_error[local]),
            "velocity_rmse_mps": float(velocity_rmse[local]),
            "alignment_score": float(score[local]),
        }

    def _observation(
        self,
        environment: ManiSoftKinematicPushEnv,
        physical_state: np.ndarray,
        previous_action: np.ndarray,
    ) -> np.ndarray:
        teacher = self.teacher
        index = min(self.reference_index, teacher.transition_count)
        action_index = min(index, teacher.transition_count - 1)
        nodes, velocities = _rod_arrays(environment)
        metrics = wall_crossing_metrics(
            self.geometry, nodes, velocities, teacher.route_side
        )
        lookahead = min(index + 15, teacher.transition_count)
        reference_error = teacher.physical_states[index] - physical_state
        lookahead_tip_error = teacher.node_positions[lookahead, -1] - nodes[-1]
        phase = index / teacher.transition_count
        length_scale = max(float(np.linalg.norm(
            self.geometry.target - self.geometry.base
        )), 1e-6)
        clearance_scale = max(self.geometry.arm_radius, 1e-6)
        features = np.asarray(
            (
                float(teacher.route_side),
                metrics.side_gate_margin / length_scale,
                metrics.tip_beyond_distance / length_scale,
                metrics.threading_score,
                metrics.distal_crossed_fraction,
                metrics.wall_clearance / clearance_scale,
                metrics.ground_clearance / clearance_scale,
                metrics.tip_speed / 0.30,
            ),
            dtype=np.float32,
        )
        observation = np.concatenate(
            (
                np.asarray(physical_state, np.float32),
                np.asarray(previous_action / self.action_scale, np.float32),
                np.asarray(reference_error, np.float32),
                np.asarray(lookahead_tip_error, np.float32),
                teacher.actions[action_index] / ACTION_LIMIT,
                np.asarray((phase, 1.0 - phase), np.float32),
                features,
            )
        ).astype(np.float32)
        if observation.shape != (139,) or not np.isfinite(observation).all():
            raise RuntimeError(f"invalid expert observation {observation.shape}")
        return observation

    def action(
        self,
        environment: ManiSoftKinematicPushEnv,
        physical_state: np.ndarray,
        previous_action: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        index = min(self.reference_index, self.teacher.transition_count - 1)
        observation = self._observation(environment, physical_state, previous_action)
        model_observation = observation[None]
        if bool(self.normalizer.norm_obs):
            model_observation = self.normalizer.normalize_obs(model_observation)
        with torch.no_grad():
            normalized, _ = self.model.predict(model_observation, deterministic=True)
        expert_requested = self.teacher.actions[index] + self.residual_scale * np.asarray(
            normalized[0], dtype=np.float32
        )
        requested = self.action_scale * expert_requested
        applied = previous_action + np.clip(
            requested - previous_action,
            -self.action_scale * self.max_delta,
            self.action_scale * self.max_delta,
        )
        applied = np.clip(applied, -ACTION_LIMIT, ACTION_LIMIT).astype(np.float32)
        used_index = self.reference_index
        self.reference_index = min(
            self.reference_index + 1, self.teacher.transition_count
        )
        return applied, np.asarray(normalized[0], np.float32), used_index


def _initial_geometry(
    environment: ManiSoftKinematicPushEnv,
    *,
    seed: int,
    target_jitter: float,
    goal_jitter: float,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    target = environment.push_config.target_initial_center.copy()
    goal = environment.push_config.goal_center.copy()
    target[:2] += rng.uniform(-target_jitter, target_jitter, 2)
    goal[:2] += rng.uniform(-goal_jitter, goal_jitter, 2)
    return target, goal


def _reset_environment(
    environment: ManiSoftKinematicPushEnv,
    *,
    seed: int,
    route_side: int,
    target: np.ndarray,
    goal: np.ndarray,
    initial_state: str,
    teacher,
) -> np.ndarray:
    physical, _ = environment.reset(
        seed=seed,
        options={"route_side": route_side, "target_center": target, "goal_center": goal},
    )
    if initial_state == "natural":
        return np.asarray(physical, np.float32)
    rod = environment.sim._backend._softrobot
    rod.position_collection[...] = teacher.node_positions[0].T
    rod.velocity_collection[...] = teacher.node_velocities[0].T
    rod.director_collection[...] = teacher.element_directors[0].transpose(1, 2, 0)
    rod.omega_collection[...] = teacher.element_omegas[0].T
    restore_rod_internal_state(rod, teacher.rod_internal_states[0])
    environment._previous_applied_action.fill(0.0)
    environment.muscle.set_activation(np.zeros((6, 3), dtype=np.float32))
    physical = np.asarray(environment._physical_state(), dtype=np.float32)
    mismatch = float(np.max(np.abs(physical - teacher.physical_states[0])))
    if mismatch > 5e-4:
        raise RuntimeError(f"teacher0 restore mismatch: {mismatch:.3e}")
    environment.task.reset(
        environment._tip_position(physical),
        route_side=route_side,
        rng=environment.np_random,
        target_center=target,
        goal_center=goal,
    )
    environment._last_observation = physical.copy()
    environment.target_tip = environment.active_target_tip.copy()
    environment.previous_distance = float(np.linalg.norm(
        environment._tip_position(physical) - environment.task.active_tip_target
    ))
    environment.target_scale = max(
        environment.previous_distance, np.finfo(np.float32).eps
    )
    environment.step_count = 0
    environment.success_count = 0
    return physical


def _kmpc_action(learner, state: np.ndarray, previous_action: np.ndarray) -> np.ndarray:
    state_tensor = torch.as_tensor(
        state, dtype=torch.float32, device=learner.device
    ).unsqueeze(0)
    previous_tensor = torch.as_tensor(
        previous_action, dtype=torch.float32, device=learner.device
    ).unsqueeze(0)
    with torch.no_grad():
        lifted = learner._encode(state_tensor)
        action, _, _ = learner.actor.sample(
            lifted, deterministic=True, previous_action=previous_tensor
        )
    return action[0].detach().cpu().numpy().astype(np.float32)


def _step(
    environment: ManiSoftKinematicPushEnv,
    requested: np.ndarray,
) -> tuple[np.ndarray, float, bool, bool, dict[str, Any], bool, float]:
    observation, reward, terminated, truncated, info = environment.step(requested)
    clearance, ground = minimum_clearance(environment)
    if ground and not terminated:
        reward += float(environment.push_config.collision_reward)
        terminated = True
        info = {**info, "ground_violation": True}
    return observation, float(reward), bool(terminated), bool(truncated), info, ground, clearance


def _diagnose(
    *,
    scenario: Path,
    learner,
    seed: int,
    route_side: int,
    target: np.ndarray,
    goal: np.ndarray,
    steps: int,
    max_delta: float,
    initial_state: str,
    teacher,
    muscle_torque_scale: float,
) -> dict[str, Any]:
    environment = ManiSoftKinematicPushEnv(
        scenario,
        episode_steps=steps,
        absolute_action_limit=ACTION_LIMIT,
        max_action_delta=max_delta,
        muscle_torque_scale=muscle_torque_scale,
        synchronize_contact_phase=True,
    )
    applied_actions: list[np.ndarray] = []
    states: list[np.ndarray] = []
    objects: list[np.ndarray] = []
    rewards: list[float] = []
    clearances: list[float] = []
    try:
        physical = _reset_environment(
            environment, seed=seed, route_side=route_side, target=target,
            goal=goal, initial_state=initial_state, teacher=teacher,
        )
        previous_object = None
        previous_action = np.zeros(18, np.float32)
        success = collision = ground = timeout = False
        for _ in range(steps):
            state, current_object = task_state(physical, environment, previous_object)
            requested = _kmpc_action(learner, state, previous_action)
            states.append(state.copy())
            objects.append(current_object.copy())
            physical, reward, terminated, truncated, info, ground_now, clearance = _step(
                environment, requested
            )
            applied = np.asarray(
                info.get("applied_absolute_action", requested), np.float32
            ).copy()
            applied_actions.append(applied)
            rewards.append(reward)
            clearances.append(clearance)
            previous_object = current_object
            previous_action = applied
            success = success or bool(info.get("is_success", False))
            collision = collision or bool(info.get("collision", False))
            ground = ground or ground_now
            timeout = timeout or truncated
            if terminated or truncated:
                break
        reason = (
            "success" if success else "collision" if collision else
            "ground_violation" if ground else "timeout" if timeout else "failure"
        )
        return {
            "actions": np.asarray(applied_actions, np.float32),
            "states": np.asarray(states, np.float32),
            "objects": np.asarray(objects, np.float32),
            "rewards": np.asarray(rewards, np.float32),
            "clearances": np.asarray(clearances, np.float32),
            "reason": reason,
            "success": success,
            "collision": collision,
            "ground_violation": ground,
            "timeout": timeout,
            "steps": len(applied_actions),
            "return": float(np.sum(rewards)),
            "final_goal_distance_m": float(environment.task.goal_distance),
            "minimum_wall_clearance_m": float(np.min(clearances)),
        }
    finally:
        environment.close()


def _recovery_rollout(
    *,
    scenario: Path,
    expert: RecoveryExpert,
    diagnostic: dict[str, Any],
    seed: int,
    route_side: int,
    target: np.ndarray,
    goal: np.ndarray,
    branch_step: int,
    steps: int,
    max_delta: float,
    initial_state: str,
    muscle_torque_scale: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any], list[tuple[np.ndarray, np.ndarray]]]:
    environment = ManiSoftKinematicPushEnv(
        scenario,
        episode_steps=steps,
        absolute_action_limit=ACTION_LIMIT,
        max_action_delta=max_delta,
        muscle_torque_scale=muscle_torque_scale,
        synchronize_contact_phase=True,
    )
    keys = (
        "observations", "next_observations", "policy_actions", "actions",
        "rewards", "terminals", "timeouts", "object_centers",
        "next_object_centers", "wall_clearance", "goal_distance",
        "collisions", "ground_violations", "successes", "behavior_source",
        "expert_mask", "reference_index",
        "expert_normalized_action",
    )
    rows: dict[str, list[Any]] = {key: [] for key in keys}
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        physical = _reset_environment(
            environment, seed=seed, route_side=route_side, target=target,
            goal=goal, initial_state=initial_state, teacher=expert.teacher,
        )
        previous_object = None
        previous_action = np.zeros(18, np.float32)
        total_return = 0.0
        success = collision = ground = timeout = False
        alignment: dict[str, float] | None = None
        replay_state_error = replay_object_error = 0.0
        for step in range(steps):
            state, current_object = task_state(physical, environment, previous_object)
            if step == branch_step:
                replay_state_error = float(np.max(np.abs(
                    state[:45] - diagnostic["states"][step, :45]
                )))
                replay_object_error = float(np.max(np.abs(
                    current_object - diagnostic["objects"][step]
                )))
                alignment = expert.align(environment, step)
            if step < branch_step:
                requested = diagnostic["actions"][step].copy()
                expert_normalized = np.zeros(18, dtype=np.float32)
                source = 0
                reference_index = -1
            else:
                requested, expert_normalized, reference_index = expert.action(
                    environment, physical, previous_action
                )
                source = 1
            next_physical, reward, terminated, truncated, info, ground_now, clearance = _step(
                environment, requested
            )
            applied = np.asarray(
                info.get("applied_absolute_action", requested), np.float32
            ).copy()
            next_state, next_object = task_state(
                next_physical, environment, current_object
            )
            rows["observations"].append(state.copy())
            rows["next_observations"].append(next_state.copy())
            # ``policy_actions`` stays in one coordinate for the whole episode:
            # the 18-D absolute command presented to the task environment.
            rows["policy_actions"].append(requested.copy())
            rows["actions"].append(applied)
            rows["rewards"].append(reward)
            rows["terminals"].append(float(terminated))
            rows["timeouts"].append(float(truncated))
            rows["object_centers"].append(current_object.copy())
            rows["next_object_centers"].append(next_object.copy())
            rows["wall_clearance"].append(clearance)
            rows["goal_distance"].append(float(environment.task.goal_distance))
            rows["collisions"].append(bool(info.get("collision", False)))
            rows["ground_violations"].append(ground_now)
            rows["successes"].append(bool(info.get("is_success", False)))
            rows["behavior_source"].append(source)
            rows["expert_mask"].append(float(source == 1))
            rows["reference_index"].append(reference_index)
            rows["expert_normalized_action"].append(expert_normalized.copy())
            frames.append((environment._arm_nodes().copy(), environment.target_center.copy()))
            total_return += reward
            success = success or bool(info.get("is_success", False))
            collision = collision or bool(info.get("collision", False))
            ground = ground or ground_now
            timeout = timeout or truncated
            previous_object = current_object
            previous_action = applied
            physical = next_physical
            if terminated or truncated:
                break
        reason = (
            "success" if success else "collision" if collision else
            "ground_violation" if ground else "timeout" if timeout else "failure"
        )
        arrays = {
            key: np.asarray(value, dtype=(
                np.int8 if key == "behavior_source" else
                np.int32 if key == "reference_index" else
                np.bool_ if key in {"collisions", "ground_violations", "successes"} else
                np.float32
            ))
            for key, value in rows.items()
        }
        report: dict[str, Any] = {
            "steps": int(len(rows["rewards"])),
            "branch_step": int(branch_step),
            "recovery_steps": int(len(rows["rewards"]) - branch_step),
            "return": float(total_return),
            "success": success,
            "collision": collision,
            "ground_violation": ground,
            "timeout": timeout,
            "termination_reason": reason,
            "final_goal_distance_m": float(environment.task.goal_distance),
            "minimum_wall_clearance_m": float(np.min(rows["wall_clearance"])),
            "prefix_replay_max_state_error": replay_state_error,
            "prefix_replay_max_object_error": replay_object_error,
            "alignment": alignment,
        }
        return arrays, report, frames
    finally:
        environment.close()


def main() -> None:
    args = parse_args()
    paths = [
        *args.checkpoints, args.scenario, args.teacher_task_config,
        args.teacher_episode, args.expert_model, args.expert_vecnormalize,
    ]
    paths = [path.expanduser().resolve() for path in paths]
    checkpoint_paths = paths[: len(args.checkpoints)]
    scenario, teacher_task, teacher_episode, expert_model, expert_norm = paths[len(args.checkpoints):]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    scenario_payload = yaml.safe_load(scenario.read_text(encoding="utf-8"))
    expert = RecoveryExpert(
        model_path=expert_model,
        vecnormalize_path=expert_norm,
        teacher_path=teacher_episode,
        teacher_task_path=teacher_task,
        device=args.expert_device,
        residual_scale=args.teacher_residual_action_scale,
        max_delta=args.expert_max_delta,
        action_scale=args.expert_to_task_action_scale,
        search_before=args.reference_search_before,
        search_after=args.reference_search_after,
    )
    route_side = expert.teacher.route_side if args.route_side is None else args.route_side
    attempts: list[dict[str, Any]] = []
    saved = 0
    gif_written = False
    for checkpoint_index, checkpoint_path in enumerate(checkpoint_paths):
        checkpoint_payload, learner = _load_kmpc(
            checkpoint_path, args.kmpc_device, args.environment_max_delta
        )
        checkpoint_update = int(checkpoint_payload.get("update", checkpoint_payload.get("updates", 0)))
        for episode in range(args.episodes_per_checkpoint):
            episode_seed = int(args.seed + checkpoint_index * 100003 + episode * 101)
            probe = ManiSoftKinematicPushEnv(
                scenario, episode_steps=1,
                muscle_torque_scale=args.task_muscle_torque_scale,
            )
            try:
                target, goal = _initial_geometry(
                    probe, seed=episode_seed,
                    target_jitter=args.target_jitter,
                    goal_jitter=args.goal_jitter,
                )
            finally:
                probe.close()
            diagnostic = _diagnose(
                scenario=scenario, learner=learner, seed=episode_seed,
                route_side=route_side, target=target, goal=goal,
                steps=args.episode_steps, max_delta=args.environment_max_delta,
                initial_state=args.initial_state, teacher=expert.teacher,
                muscle_torque_scale=args.task_muscle_torque_scale,
            )
            diagnostic_report = {
                key: value for key, value in diagnostic.items()
                if key not in {"actions", "states", "objects", "rewards", "clearances"}
            }
            base = {
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "checkpoint_update": checkpoint_update,
                "episode": episode,
                "seed": episode_seed,
                "route_side": route_side,
                "target_initial_center": target.tolist(),
                "goal_center": goal.tolist(),
                "diagnostic": diagnostic_report,
            }
            print(json.dumps({**base, "kind": "diagnostic"}, sort_keys=True), flush=True)
            if diagnostic["success"]:
                attempts.append({**base, "skipped": "diagnostic_already_successful"})
                continue
            if args.branch_steps is None:
                branches = sorted({
                    max(0, int(diagnostic["steps"]) - int(offset))
                    for offset in args.branch_offsets
                    if int(diagnostic["steps"]) - int(offset) >= 0
                })
            else:
                branches = sorted({
                    int(step) for step in args.branch_steps
                    if int(step) < int(diagnostic["steps"])
                })
            for branch_step in branches:
                arrays, recovery, frames = _recovery_rollout(
                    scenario=scenario, expert=expert, diagnostic=diagnostic,
                    seed=episode_seed, route_side=route_side,
                    target=target, goal=goal, branch_step=branch_step,
                    steps=args.episode_steps,
                    max_delta=args.environment_max_delta,
                    initial_state=args.initial_state,
                    muscle_torque_scale=args.task_muscle_torque_scale,
                )
                report = {**base, "recovery": recovery}
                attempts.append(report)
                print(json.dumps({**report, "kind": "recovery"}, sort_keys=True), flush=True)
                clean_success = (
                    recovery["success"] and not recovery["collision"]
                    and not recovery["ground_violation"]
                )
                if not clean_success:
                    continue
                arrays["episode_id"] = np.full(len(arrays["rewards"]), saved, np.int64)
                arrays["step_indices"] = np.arange(len(arrays["rewards"]), dtype=np.int32)
                arrays["recovery_start_step"] = np.full(
                    len(arrays["rewards"]), branch_step, np.int32
                )
                arrays["source_checkpoint_update"] = np.full(
                    len(arrays["rewards"]), checkpoint_update, np.int32
                )
                arrays["target_initial_center"] = np.repeat(
                    target[None].astype(np.float32), len(arrays["rewards"]), axis=0
                )
                arrays["goal_center"] = np.repeat(
                    goal[None].astype(np.float32), len(arrays["rewards"]), axis=0
                )
                episode_path = output / f"recovery_episode_{saved:04d}.npz"
                np.savez_compressed(episode_path, **arrays)
                if args.save_first_success_gif and not gif_written:
                    stride = max(1, len(frames) // 180)
                    selected = frames[::stride]
                    if selected[-1] is not frames[-1]:
                        selected.append(frames[-1])
                    render_gif(
                        output / "recovery_episode_0000.gif", selected,
                        scenario_payload, target, goal, args.gif_fps,
                    )
                    gif_written = True
                saved += 1
    metadata = {
        "schema_version": 1,
        "kind": "manisoft_kmpc_expert_intervention_recovery_rollouts",
        "collection_policy": "same-seed applied-action prefix replay then expert takeover",
        "episode_boundary_policy": "real simulator reset to environment done",
        "saved_success_only": True,
        "saved_success_episodes": saved,
        "attempt_count": len(attempts),
        "transitions": int(sum(
            item["recovery"]["steps"] for item in attempts
            if item.get("recovery", {}).get("success", False)
            and not item["recovery"]["collision"]
            and not item["recovery"]["ground_violation"]
        )),
        "checkpoints": [str(path) for path in checkpoint_paths],
        "checkpoint_sha256": [_sha256(path) for path in checkpoint_paths],
        "scenario": str(scenario),
        "scenario_sha256": _sha256(scenario),
        "teacher_task_config": str(teacher_task),
        "teacher_episode": str(teacher_episode),
        "expert_model": str(expert_model),
        "expert_model_sha256": _sha256(expert_model),
        "expert_vecnormalize": str(expert_norm),
        "expert_vecnormalize_sha256": _sha256(expert_norm),
        "branch_offsets": list(args.branch_offsets),
        "branch_steps": args.branch_steps,
        "episodes_per_checkpoint": args.episodes_per_checkpoint,
        "episode_steps": args.episode_steps,
        "route_side": route_side,
        "target_xy_jitter_m": args.target_jitter,
        "goal_xy_jitter_m": args.goal_jitter,
        "environment_max_delta": args.environment_max_delta,
        "task_muscle_torque_scale": args.task_muscle_torque_scale,
        "expert_max_delta": args.expert_max_delta,
        "expert_to_task_action_scale": args.expert_to_task_action_scale,
        "scaled_expert_max_delta": (
            args.expert_max_delta * args.expert_to_task_action_scale
        ),
        "teacher_residual_action_scale": args.teacher_residual_action_scale,
        "initial_state": args.initial_state,
        "attempts": attempts,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "attempts": len(attempts),
        "saved_success_episodes": saved,
        "output": str(output),
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
