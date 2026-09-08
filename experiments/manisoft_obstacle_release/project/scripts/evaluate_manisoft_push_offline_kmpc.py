#!/usr/bin/env python3
"""Evaluate one push KMPC checkpoint with two real ManiSoft rollouts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import yaml


SCRIPT_REPO = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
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

import antmaze_ac  # noqa: E402

port_package = MAIN_REPO / "manisoft_port" / "antmaze_ac"
if port_package.is_dir() and str(port_package) not in antmaze_ac.__path__:
    antmaze_ac.__path__.append(str(port_package))
task_packages = (
    SCRIPT_REPO / "antmaze_ac",
    SCRIPT_REPO / "manisoft_wall_bypass_sac" / "AC-MPC" / "antmaze_ac",
)
for task_package in task_packages:
    if task_package.is_dir() and str(task_package) not in antmaze_ac.__path__:
        antmaze_ac.__path__.append(str(task_package))

import antmaze_ac.envs  # noqa: E402
import antmaze_ac.koopman  # noqa: E402
import antmaze_ac.rl  # noqa: E402
import experiments  # noqa: E402

main_experiments = MAIN_REPO / "experiments"
if main_experiments.is_dir() and str(main_experiments) not in experiments.__path__:
    experiments.__path__.append(str(main_experiments))
for package, subdir in (
    (antmaze_ac.koopman, "koopman"),
    (antmaze_ac.rl, "rl"),
):
    port_subpackage = port_package / subdir
    if port_subpackage.is_dir() and str(port_subpackage) not in package.__path__:
        package.__path__.append(str(port_subpackage))

for task_package in task_packages:
    task_env_package = task_package / "envs"
    if (
        task_env_package.is_dir()
        and str(task_env_package) not in antmaze_ac.envs.__path__
    ):
        # The task repository carries the torque-scale-aware tracking base as
        # well as the push environment.  Put the pair ahead of the legacy
        # manisoft_port environment package so relative imports cannot mix
        # two incompatible generations of these modules.
        antmaze_ac.envs.__path__.insert(0, str(task_env_package))

# Import the evaluator's matching training implementation, not an older
# same-named entry point from MAIN_REPO.
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from antmaze_ac.envs.kinematic_push_task import segment_aabb_distance  # noqa: E402
from antmaze_ac.envs.manisoft_kinematic_push_env import (  # noqa: E402
    ManiSoftKinematicPushEnv,
)

from train_manisoft_push_offline_kmpc import (  # noqa: E402
    ACTION_LIMIT,
    ManiSoftPushOfflineDataset,
    build_learner,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gif", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--allow-dense-eval", action="store_true")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=5007)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoothness-weight", type=float, default=0.0)
    parser.add_argument(
        "--hard-max-delta",
        type=float,
        default=None,
        help="Optional physical per-actuator bound on |u_t-u_{t-1}|.",
    )
    parser.add_argument(
        "--environment-hard-max-delta",
        type=float,
        default=None,
        help="Execution-only action-rate limit; does not alter actor samples.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="Optional deployment-only warmup action gate duration.",
    )
    parser.add_argument("--warmup-delta-decay-near-mm", type=float, default=100.0)
    parser.add_argument("--warmup-delta-decay-far-mm", type=float, default=300.0)
    parser.add_argument("--gif-fps", type=int, default=15)
    parser.add_argument(
        "--muscle-torque-scale",
        type=float,
        default=30.0,
        help="Task actuator scale; the default preserves legacy evaluations.",
    )
    parser.add_argument("--synchronize-contact-phase", action="store_true")
    return parser.parse_args()


def task_state(
    observation: np.ndarray,
    environment: ManiSoftKinematicPushEnv,
    previous_object: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    object_center = environment.target_center.astype(np.float32)
    tip = observation[30:33].astype(np.float32)
    velocity = (
        np.zeros(3, dtype=np.float32)
        if previous_object is None
        else (object_center - previous_object) / 0.02
    )
    distance = np.asarray([np.linalg.norm(tip - object_center)], dtype=np.float32)
    contact = np.asarray(
        [float(environment.task.contact_locked)], dtype=np.float32
    )
    state = np.concatenate(
        (
            observation.astype(np.float32),
            environment.push_config.obstacle_minimum.astype(np.float32),
            environment.push_config.obstacle_maximum.astype(np.float32),
            environment.goal_center.astype(np.float32),
            object_center,
            velocity,
            distance,
            contact,
        )
    )
    if state.shape != (62,):
        raise RuntimeError(f"Unexpected policy state shape {state.shape}")
    return state, object_center.copy()


def minimum_clearance(environment: ManiSoftKinematicPushEnv) -> tuple[float, bool]:
    nodes = environment._arm_nodes().astype(np.float64)
    config = environment.push_config
    clearance = min(
        segment_aabb_distance(
            left,
            right,
            config.obstacle_minimum,
            config.obstacle_maximum,
        )
        for left, right in zip(nodes[:-1], nodes[1:], strict=True)
    ) - config.arm_radius
    # The robot base is mounted outside the finite tabletop footprint.  A
    # global z floor would therefore reject valid base-side deformation and
    # duplicate the task's finite capsule-vs-table collision test.
    ground = bool(environment.task.table_collision(nodes))
    return float(clearance), ground


def display_model(
    scenario: dict[str, Any], target: np.ndarray, goal: np.ndarray
) -> tuple[mujoco.MjModel, mujoco.MjData, int]:
    task = scenario["task"]
    visual = scenario.get("visualization", {})
    obstacle_minimum = np.asarray(task["obstacle"]["minimum"], dtype=np.float64)
    obstacle_maximum = np.asarray(task["obstacle"]["maximum"], dtype=np.float64)
    wall_center = 0.5 * (obstacle_minimum + obstacle_maximum)
    wall_half = 0.5 * (obstacle_maximum - obstacle_minimum)
    table = visual.get(
        "table",
        {"center": [0.0, 0.59, 0.0925], "size": [0.48, 0.20, 0.018], "rgba": [0.095, 0.105, 0.12, 1]},
    )
    table_center = np.asarray(table["center"], dtype=np.float64)
    table_half = 0.5 * np.asarray(table["size"], dtype=np.float64)
    wall_rgba = visual.get("obstacle", {}).get("rgba", [0.56, 0.60, 0.64, 1])
    table_rgba = table.get("rgba", [0.095, 0.105, 0.12, 1])
    target_rgba = visual.get("target", {}).get("rgba", [0.94, 0.47, 0.055, 1])
    goal_rgba = visual.get("goal", {}).get("rgba", [0.08, 0.86, 0.93, 0.72])
    cube_half = 0.5 * np.asarray(task["target"]["size"], dtype=np.float64)
    goal_radius = float(task["goal_radius"])
    # Visualization only: center tolerance plus target's horizontal
    # circumscribed radius. The task success logic remains center-based.
    target_size_xy = np.asarray(task["target"]["size"], dtype=np.float64)[:2]
    goal_visual_radius = goal_radius + 0.5 * float(np.linalg.norm(target_size_xy))

    def values(array: Any) -> str:
        return " ".join(map(str, array))

    xml = f"""
<mujoco model="push_kmpc_eval">
 <option timestep="0.001"/><statistic center="0 0.40 0.32" extent="1.08"/>
 <visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096" offsamples="4"/></visual>
 <asset><texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.38 0.50" rgb2="0.90 0.92 0.94" width="512" height="3072"/><texture name="floor" type="2d" builtin="checker" rgb1="0.31 0.32 0.33" rgb2="0.35 0.36 0.37" width="512" height="512"/><material name="floor_mat" texture="floor" texrepeat="7 7" texuniform="true"/></asset>
 <worldbody>
  <light directional="true" pos="-0.8 -0.7 2.4" dir="0.35 0.45 -1"/><geom type="plane" size="1.4 1.4 0.1" material="floor_mat"/>
  <geom type="box" pos="{values(wall_center)}" size="{values(wall_half)}" rgba="{values(wall_rgba)}"/>
  <geom type="cylinder" pos="0 0 0.018" size="0.075 0.018" rgba="0.09 0.105 0.12 1"/>
  <geom type="box" pos="{values(table_center)}" size="{values(table_half)}" rgba="{values(table_rgba)}"/>
  <geom name="goal" type="cylinder" pos="{goal[0]} {goal[1]} {task['table']['surface_z'] + 0.001}" size="{goal_visual_radius} 0.001" rgba="{values(goal_rgba)}" contype="0" conaffinity="0"/>
  <body name="cube" mocap="true" pos="{values(target)}"><geom type="box" size="{values(cube_half)}" rgba="{values(target_rgba)}" contype="0" conaffinity="0"/></body>
 </worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    return model, data, int(model.body_mocapid[body])


def render_gif(
    path: Path,
    frames: list[tuple[np.ndarray, np.ndarray]],
    scenario: dict[str, Any],
    target: np.ndarray,
    goal: np.ndarray,
    fps: int,
) -> None:
    model, data, mocap = display_model(scenario, target, goal)
    renderer = mujoco.Renderer(model, height=720, width=960)
    camera_config = scenario.get("visualization", {}).get("camera", {})
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = camera_config.get("lookat", [-0.04, 0.39, 0.34])
    camera.distance = float(camera_config.get("distance", 1.46))
    camera.azimuth = float(camera_config.get("azimuth", 155.0))
    camera.elevation = float(camera_config.get("elevation", -24.0))
    arm_colors = scenario.get("visualization", {}).get("softrobot", {}).get(
        "alternating_rgba",
        [[0.16, 0.18, 0.20, 1.0], [0.25, 0.27, 0.29, 1.0]],
    )
    radius = float(scenario["task"]["collision"]["arm_radius"])
    writer = imageio.get_writer(
        path, format="GIF", mode="I", duration=1.0 / float(fps)
    )
    try:
        for nodes, cube in frames:
            data.mocap_pos[mocap] = cube
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            first = int(renderer.scene.ngeom)
            positions = np.asarray(nodes, dtype=np.float64)
            for start, end in zip(positions[:-1], positions[1:], strict=True):
                index = int(renderer.scene.ngeom)
                if index >= int(renderer.scene.maxgeom):
                    raise RuntimeError("MuJoCo render scene has no free custom geoms")
                mujoco.mjv_initGeom(
                    renderer.scene.geoms[index],
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    np.zeros(3, dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                    np.eye(3, dtype=np.float64).reshape(-1),
                    np.asarray(arm_colors[0], dtype=np.float32),
                )
                mujoco.mjv_connector(
                    renderer.scene.geoms[index],
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    radius,
                    start,
                    end,
                )
                renderer.scene.ngeom += 1
            for index in range(first, int(renderer.scene.ngeom)):
                renderer.scene.geoms[index].rgba[:] = arm_colors[(index - first) % 2]
                renderer.scene.geoms[index].specular = 0.62
            writer.append_data(renderer.render())
    finally:
        renderer.close()
        writer.close()


def main() -> None:
    args = parse_args()
    if not args.allow_dense_eval and args.episodes != 2:
        raise ValueError("Formal evaluation requires exactly two episodes")
    if args.episodes <= 0:
        raise ValueError("Evaluation episode count must be positive")
    if args.warmup_steps < 0:
        raise ValueError("warmup-steps must be non-negative")
    if args.warmup_delta_decay_near_mm < 0:
        raise ValueError("warmup-delta-decay-near-mm must be non-negative")
    if args.warmup_delta_decay_far_mm <= args.warmup_delta_decay_near_mm:
        raise ValueError("warmup-delta-decay-far-mm must exceed near-mm")
    if args.muscle_torque_scale <= 0:
        raise ValueError("muscle-torque-scale must be positive")
    checkpoint = torch.load(
        args.checkpoint.expanduser().resolve(), map_location="cpu", weights_only=False
    )
    config_payload = checkpoint["config"]
    discount = float(config_payload.get("discount", 0.99))
    dataset = ManiSoftPushOfflineDataset(
        Path(checkpoint["dataset"]), gamma=discount
    )
    ff_centered = bool(checkpoint.get("ff_centered_residual", False))
    nominal_cancelled_qp = bool(
        checkpoint.get("nominal_cancelled_qp", False)
    )
    u_ff = None if checkpoint.get("u_ff") is None else np.asarray(checkpoint["u_ff"], dtype=np.float32)
    config, _, learner = build_learner(
        checkpoint["method"],
        Path(checkpoint["koopman"]["path"]),
        dataset,
        seed=int(checkpoint["seed"]),
        device=args.device,
        updates=int(config_payload["offline_updates"]),
        batch_size=int(config_payload["batch_size"]),
        horizon=int(config_payload["kmpc_horizon"]),
        solver_iterations=int(checkpoint["solver_iterations"]),
        discount=discount,
        ff_centered=ff_centered,
        nominal_cancelled_qp=nominal_cancelled_qp,
        u_ff=u_ff,
        state_center_correction_scale=float(checkpoint.get("state_center_correction_scale") or 0.3),
        action_center_correction_scale=float(checkpoint.get("action_center_correction_scale") or 0.3),
        base_action_r_scale=float(checkpoint.get("base_action_r_scale") or 1.0),
        qp_linear_scale=float(checkpoint.get("qp_linear_scale") or 0.3),
    )
    learner.load_state_dict(checkpoint["learner"], restore_sampling_rng=False)
    learner.actor.eval()
    if args.smoothness_weight < 0:
        raise ValueError("smoothness weight must be non-negative")
    if args.hard_max_delta is not None and not 0 < args.hard_max_delta <= ACTION_LIMIT:
        raise ValueError("hard max delta must lie in (0, action limit]")
    if args.environment_hard_max_delta is not None and not (
        0 < args.environment_hard_max_delta <= ACTION_LIMIT
    ):
        raise ValueError("environment hard max delta must lie in (0, action limit]")
    set_max_action_delta = getattr(learner.actor, "set_max_action_delta", None)
    if callable(set_max_action_delta):
        set_max_action_delta(args.hard_max_delta)
    # Evaluation-only engineering ablation: keep u_{t-1} inside KMPC without
    # changing the task state or critic input dimensions.
    if hasattr(learner.actor.controller, "smoothness_weight"):
        learner.actor.controller.smoothness_weight = float(args.smoothness_weight)
    scenario_path = args.scenario.expanduser().resolve()
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.gif.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or args.gif.exists():
        raise FileExistsError("Refusing to overwrite rollout output")

    rows: list[dict[str, Any]] = []
    gif_frames: list[tuple[np.ndarray, np.ndarray]] = []
    gif_target = gif_goal = None
    for episode in range(args.episodes):
        environment_delta = (
            args.environment_hard_max_delta
            if args.environment_hard_max_delta is not None
            else args.hard_max_delta
        )
        environment = ManiSoftKinematicPushEnv(
            scenario_path,
            episode_steps=args.steps,
            absolute_action_limit=ACTION_LIMIT,
            max_action_delta=environment_delta,
            muscle_torque_scale=args.muscle_torque_scale,
            synchronize_contact_phase=args.synchronize_contact_phase,
        )
        try:
            rng = np.random.default_rng(args.seed + episode)
            target = environment.push_config.target_initial_center.copy()
            goal = environment.push_config.goal_center.copy()
            target[:2] += rng.uniform(-0.005, 0.005, 2)
            goal[:2] += rng.uniform(-0.005, 0.005, 2)
            observation, _ = environment.reset(
                seed=args.seed + episode,
                options={
                    "route_side": -1 if episode % 2 == 0 else 1,
                    "target_center": target,
                    "goal_center": goal,
                },
            )
            previous_object = None
            initial_goal_distance = float(environment.task.goal_distance)
            minimum_goal_distance = initial_goal_distance
            contact_event_count = 0
            previous_action = torch.zeros(
                (1, 18), dtype=torch.float32, device=learner.device
            )
            action_deltas: list[np.ndarray] = []
            warmup_decays: list[float] = []
            episode_frames: list[tuple[np.ndarray, np.ndarray]] = []
            total_return = 0.0
            wall_clearance = float("inf")
            success = collision = ground = False
            truncated = False
            for step in range(args.steps):
                state, current_object = task_state(
                    observation, environment, previous_object
                )
                state_tensor = torch.as_tensor(
                    state, dtype=torch.float32, device=learner.device
                ).unsqueeze(0)
                lifted = learner._encode(state_tensor)
                action_tensor, _, _ = learner.actor.sample(
                    lifted, deterministic=True, previous_action=previous_action
                )
                requested_action = action_tensor[0].detach().cpu().numpy().astype(np.float32)
                previous_action_np = previous_action[0].detach().cpu().numpy()
                warmup_decay = 1.0
                if step < args.warmup_steps:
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
                    requested_action = previous_action_np + warmup_decay * (
                        requested_action - previous_action_np
                    )
                    requested_action = np.clip(
                        requested_action, -ACTION_LIMIT, ACTION_LIMIT
                    )
                warmup_decays.append(warmup_decay)
                observation, reward, terminated, truncated, info = environment.step(
                    requested_action
                )
                action = np.asarray(
                    info.get("applied_absolute_action", requested_action),
                    dtype=np.float32,
                )
                action_deltas.append(action - previous_action_np)
                clearance, ground_now = minimum_clearance(environment)
                wall_clearance = min(wall_clearance, clearance)
                total_return += float(reward)
                minimum_goal_distance = min(
                    minimum_goal_distance,
                    float(info.get("goal_distance", environment.task.goal_distance)),
                )
                contact_event_count += int(bool(info.get("contact_event", False)))
                success = success or bool(info.get("is_success", False))
                collision = collision or bool(info.get("collision", False))
                ground = ground or ground_now
                if ground_now and not terminated:
                    total_return += float(environment.push_config.collision_reward)
                    terminated = True
                if episode == 0:
                    episode_frames.append(
                        (
                            environment._arm_nodes().astype(np.float64).copy(),
                            environment.target_center.astype(np.float64).copy(),
                        )
                    )
                previous_object = current_object
                previous_action = torch.as_tensor(
                    action, dtype=torch.float32, device=learner.device
                ).unsqueeze(0)
                if terminated or truncated:
                    break
            rows.append(
                {
                    "episode": episode,
                    "seed": args.seed + episode,
                    "route_side": -1 if episode % 2 == 0 else 1,
                    "steps": step + 1,
                    "return": total_return,
                    "return_per_step": total_return / float(step + 1),
                    "success": success,
                    "collision": collision,
                    "ground_violation": ground,
                    "timeout": bool(truncated),
                    "goal_distance_m": float(environment.task.goal_distance),
                    "initial_goal_distance_m": initial_goal_distance,
                    "minimum_goal_distance_m": minimum_goal_distance,
                    "object_progress_m": (
                        initial_goal_distance - float(environment.task.goal_distance)
                    ),
                    "maximum_object_progress_m": (
                        initial_goal_distance - minimum_goal_distance
                    ),
                    "contact_event_count": contact_event_count,
                    "contact_locked_at_end": bool(environment.task.contact_locked),
                    "minimum_wall_clearance_m": wall_clearance,
                    "mean_abs_delta_u": float(np.mean(np.abs(action_deltas))),
                    "p95_abs_delta_u": float(np.percentile(np.abs(action_deltas), 95)),
                    "max_abs_delta_u": float(np.max(np.abs(action_deltas))),
                    "mean_l2_delta_u_normalized": float(
                        np.mean(np.linalg.norm(np.asarray(action_deltas) / ACTION_LIMIT, axis=1))
                    ),
                    "mean_abs_delta_u_after_first": float(
                        np.mean(np.abs(action_deltas[1:])) if len(action_deltas) > 1 else 0.0
                    ),
                    "p95_abs_delta_u_after_first": float(
                        np.percentile(np.abs(action_deltas[1:]), 95) if len(action_deltas) > 1 else 0.0
                    ),
                    "max_abs_delta_u_after_first": float(
                        np.max(np.abs(action_deltas[1:])) if len(action_deltas) > 1 else 0.0
                    ),
                    "warmup_steps": int(args.warmup_steps),
                    "warmup_delta_decay_near_mm": float(args.warmup_delta_decay_near_mm),
                    "warmup_delta_decay_far_mm": float(args.warmup_delta_decay_far_mm),
                    "warmup_delta_decay_min": float(np.min(warmup_decays)),
                    "warmup_delta_decay_mean": float(np.mean(warmup_decays)),
                    "target_initial_center": target.tolist(),
                    "goal_center": goal.tolist(),
                }
            )
            if episode == 0:
                stride = max(1, len(episode_frames) // 180)
                gif_frames = episode_frames[::stride]
                if gif_frames[-1] is not episode_frames[-1]:
                    gif_frames.append(episode_frames[-1])
                gif_target, gif_goal = target.copy(), goal.copy()
        finally:
            environment.close()

    assert gif_target is not None and gif_goal is not None
    render_gif(
        args.gif, gif_frames, scenario, gif_target, gif_goal, args.gif_fps
    )
    report = {
        "kind": "manisoft_push_offline_kmpc_real_rollout_eval_v1",
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "checkpoint_update": int(checkpoint["update"]),
        "method": checkpoint["method"],
        "solver_iterations": int(checkpoint["solver_iterations"]),
        "smoothness_weight": float(args.smoothness_weight),
        "hard_max_delta": None if args.hard_max_delta is None else float(args.hard_max_delta),
        "environment_hard_max_delta": (
            None
            if args.environment_hard_max_delta is None
            else float(args.environment_hard_max_delta)
        ),
        "muscle_torque_scale": float(args.muscle_torque_scale),
        "synchronize_contact_phase": bool(args.synchronize_contact_phase),
        "episodes": rows,
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "collision_rate": float(np.mean([row["collision"] for row in rows])),
        "ground_failure_rate": float(
            np.mean([row["ground_violation"] for row in rows])
        ),
        "return_mean": float(np.mean([row["return"] for row in rows])),
        "return_per_step_mean": float(
            np.mean([row["return_per_step"] for row in rows])
        ),
        "final_goal_distance_mean_m": float(
            np.mean([row["goal_distance_m"] for row in rows])
        ),
        "minimum_goal_distance_mean_m": float(
            np.mean([row["minimum_goal_distance_m"] for row in rows])
        ),
        "object_progress_mean_m": float(
            np.mean([row["object_progress_m"] for row in rows])
        ),
        "mean_abs_delta_u": float(np.mean([row["mean_abs_delta_u"] for row in rows])),
        "p95_abs_delta_u": float(np.mean([row["p95_abs_delta_u"] for row in rows])),
        "max_abs_delta_u": float(np.max([row["max_abs_delta_u"] for row in rows])),
        "mean_l2_delta_u_normalized": float(
            np.mean([row["mean_l2_delta_u_normalized"] for row in rows])
        ),
        "mean_abs_delta_u_after_first": float(
            np.mean([row["mean_abs_delta_u_after_first"] for row in rows])
        ),
        "p95_abs_delta_u_after_first": float(
            np.mean([row["p95_abs_delta_u_after_first"] for row in rows])
        ),
        "max_abs_delta_u_after_first": float(
            np.max([row["max_abs_delta_u_after_first"] for row in rows])
        ),
        "gif": str(args.gif.resolve()),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
