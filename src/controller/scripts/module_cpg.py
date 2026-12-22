"""Shared torque PD and phase oscillator control for the CAD colony demos."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import csv
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import BinaryIO, Iterator

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "models" / "xml" / "colony"
LOG_DIR = ROOT / "logs"

# Settings used with the Kurabayashi Lab CAD model
AMPLITUDE_DEG = 40.0   # motor target amplitude (motor_hinge range is +/-45 deg)
MOTOR_KP = 0.060       # torque PD gains [N m / rad], [N m s / rad]
MOTOR_KD = 0.002
MOTOR_MAX_SPEED = math.radians(60.0) / 0.18  # HS-5086WP at 4.8 V [rad/s]
SENSOR_SIGN = -1       # Flex sensor polarity (S = -q / (2 q_limit))
VIEW_SYNC_INTERVAL = 1.0 / 60.0
VIDEO_FPS = 30
FLOAT_DRAFT = 0.015          # Water level above the ring center at rest [m]
HEAVE_PERIOD = 2.0          # Nominal period from the restoring force alone [s]
HEAVE_DAMPING_RATIO = 0.25


def z_profile(phi: float) -> float:
    """Phase response used in the feedback term. Example only."""
    return -math.cos(phi)


def flex_sensor(q: float, q_limit: float) -> float:
    return SENSOR_SIGN * float(np.clip(q / (2.0 * q_limit), -0.5, 0.5))


def colony_angles(qpos: np.ndarray, rest_quat: np.ndarray | None = None) -> tuple[float, ...]:
    """Return hinge yaw or quaternion yaw, pitch and roll in ZYX order."""
    if qpos.size == 1:
        return (float(qpos[0]),)

    if rest_quat is not None:
        # Ball joint angles are relative to the body's resting orientation.
        orientation = np.empty(4)
        mujoco.mju_mulQuat(orientation, rest_quat, qpos)
        qpos = orientation

    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, qpos)
    r = rotation.reshape(3, 3)
    horizontal = math.hypot(r[0, 0], r[1, 0])
    pitch = math.atan2(-r[2, 0], horizontal)
    if horizontal < 1e-8:
        # At vertical pitch, choose the equivalent orientation with zero roll.
        return math.atan2(-r[0, 1], r[1, 1]), pitch, 0.0
    yaw = math.atan2(r[1, 0], r[0, 0])
    roll = math.atan2(r[2, 1], r[2, 2])
    return yaw, pitch, roll


def cpg_parser(description: str, module_count: int) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path)
    p.add_argument("--duration", type=float, default=30.0, help="simulation time [s]")
    for i in range(1, module_count + 1):
        p.add_argument(f"--omega{i}", type=float, help=f"module {i} angular frequency [rad/s]")
    p.add_argument("--sigma", type=float, default=0.0, help="feedback gain (0 = open loop)")
    p.add_argument("--log-every", type=int, default=10, help="save every N physics steps")
    p.add_argument("--out", type=Path)
    p.add_argument("--view", action="store_true", help="open the MuJoCo viewer (use mjpython on macOS)")
    return p


def load_cpg_model(
    path: Path, fixed_center: bool, *, float_at_surface: bool = False, flip_start_pose: bool = False,
) -> mujoco.MjModel:
    if not (fixed_center or float_at_surface or flip_start_pose):
        return mujoco.MjModel.from_xml_path(str(path))

    spec = mujoco.MjSpec.from_file(str(path))
    joint = spec.joint("colony_orientation")
    if joint is None:
        joint = spec.joint("colony_yaw")
    free_colony = joint is not None and joint.type == mujoco.mjtJoint.mjJNT_FREE
    if float_at_surface and not free_colony:
        raise ValueError("--float requires a free colony joint")
    if free_colony and (float_at_surface or flip_start_pose):
        colony = joint.parent
        start = colony.pos.copy()
        # Place the half-turn at the colony origin so reset also starts face up.
        flip = spec.worldbody.add_frame(pos=start, quat=[0, 1, 0, 0])
        if colony.frame is not None:
            flip.set_frame(colony.frame)
        colony.set_frame(flip)
        colony.pos[:] = 0
        if float_at_surface:
            spec.worldbody.add_geom(
                name="water_surface", type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=[0, 0, start[2] + FLOAT_DRAFT], size=[0, 0, 0.05],
                rgba=[0.22, 0.56, 0.76, 0.22], contype=0, conaffinity=0,
            )
    if fixed_center and free_colony and not float_at_surface:
        joint.type = mujoco.mjtJoint.mjJNT_BALL
    return spec.compile()


@contextmanager
def video_encoder(path: Path, width: int, height: int) -> Iterator[BinaryIO]:
    """Stream RGB frames to FFmpeg and publish the MP4 once encoding succeeds."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("--video requires FFmpeg with libx264 on PATH")

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
        temporary_video = Path(tmp_dir) / "recording.mp4"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(VIDEO_FPS), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary_video),
        ]
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                assert encoder.stdin is not None
                yield encoder.stdin
        except BrokenPipeError as exc:
            raise RuntimeError("FFmpeg stopped while saving the video") from exc
        if encoder.returncode != 0:
            raise RuntimeError(f"FFmpeg exited with status {encoder.returncode}")
        temporary_video.replace(path)


def run_cpg(
    args: argparse.Namespace, *, fixed_center: bool = False, follow_colony: bool = False,
    float_at_surface: bool = False, flip_start_pose: bool = False, video_path: Path | None = None,
    paddle_stiffness: float | None = None,
) -> tuple[float, list[float], dict[str, float]]:
    """Run and log the demo, then return its elapsed time, phases, and orientation angles."""
    model = load_cpg_model(
        args.model, fixed_center, float_at_surface=float_at_surface, flip_start_pose=flip_start_pose,
    )
    dt = model.opt.timestep
    max_motor_step = MOTOR_MAX_SPEED * dt

    phi = list(args.phi0)
    modules = range(1, len(phi) + 1)
    omega = [getattr(args, f"omega{i}") for i in modules]
    motor_joints = [model.joint(f"r{i}_motor_hinge") for i in modules]
    motor_qpos = [joint.qposadr[0] for joint in motor_joints]
    motor_dofs = [joint.dofadr[0] for joint in motor_joints]
    paddle_joints = [model.joint(f"r{i}_paddle_hinge") for i in modules]
    paddle = [joint.qposadr[0] for joint in paddle_joints]
    if paddle_stiffness is not None:
        for joint in paddle_joints:
            model.jnt_stiffness[joint.id] = paddle_stiffness
            model.qpos_spring[joint.qposadr[0]] = 0.0
    data = mujoco.MjData(model)
    actuator = [model.actuator(f"r{i}_motor_tau").id for i in modules]
    q_limit = float(paddle_joints[0].range[1])  # Same paddle limits on all CAD copies
    colony_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "colony_orientation")
    if colony_joint == -1:
        colony_joint = model.joint("colony_yaw").id
    colony_qpos = data.joint(colony_joint).qpos
    if colony_qpos.size == 7:
        position = colony_qpos[:3]
        orientation = colony_qpos[3:]
        position_columns = ("colony_x_m", "colony_y_m", "colony_z_m")
    else:
        position = ()
        orientation = colony_qpos
        position_columns = ()
    rest_quat = None
    if flip_start_pose and colony_qpos.size == 4:
        rest_quat = model.body_quat[model.jnt_bodyid[colony_joint]]
    angle_names = ("yaw", "pitch", "roll") if orientation.size == 4 else ("yaw",)
    if float_at_surface:
        # The free joint's first three DOFs translate along the world axes.
        z_dof = int(model.jnt_dofadr[colony_joint]) + 2
        resting_z = float(position[2])
        mass = model.body_subtreemass[model.jnt_bodyid[colony_joint]]
        heave_omega = math.tau / HEAVE_PERIOD
        heave_stiffness = mass * heave_omega**2
        heave_damping = 2 * HEAVE_DAMPING_RATIO * mass * heave_omega
    amplitude = math.radians(AMPLITUDE_DEG)
    rows = []

    viewer_context = nullcontext()
    camera_target = data.xpos[model.jnt_bodyid[colony_joint]] if follow_colony else None
    step_count = int(round(args.duration / dt))
    if video_path is not None:
        if step_count < 1:
            raise ValueError("--video requires at least one simulation step")
        width, height = 640, 480
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    if args.view:
        from mujoco import viewer as mj_viewer
        viewer_context = mj_viewer.launch_passive(model, data)

    with ExitStack() as stack:
        viewer = stack.enter_context(viewer_context)
        renderer = None
        if video_path is not None:
            video = stack.enter_context(video_encoder(video_path, width, height))
            renderer = stack.enter_context(mujoco.Renderer(model, height=height, width=width))
            video_camera = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, video_camera)
            video_frame = 0
        if viewer is not None:
            playback_start = time.monotonic()
            next_sync = playback_start + VIEW_SYNC_INTERVAL
        for step in range(step_count):
            if viewer is not None and not viewer.is_running():
                break

            if renderer is not None:
                # Sample the current state for frame times in this physics step.
                frame_limit = math.ceil((step + 1) * dt * VIDEO_FPS - 1e-9)
                if video_frame < frame_limit:
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_camlight(model, data)
                    if viewer is not None:
                        with viewer.lock():
                            if camera_target is not None:
                                viewer.cam.lookat[:] = camera_target
                            renderer.update_scene(data, camera=viewer.cam, scene_option=viewer.opt)
                    else:
                        if camera_target is not None:
                            video_camera.lookat[:] = camera_target
                        renderer.update_scene(data, camera=video_camera)
                    frame = renderer.render().tobytes()
                    for _ in range(video_frame, frame_limit):
                        video.write(frame)
                    video_frame = frame_limit

            s = [flex_sensor(data.qpos[q], q_limit) for q in paddle]
            motor_before = data.qpos[motor_qpos]
            if step % args.log_every == 0:
                angles = colony_angles(orientation, rest_quat)
                rows.append([data.time, *phi, *motor_before,
                             *(data.qpos[q] for q in paddle), *s, *angles, *position])
            for i, (q, v) in enumerate(zip(motor_qpos, motor_dofs)):
                phi[i] += dt * (omega[i] + args.sigma * z_profile(phi[i]) * s[i])
                torque = MOTOR_KP * (amplitude * math.cos(phi[i]) - data.qpos[q]) - MOTOR_KD * data.qvel[v]
                data.ctrl[actuator[i]] = np.clip(torque, *model.actuator_ctrlrange[actuator[i]])
            if float_at_surface:
                data.qfrc_applied[z_dof] = -heave_stiffness * (position[2] - resting_z) - heave_damping * data.qvel[z_dof]
            mujoco.mj_step(model, data)
            # Limit the integrated angle change as well as the speed retained for the next step.
            data.qpos[motor_qpos] = np.clip(
                data.qpos[motor_qpos], motor_before - max_motor_step, motor_before + max_motor_step,
            )
            data.qvel[motor_dofs] = np.clip(data.qvel[motor_dofs], -MOTOR_MAX_SPEED, MOTOR_MAX_SPEED)

            if viewer is not None:
                # Pace playback against the start time so individual delays don't accumulate.
                step_deadline = playback_start + (step + 1) * dt
                now = time.monotonic()
                if max(step_deadline, now) < next_sync and step + 1 < step_count:
                    continue
                remaining = step_deadline - now
                if remaining > 0:
                    time.sleep(remaining)
                mujoco.mj_kinematics(model, data)
                if camera_target is not None:
                    with viewer.lock():
                        viewer.cam.lookat[:] = camera_target
                viewer.sync()
                next_sync = time.monotonic() + VIEW_SYNC_INTERVAL

        if renderer is not None and video_frame == 0:
            raise RuntimeError("No video frames were recorded")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", *(f"phi{i}_rad" for i in modules), *(f"motor{i}_rad" for i in modules),
                    *(f"paddle{i}_rad" for i in modules), *(f"S{i}" for i in modules),
                    *(f"colony_{name}_rad" for name in angle_names), *position_columns])
        w.writerows(rows)

    return data.time, phi, dict(zip(angle_names, colony_angles(orientation, rest_quat)))
