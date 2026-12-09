"""Board-side worker for the Novalink manual panel."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from Dobot_Init.chassis import VRChassis
from Dobot_Init.config import load_config
from Dobot_Init.gripper import TriggerGripper
from Dobot_Init.lift import LiftColumn, LiftError
from Dobot_Init.robot import NovaRobot
from quest_vr.local_ik import LocalIKSolver

LEASE = 0.25


def read_intent(path):
    try:
        timestamp, kind, value = json.loads(path.read_text())
        if 0 <= time.monotonic() - timestamp < LEASE:
            return kind, value
    except (FileNotFoundError, ValueError):
        pass
    return 'idle', None


def recent_home(confirmed_at):
    return 0 <= time.monotonic() - confirmed_at <= 120


def control(folder, speeds, confirmed_at=-1):
    config = load_config('full')
    linear, angular, factor, joint_rate, tcp_rate, rotation_rate = speeds
    intent = folder / 'intent'
    finish = folder / 'finish'
    with ExitStack() as resources:
        arm = chassis = gripper = None
        lift = None
        last_grip = None
        while not finish.exists() and folder.is_dir():
            kind, value = read_intent(intent)
            if chassis is not None:
                chassis.update(np.asarray(value if kind == 'base' else [0, 0]), input_valid=kind == 'base')
                chassis.check_error()
            if kind == 'lift' and lift is None:
                lift_config = replace(load_config('test').lift, home_on_start=False)
                lift = LiftColumn(lift_config, execute=True)
                resources.callback(lift.close)
                lift.connect()
                if lift.read_height() <= 0.05 and not recent_home(confirmed_at):
                    reader = NovaRobot(config.robot)
                    try:
                        at_top = reader.digital_input(lift_config.home_di_index)
                    finally:
                        reader.close()
                    if at_top != 1:
                        raise LiftError('升降台零位未确认，请退出手动控制后执行「升降台回最高点」。')
            if lift is not None:
                lift_kind, direction = read_intent(intent)
                active = lift_kind == 'lift' and not finish.exists()
                lift.update_buttons(active and direction == 1, active, input_valid=active)
                lift.check_error()
            if kind == 'base' and chassis is None:
                limits = replace(config.chassis,
                                 linear_speed_mm_s=int(linear),
                                 angular_speed_mdeg_s=round(angular * 1000))
                chassis = VRChassis(limits, execute=True)
                resources.callback(chassis.close)
                chassis.connect()
                chassis.enable_remote()
            if kind in ('arm', 'rotation', 'joint'):
                if arm is None:
                    limits = replace(config.robot, speed_factor=int(factor),
                                     auto_clear_error=False, auto_recover_manual_mode=False)
                    arm = NovaRobot(limits)
                    resources.callback(arm.close)
                    arm.prepare_for_control()
                snapshot = arm.snapshot()
                index = abs(value) - 1
                direction = 1 if value > 0 else -1
                current = snapshot.joints_rad
                joint_step = np.deg2rad(min(joint_rate, config.robot.max_joint_speed_deg_s)) * 0.04
                if kind == 'joint':
                    desired = current.copy()
                    desired[index] += direction * joint_step
                else:
                    solver = LocalIKSolver.from_reference(snapshot.pose, current)
                    target = snapshot.pose.copy()
                    if kind == 'rotation':
                        target[index + 3] += direction * min(rotation_rate, config.robot.max_tcp_rotation_deg_s) * 0.04
                    else:
                        target[index] += direction * min(tcp_rate, config.robot.max_tcp_speed_mm_s) * 0.04
                    move = solver.solve(target, current)
                    if not move.success:
                        raise RuntimeError(f'末端点动无可用 IK 解：{move.reason}')
                    desired = move.joints
                command = current + np.clip(desired - current, -joint_step, joint_step)
                if read_intent(intent) == (kind, value) and not finish.exists():
                    arm.servo_j(command)
            if kind == 'gripper' and value != last_grip:
                if gripper is None:
                    gripper = TriggerGripper(config.gripper, execute=True)
                    resources.callback(gripper.close)
                    gripper.connect(initialize_open=False)
                if read_intent(intent) == (kind, value) and not finish.exists():
                    gripper.set_target_position(value[1])
                    last_grip = value
            time.sleep(0.04)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('session', type=Path)
    parser.add_argument('speeds', nargs=6, type=float)
    parser.add_argument('--lift-homed-at', type=float, default=-1)
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in args.speeds) or args.speeds[2] > 100:
        parser.error('速度必须为有效正数，机械臂倍率为 1–100%')
    control(args.session, args.speeds, args.lift_homed_at)
