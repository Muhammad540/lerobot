# !/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Two phones driving a `bi_so_follower`, one phone per arm.

`BiPhone` plays the role `bi_so_leader` plays for leader arms: it prefixes each phone's output with
`left_`/`right_`. `BimanualPhoneToJoints` then runs the single-arm phone -> IK pipeline once per arm
and returns the same `left_*.pos`/`right_*.pos` joint action a `bi_so_leader` produces, so the robot,
the recorded dataset and any policy trained on it are those of a regular `bi_so_follower` setup.
"""

import argparse
from pathlib import Path

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import (
    RobotProcessorPipeline,
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
from lerobot.robots.so_follower import SOFollowerConfig
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    EEReferenceAndDelta,
    GripperVelocityToJoint,
    InverseKinematicsEEToJoints,
)
from lerobot.teleoperators.phone import Phone, PhoneConfig
from lerobot.teleoperators.phone.config_phone import PhoneOS
from lerobot.teleoperators.phone.phone_processor import MapPhoneActionToRobotAction
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.robot_utils import precise_sleep

SIDES = ("left", "right")

DEFAULT_URDF = str(Path(__file__).parent.parent / "phone_to_so100" / "SO101" / "so101_new_calib.urdf")

# Seconds spent interpolating to the calibration pose, on startup and on Ctrl+C.
HOMING_DURATION_S = 3.0
HOMING_FPS = 50

# Weight of the new IK target in the per-tick moving average of joint targets (1.0 = no smoothing).
# 0.5 at 30 fps filters ARKit/IK jitter and late-packet bursts: ~1 tick (33 ms) of lag, 90% settled in ~4.
JOINT_SMOOTHING = 0.5


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--left-port", default="/dev/ttyACM1", help="serial port of the left follower arm")
    parser.add_argument("--right-port", default="/dev/ttyACM0", help="serial port of the right follower arm")
    parser.add_argument(
        "--id",
        default="bimanual_follower",
        help="robot id, calibrations are read from `<id>_left.json` and `<id>_right.json`",
    )
    parser.add_argument(
        "--left-phone", default="mobileIO", help="HEBI Mobile I/O device name of the left phone"
    )
    parser.add_argument(
        "--right-phone", default="mobileIO_right", help="HEBI Mobile I/O device name of the right phone"
    )
    parser.add_argument(
        "--urdf", default=DEFAULT_URDF, help="URDF used for kinematics, see the SO-ARM100 repo"
    )


def make_robot(
    args: argparse.Namespace,
    left_cameras: dict[str, OpenCVCameraConfig] | None = None,
    cameras: dict[str, OpenCVCameraConfig] | None = None,
) -> BiSOFollower:
    """`left_cameras` are saved as `left_<name>`, `cameras` (not attached to an arm) as `<name>`."""
    return BiSOFollower(
        BiSOFollowerConfig(
            id=args.id,
            left_arm_config=SOFollowerConfig(
                port=args.left_port,
                use_degrees=True,
                disable_torque_on_disconnect=False,
                cameras=left_cameras or {},
            ),
            right_arm_config=SOFollowerConfig(
                port=args.right_port, use_degrees=True, disable_torque_on_disconnect=False
            ),
            cameras=cameras or {},
        )
    )


class BiPhone(Teleoperator):
    """Two iOS phones (HEBI Mobile I/O), each with its own app device name, one per arm."""

    config_class = PhoneConfig
    name = "bi_phone"

    def __init__(self, left_mobile_io_name: str, right_mobile_io_name: str):
        if left_mobile_io_name == right_mobile_io_name:
            raise ValueError("Give the two phones different device names in the HEBI Mobile I/O app.")
        super().__init__(PhoneConfig(id="bi_phone"))
        self.left_arm = Phone(PhoneConfig(phone_os=PhoneOS.IOS, mobile_io_name=left_mobile_io_name))
        self.right_arm = Phone(PhoneConfig(phone_os=PhoneOS.IOS, mobile_io_name=right_mobile_io_name))

    def _phones(self) -> list[tuple[str, Phone]]:
        return [("left", self.left_arm), ("right", self.right_arm)]

    @property
    def action_features(self) -> dict[str, type]:
        return {f"{side}_{k}": v for side, phone in self._phones() for k, v in phone.action_features.items()}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.left_arm.is_connected and self.right_arm.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.left_arm.is_calibrated and self.right_arm.is_calibrated

    def connect(self, calibrate: bool = True) -> None:
        try:
            for side, phone in self._phones():
                print(f"\n===== {side.upper()} arm phone ('{phone.config.mobile_io_name}') =====")
                phone.connect(calibrate)
        except BaseException:
            self.disconnect()
            raise

    def calibrate(self) -> None:
        for side, phone in self._phones():
            print(f"\n===== {side.upper()} arm phone ('{phone.config.mobile_io_name}') =====")
            phone.calibrate()

    def configure(self) -> None:
        pass

    def get_action(self) -> RobotAction:
        # A phone whose packet did not arrive this tick contributes no keys; its arm then holds.
        return {f"{side}_{k}": v for side, phone in self._phones() for k, v in phone.get_action().items()}

    def send_feedback(self, feedback: dict[str, float]) -> None:
        raise NotImplementedError

    def disconnect(self) -> None:
        for _, phone in self._phones():
            if phone.is_connected:
                phone.disconnect()


def make_arm_pipeline(
    urdf_path: str, motor_names: list[str]
) -> RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction]:
    """The single-arm phone -> joints pipeline of `phone_to_so100/teleoperate.py`."""
    kinematics = RobotKinematics(
        urdf_path=urdf_path, target_frame_name="gripper_frame_link", joint_names=motor_names
    )
    return RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[
            MapPhoneActionToRobotAction(platform=PhoneOS.IOS),
            EEReferenceAndDelta(
                kinematics=kinematics,
                end_effector_step_sizes={"x": 0.5, "y": 0.5, "z": 0.5},
                motor_names=motor_names,
                use_latched_reference=True,
            ),
            EEBoundsAndSafety(
                end_effector_bounds={"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
                # Rate-limit (0.9 m/s at 30 fps) instead of raising when packets arrive in a burst.
                max_ee_step_m=0.03,
                raise_on_jump=False,
            ),
            GripperVelocityToJoint(speed_factor=20.0),
            InverseKinematicsEEToJoints(
                kinematics=kinematics,
                motor_names=motor_names,
                initial_guess_current_joints=True,
            ),
        ],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )


class BimanualPhoneToJoints:
    """`(BiPhone action, bi_so_follower observation)` -> `bi_so_follower` joint action.

    Each arm gets its own pipeline (own IK solver and latched reference) and only sees its own
    un-prefixed keys: the single-arm steps read every `*.pos` key of the observation they are given.
    """

    def __init__(self, robot: BiSOFollower, urdf_path: str):
        self.arm_pipelines = {
            side: make_arm_pipeline(urdf_path, list(getattr(robot, f"{side}_arm").bus.motors))
            for side in SIDES
        }
        self._last_joints: dict[str, RobotAction] = {}
        self._smoothed_joints: dict[str, RobotAction] = {}

    def __call__(self, action_observation: tuple[RobotAction, RobotObservation]) -> RobotAction:
        action, observation = action_observation
        joints: RobotAction = {}
        for side, pipeline in self.arm_pipelines.items():
            prefix = f"{side}_"
            arm_obs = {k.removeprefix(prefix): v for k, v in observation.items() if k.startswith(prefix)}
            arm_action = {k.removeprefix(prefix): v for k, v in action.items() if k.startswith(prefix)}
            if arm_action:
                arm_joints = pipeline((arm_action, arm_obs))
                self._last_joints[side] = arm_joints
            else:
                arm_joints = self._last_joints.get(side) or {
                    k: v for k, v in arm_obs.items() if k.endswith(".pos")
                }
            # Smooth every tick, held ones too, so the arm ramps to a late target instead of jumping.
            prev = self._smoothed_joints.get(side, arm_joints)
            arm_joints = {
                k: JOINT_SMOOTHING * v + (1.0 - JOINT_SMOOTHING) * prev.get(k, v)
                for k, v in arm_joints.items()
            }
            self._smoothed_joints[side] = arm_joints
            joints.update({f"{prefix}{k}": v for k, v in arm_joints.items()})
        return joints


def homing_pose_targets(robot: BiSOFollower) -> dict[str, dict[str, int]]:
    """Per arm, raw encoder targets of the pose held during calibration (gripper left as is).

    See `homing_pose_targets` in `phone_to_so100/teleoperate.py`.
    """
    targets: dict[str, dict[str, int]] = {}
    for side in SIDES:
        bus = getattr(robot, f"{side}_arm").bus
        raw_positions = bus.sync_read("Present_Position", normalize=False)
        targets[side] = {
            motor: raw_positions[motor]
            if motor == "gripper"
            else int((bus.resolution(bus.motors[motor].model) - 1) / 2)
            for motor in bus.motors
        }
    return targets


def read_raw_positions(robot: BiSOFollower) -> dict[str, dict[str, int]]:
    return {
        side: getattr(robot, f"{side}_arm").bus.sync_read("Present_Position", normalize=False)
        for side in SIDES
    }


def move_to_pose(
    robot: BiSOFollower, targets: dict[str, dict[str, int]], duration_s: float = HOMING_DURATION_S
) -> None:
    """Smoothly interpolate both arms from their current joints to `targets` (raw encoder units)."""
    start = read_raw_positions(robot)
    steps = max(int(duration_s * HOMING_FPS), 1)
    for step in range(1, steps + 1):
        t = step / steps
        for side, arm_targets in targets.items():
            getattr(robot, f"{side}_arm").bus.sync_write(
                "Goal_Position",
                {m: round(start[side][m] * (1.0 - t) + target * t) for m, target in arm_targets.items()},
                normalize=False,
            )
        precise_sleep(1.0 / HOMING_FPS)
