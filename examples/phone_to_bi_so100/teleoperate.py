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

r"""Teleoperate two SO-100/SO-101 follower arms (`bi_so_follower`) with two iPhones, one per arm.

Each phone runs HEBI Mobile I/O with its own device name (set in the app's settings):

    uv run python teleoperate.py --left-port /dev/ttyACM1 --right-port /dev/ttyACM0 \
        --id bimanual_follower --left-phone mobileIO --right-phone mobileIO_right
"""

import argparse
import time

from bi_phone import (
    BimanualPhoneToJoints,
    BiPhone,
    add_common_args,
    homing_pose_targets,
    make_robot,
    move_to_pose,
    read_raw_positions,
)

from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

FPS = 30


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_args(parser)
    args = parser.parse_args()

    robot = make_robot(args)
    teleop_device = BiPhone(args.left_phone, args.right_phone)
    phones_to_joints = BimanualPhoneToJoints(robot, args.urdf)

    robot.connect()
    if not robot.is_connected:
        raise ValueError("Robot is not connected!")

    # Pose the arms were found in, before anything moves them: Ctrl+C returns them here.
    start_targets = read_raw_positions(robot)

    try:
        print("Homing both arms...")
        move_to_pose(robot, homing_pose_targets(robot))

        init_rerun(session_name="phone_bi_so100_teleop")

        teleop_device.connect()
        if not teleop_device.is_connected:
            raise ValueError("Teleoperator is not connected!")

        print("Teleop running. Hold B1 on a phone to move its arm. Ctrl+C to stop.")
        while True:
            t0 = time.perf_counter()

            robot_obs = robot.get_observation()
            phone_obs = teleop_device.get_action()

            joint_action = phones_to_joints((phone_obs, robot_obs))
            robot.send_action(joint_action)

            log_rerun_data(observation=phone_obs, action=joint_action)

            precise_sleep(max(1.0 / FPS - (time.perf_counter() - t0), 0.0))
    except KeyboardInterrupt:
        print("\nStopping, returning the arms to where they started...")
        move_to_pose(robot, start_targets)
    finally:
        if robot.is_connected:
            robot.disconnect()
        if teleop_device.is_connected:
            teleop_device.disconnect()


if __name__ == "__main__":
    main()
