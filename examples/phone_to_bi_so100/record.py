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

r"""Record a `bi_so_follower` dataset while teleoperating both arms with two iPhones.

The dataset stores joint actions (`left_*.pos`, `right_*.pos`), exactly what a `bi_so_leader`
recording stores, so it trains and deploys like any `bi_so_follower` dataset (no phone needed then):

    uv run python record.py --repo-id <hf_user>/<dataset> --task "Hand the cube over" \
        --wrist-cam 0 --top-cam 2

Keyboard: right arrow ends the episode early, left arrow re-records it, Esc stops recording.
"""

import argparse

from bi_phone import (
    BimanualPhoneToJoints,
    BiPhone,
    add_common_args,
    homing_pose_targets,
    make_robot,
    move_to_pose,
)

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.datasets import LeRobotDataset, aggregate_pipeline_dataset_features, create_initial_features
from lerobot.processor import make_default_processors
from lerobot.scripts.lerobot_record import record_loop
from lerobot.utils.feature_utils import combine_feature_dicts
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.utils import log_say
from lerobot.utils.visualization_utils import init_rerun


def camera(index_or_path: str, fps: int) -> OpenCVCameraConfig:
    source = int(index_or_path) if index_or_path.isdigit() else index_or_path
    return OpenCVCameraConfig(index_or_path=source, width=640, height=480, fps=fps)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_common_args(parser)
    parser.add_argument("--repo-id", required=True, help="dataset repo id, e.g. <hf_user>/<dataset>")
    parser.add_argument("--task", required=True, help="task description stored with every frame")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--episode-time", type=float, default=60.0, help="seconds per episode")
    parser.add_argument("--reset-time", type=float, default=30.0, help="seconds to reset between episodes")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--wrist-cam", help="left arm wrist camera (index or path), saved as `left_wrist`")
    parser.add_argument("--top-cam", help="top-down camera (index or path), saved as `top`")
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    robot = make_robot(
        args,
        left_cameras={"wrist": camera(args.wrist_cam, args.fps)} if args.wrist_cam else None,
        cameras={"top": camera(args.top_cam, args.fps)} if args.top_cam else None,
    )
    teleop = BiPhone(args.left_phone, args.right_phone)
    phones_to_joints = BimanualPhoneToJoints(robot, args.urdf)
    # The phone -> joints conversion runs before `record_loop` saves the action, so the robot
    # side stays the identity, as in a `bi_so_leader` recording.
    identity_action, robot_action_processor, robot_observation_processor = make_default_processors()

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=identity_action,
                initial_features=create_initial_features(action=robot.action_features),
                use_videos=True,
            ),
            aggregate_pipeline_dataset_features(
                pipeline=robot_observation_processor,
                initial_features=create_initial_features(observation=robot.observation_features),
                use_videos=True,
            ),
        ),
        robot_type=robot.robot_type,
        use_videos=True,
        image_writer_threads=4 * len(robot.cameras),
    )

    robot.connect()
    listener = None
    try:
        print("Homing both arms...")
        move_to_pose(robot, homing_pose_targets(robot))

        teleop.connect()
        listener, events = init_keyboard_listener()
        init_rerun(session_name="phone_bi_so100_record")

        loop_kwargs = {
            "robot": robot,
            "events": events,
            "fps": args.fps,
            "teleop_action_processor": phones_to_joints,
            "robot_action_processor": robot_action_processor,
            "robot_observation_processor": robot_observation_processor,
            "teleop": teleop,
            "single_task": args.task,
            "display_data": True,
        }
        episode_idx = 0
        while episode_idx < args.episodes and not events["stop_recording"]:
            log_say(f"Recording episode {episode_idx + 1} of {args.episodes}")
            record_loop(dataset=dataset, control_time_s=args.episode_time, **loop_kwargs)

            if not events["stop_recording"] and (
                episode_idx < args.episodes - 1 or events["rerecord_episode"]
            ):
                log_say("Reset the environment")
                record_loop(control_time_s=args.reset_time, **loop_kwargs)

            if events["rerecord_episode"]:
                log_say("Re-recording episode")
                events["rerecord_episode"] = False
                events["exit_early"] = False
                dataset.clear_episode_buffer()
                continue

            dataset.save_episode()
            episode_idx += 1
    finally:
        log_say("Stop recording")
        if robot.is_connected:
            robot.disconnect()
        if teleop.is_connected:
            teleop.disconnect()
        if listener is not None:
            listener.stop()

        dataset.finalize()
        if args.push_to_hub and dataset.num_episodes > 0:
            dataset.push_to_hub()


if __name__ == "__main__":
    main()
