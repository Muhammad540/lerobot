#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..config import TeleoperatorConfig


class PhoneOS(Enum):
    ANDROID = "android"
    IOS = "ios"


@TeleoperatorConfig.register_subclass("phone")
@dataclass
class PhoneConfig(TeleoperatorConfig):
    """Configuration for the phone teleoperator.

    Args:
        id (`str`, *optional*):
            Name of this teleoperator instance.
        calibration_dir (`Path`, *optional*):
            Unused, the phone is calibrated on every `connect()`.
        phone_os (`PhoneOS`, *optional*, defaults to `PhoneOS.IOS`):
            `PhoneOS.IOS` reads the HEBI Mobile I/O app, `PhoneOS.ANDROID` serves a WebXR page.
        mobile_io_name (`str`, *optional*, defaults to `"mobileIO"`):
            iOS only. Device name set in the HEBI Mobile I/O app (family `HEBI`). Give each phone its
            own name to run several phones at once.
    """

    phone_os: PhoneOS = PhoneOS.IOS
    mobile_io_name: str = "mobileIO"
    camera_offset = np.array(
        [0.0, -0.02, 0.04]
    )  # iPhone 14 Pro camera is 2cm off center and 4cm above center
