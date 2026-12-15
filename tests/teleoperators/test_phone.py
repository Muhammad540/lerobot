#!/usr/bin/env python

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

from unittest.mock import MagicMock, patch

import pytest

from lerobot.utils.import_utils import _hebi_available, _teleop_available

if not (_hebi_available and _teleop_available):
    pytest.skip("phone extra not available", allow_module_level=True)

from lerobot.teleoperators.phone import Phone, PhoneConfig
from lerobot.teleoperators.phone.config_phone import PhoneOS


@pytest.fixture
def hebi_mock():
    with (
        patch("lerobot.teleoperators.phone.teleop_phone.hebi") as hebi,
        patch("lerobot.teleoperators.phone.teleop_phone.time.sleep"),
    ):
        yield hebi


@pytest.mark.parametrize(
    "config_kwargs, expected_name", [({}, "mobileIO"), ({"mobile_io_name": "right"}, "right")]
)
def test_ios_phone_looks_up_configured_device_name(hebi_mock, config_kwargs, expected_name):
    lookup = hebi_mock.Lookup.return_value
    lookup.get_group_from_names.return_value = MagicMock(size=1)

    phone = Phone(PhoneConfig(phone_os=PhoneOS.IOS, **config_kwargs))
    phone.connect(calibrate=False)

    lookup.get_group_from_names.assert_called_once_with(["HEBI"], [expected_name])
    assert phone.is_connected


def test_ios_phone_not_found_names_the_device(hebi_mock):
    hebi_mock.Lookup.return_value.get_group_from_names.return_value = None

    phone = Phone(PhoneConfig(phone_os=PhoneOS.IOS, mobile_io_name="right"))
    with pytest.raises(RuntimeError, match="'right'"):
        phone.connect(calibrate=False)
    assert not phone.is_connected


def test_ios_phone_read_does_not_block_the_control_loop(hebi_mock):
    group = MagicMock(size=1)
    group.get_next_feedback.return_value = None
    hebi_mock.Lookup.return_value.get_group_from_names.return_value = group

    phone = Phone(PhoneConfig(phone_os=PhoneOS.IOS))
    phone.connect(calibrate=False)

    assert phone._phone_impl._read_current_pose() is None
    assert group.get_next_feedback.call_args.kwargs["timeout_ms"] == 0
