"""Tests for Message data container."""

import time

from GDCOpticalSensors.core.base.message import Message


class TestMessage:
    def test_message_uses_explicit_timestamp(self):
        msg = Message(type="t", data={"x": 1}, timestamp=123.45)
        assert msg.get_timestamp() == 123.45
        assert msg.get_type() == "t"
        assert msg.get_data() == {"x": 1}

    def test_message_uses_perf_counter_when_timestamp_is_none(self):
        before = time.perf_counter()
        msg = Message(type="evt", data=1)
        after = time.perf_counter()

        assert before <= msg.get_timestamp() <= after
