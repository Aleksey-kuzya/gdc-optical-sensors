"""Direct unit tests for PyMavLinkEntry base implementation."""

import multiprocessing as mp
from unittest.mock import Mock, patch

from GDCOpticalSensors.core.base.mail import MailBox
from GDCOpticalSensors.platforms.mav.pymavlink import PyMavLinkEntry


class ProbePyMavLinkEntry(PyMavLinkEntry):
    @classmethod
    def get_config(cls):
        return {"name": "probe"}

    def _start_entry_impl(self, mailbox: MailBox, stop_event: mp.Event):
        _ = mailbox
        _ = stop_event


class TestPyMavLinkDirect:
    def test_close_impl_logs_warning_on_close_error(self):
        entry = ProbePyMavLinkEntry(name="probe", url="udp:localhost:14550")
        entry._conn = Mock()
        entry._conn.close.side_effect = RuntimeError("close-fail")
        entry.logger = Mock()

        entry._close_impl()

        entry.logger.warning.assert_called_once()

    def test_reconnect_success(self):
        entry = ProbePyMavLinkEntry(name="probe", url="udp:localhost:14550")
        old_conn = Mock()
        entry._conn = old_conn
        entry.logger = Mock()
        created = Mock()
        entry._create_connection_impl = Mock(return_value=created)

        ok = entry.reconnect()

        assert ok is True
        old_conn.close.assert_called_once()
        assert entry._conn is created
        entry.logger.info.assert_called()

    def test_reconnect_failure(self):
        entry = ProbePyMavLinkEntry(name="probe", url="udp:localhost:14550")
        entry._conn = Mock()
        entry.logger = Mock()
        entry._create_connection_impl = Mock(side_effect=RuntimeError("boom"))

        ok = entry.reconnect()

        assert ok is False
        entry.logger.error.assert_called_once()

    def test_create_connection_impl_uses_mavutil(self):
        entry = ProbePyMavLinkEntry(name="probe", url="udp:localhost:14550")
        conn_path = (
            "GDCOpticalSensors.platforms.mav.pymavlink.mavutil."
            "mavlink_connection"
        )
        with patch(
            conn_path,
            return_value="conn",
        ) as create_conn:
            conn = entry._create_connection_impl("udp:localhost:1", 57600)

        assert conn == "conn"
        create_conn.assert_called_once_with(
            "udp:localhost:1",
            57600,
            source_system=1,
            source_component=191,
            autoreconnect=True,
        )

    def test_get_mavlink_constants_returns_mavutil_mavlink(self):
        entry = ProbePyMavLinkEntry(name="probe", url="udp:localhost:14550")
        assert entry._get_mavlink_constants() is not None

    def test_receive_mav_message_impl_with_and_without_message(self):
        entry = ProbePyMavLinkEntry(name="probe", url="udp:localhost:14550")
        msg = Mock()
        msg.msgname = "HEARTBEAT"
        entry._conn = Mock()
        entry._conn.recv_match = Mock(side_effect=[msg, None])

        out_msg, out_name = entry._receive_mav_message_impl(
            blocking=True,
            timeout=0.2,
            masks=["HEARTBEAT"],
        )
        assert out_msg is msg
        assert out_name == "HEARTBEAT"

        out_msg2, out_name2 = entry._receive_mav_message_impl(
            blocking=False,
            timeout=0.1,
            masks=None,
        )
        assert out_msg2 is None
        assert out_name2 is None
