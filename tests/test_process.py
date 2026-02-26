"""Tests for process helper wrapper."""

import multiprocessing as mp
from unittest.mock import Mock

from GDCOpticalSensors.core.base.process import Process, ProcessDescriptor


def _dummy_target(start_event, stop_event, mailbox):
    start_event.set()
    stop_event.set()
    _ = mailbox


class TestProcessDescriptor:
    def test_dataclass_fields(self):
        proc = Mock(spec=mp.Process)
        descr = ProcessDescriptor(
            process=proc,
            start_event=mp.Event(),
            stop_event=mp.Event(),
            mailbox=Mock(),
        )
        assert descr.process is proc
        assert descr.start_event is not None
        assert descr.stop_event is not None
        assert descr.mailbox is not None


class TestProcess:
    def test_initialization_and_mailbox(self):
        proc = Process(target=_dummy_target, name="proc-test")
        mailbox = proc.get_mailbox()

        assert proc.name == "proc-test"
        assert mailbox.name == "proc-test"
        assert proc.wait_is_started(timeout=0.01) is False
        assert proc.wait_is_stopped(timeout=0.01) is False
        assert proc.is_started() is False

    def test_stop_sets_stop_event(self):
        proc = Process(target=_dummy_target, name="proc-stop")
        proc.stop()
        assert proc.wait_is_stopped(timeout=0.01) is True

    def test_stop_and_join_returns_true_when_already_stopped(
        self, monkeypatch
    ):
        proc = Process(target=_dummy_target, name="proc-stopped")
        monkeypatch.setattr(proc, "is_alive", lambda: False)

        ok = proc.stop_and_join(timeout=0.01, force=True)
        assert ok is True

    def test_stop_and_join_force_false_returns_false(self, monkeypatch):
        proc = Process(target=_dummy_target, name="proc-no-force")
        monkeypatch.setattr(proc, "is_alive", lambda: True)
        monkeypatch.setattr(proc, "join", lambda timeout=None: None)

        ok = proc.stop_and_join(timeout=0.01, force=False)
        assert ok is False

    def test_stop_and_join_terminate_then_kill(self, monkeypatch):
        proc = Process(target=_dummy_target, name="proc-force")
        states = iter([True, True, False])
        monkeypatch.setattr(proc, "is_alive", lambda: next(states))
        monkeypatch.setattr(proc, "join", lambda timeout=None: None)
        terminate = Mock()
        kill = Mock()
        monkeypatch.setattr(proc, "terminate", terminate)
        monkeypatch.setattr(proc, "kill", kill)

        ok = proc.stop_and_join(timeout=0.01, force=True)

        assert ok is True
        terminate.assert_called_once()
        kill.assert_called_once()

    def test_stop_and_join_survives_internal_exceptions(self, monkeypatch):
        proc = Process(target=_dummy_target, name="proc-exc")
        monkeypatch.setattr(proc, "stop", Mock(side_effect=RuntimeError))
        monkeypatch.setattr(proc._mailbox, "close", Mock(side_effect=OSError))
        monkeypatch.setattr(proc, "join", Mock(side_effect=RuntimeError))
        monkeypatch.setattr(proc, "is_alive", lambda: False)

        ok = proc.stop_and_join(timeout=0.01, force=True)

        assert ok is True

    def test_stop_and_join_returns_false_if_alive_after_force(
        self, monkeypatch
    ):
        proc = Process(target=_dummy_target, name="proc-stuck")
        monkeypatch.setattr(proc, "is_alive", lambda: True)
        monkeypatch.setattr(proc, "join", lambda timeout=None: None)
        monkeypatch.setattr(proc, "terminate", lambda: None)
        monkeypatch.setattr(proc, "kill", lambda: None)

        ok = proc.stop_and_join(timeout=0.01, force=True)

        assert ok is False

    def test_stop_and_join_logs_force_stage_exceptions(self, monkeypatch):
        proc = Process(target=_dummy_target, name="proc-force-exc")
        states = iter([True, True, True])
        monkeypatch.setattr(proc, "is_alive", lambda: next(states))
        monkeypatch.setattr(proc, "terminate", Mock(side_effect=RuntimeError))

        joins = iter(
            [RuntimeError("join-terminate"), RuntimeError("join-kill")]
        )

        def join_side_effect(timeout=None):
            _ = timeout
            raise next(joins)

        monkeypatch.setattr(proc, "join", join_side_effect)
        monkeypatch.setattr(proc, "kill", Mock(side_effect=RuntimeError))

        ok = proc.stop_and_join(timeout=0.01, force=True)

        assert ok is False
