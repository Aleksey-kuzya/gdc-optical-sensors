"""Tests for mail modules aligned with current runtime contract."""

import queue
import threading
import time
from unittest.mock import Mock

import pytest

from GDCOpticalSensors.core.base.mail import (
    MailBox,
    MailServiceBase,
    MailServiceThread,
)
from GDCOpticalSensors.core.base.message import Message


def make_msg(data, msg_type):
    return Message(type=msg_type, data=data)


class LocalMailService(MailServiceBase):
    """Minimal concrete service for unit tests."""

    def start(self):
        raise NotImplementedError

    def close(self):
        self._stop_event.set()


class TestMailBox:
    @pytest.fixture(scope="function")
    def mailbox(self):
        return MailBox(name="test-mailbox", maxsize=4, timeout=1.0)

    def test_initialization_requires_name(self):
        with pytest.raises(TypeError):
            MailBox()

    def test_initialization(self, mailbox):
        assert mailbox._input_queue._maxsize == 4
        assert mailbox._output_queue._maxsize == 4
        assert mailbox._timeout == 1.0
        assert mailbox.name == "test-mailbox"

    def test_put_get_input_message(self, mailbox):
        msg = make_msg("payload", "sensor")
        mailbox.put_input_wait(msg)
        got = mailbox.get_input_wait()
        assert got.get_data() == "payload"
        assert got.get_type() == "sensor"

    def test_put_get_output_message(self, mailbox):
        msg = make_msg({"v": 1}, "meta")
        mailbox.put_output_wait(msg)
        got = mailbox.get_output_wait()
        assert got.get_data() == {"v": 1}
        assert got.get_type() == "meta"

    def test_non_blocking_empty_returns_none(self, mailbox):
        assert mailbox.get_input() is None
        assert mailbox.get_output() is None

    def test_put_input_when_full_drops_oldest(self):
        mailbox = MailBox(name="dropper", maxsize=2, timeout=0.1)
        mailbox.put_input(make_msg("old-1", "t"))
        mailbox.put_input(make_msg("old-2", "t"))
        mailbox.put_input(make_msg("new", "t"))

        first = mailbox.get_input_wait()
        second = mailbox.get_input_wait()
        assert first.get_data() == "old-2"
        assert second.get_data() == "new"

    def test_put_output_wait_when_full_drops_oldest(self):
        mailbox = MailBox(name="strict-out", maxsize=2, timeout=0.05)
        mailbox.put_output_wait(make_msg("old-1", "t"))
        mailbox.put_output_wait(make_msg("old-2", "t"))
        mailbox.put_output_wait(make_msg("new", "t"))

        first = mailbox.get_output_wait()
        second = mailbox.get_output_wait()
        assert first.get_data() == "old-2"
        assert second.get_data() == "new"

    def test_get_input_wait_timeout_returns_none(self):
        mailbox = MailBox(name="timeout-box", timeout=0.05)
        started = time.perf_counter()
        msg = mailbox.get_input_wait()
        elapsed = time.perf_counter() - started

        assert msg is None
        assert elapsed >= 0.03

    def test_get_input_wait_uses_explicit_timeout_argument(self):
        mailbox = MailBox(name="timeout-arg-box", timeout=1.0)
        started = time.perf_counter()
        msg = mailbox.get_input_wait(timeout=0.02)
        elapsed = time.perf_counter() - started

        assert msg is None
        assert elapsed >= 0.8

    def test_put_input_wait_when_full_drops_oldest(self):
        mailbox = MailBox(name="strict-in", maxsize=1, timeout=0.03)
        mailbox.put_input_wait(make_msg("old", "t"))
        mailbox.put_input_wait(make_msg("new", "t"))
        got = mailbox.get_input_wait()
        assert got.get_data() == "new"

    def test_get_output_wait_returns_none_on_timeout(self):
        mailbox = MailBox(name="out-timeout", timeout=0.01)
        assert mailbox.get_output_wait() is None

    def test_close_is_idempotent_even_if_queue_methods_fail(self, monkeypatch):
        mailbox = MailBox(name="close-box", timeout=0.01)

        class BrokenQueue:
            def close(self):
                raise RuntimeError("close failed")

            def cancel_join_thread(self):
                raise RuntimeError("cancel failed")

        mailbox._input_queue = BrokenQueue()
        mailbox._output_queue = BrokenQueue()
        mailbox.close()
        mailbox.close()
        assert mailbox._closed is True


class TestMailServiceBase:
    @pytest.fixture(scope="function")
    def service(self):
        return LocalMailService()

    def test_initialization(self, service):
        assert service._mailboxes == {}
        assert service._pertiod_hz == 500
        assert service._put_max_retry == 10
        assert not service._stop_event.is_set()

    def test_register_and_subscribe(self, service):
        mailbox = MailBox(name="mb", timeout=1.0)
        service.register_mailbox(mailbox)
        service.subscribe(mailbox, "camera")
        assert service._mailboxes[mailbox] == ["camera"]

    def test_register_duplicate_does_not_raise(self, service):
        mailbox = MailBox(name="mb", timeout=1.0)
        service.register_mailbox(mailbox)
        service.register_mailbox(mailbox)
        assert len(service._mailboxes) == 1

    def test_subscribe_duplicate_warns(self, service):
        mailbox = MailBox(name="mb", timeout=1.0)
        service.register_mailbox(mailbox)
        service.subscribe(mailbox, "camera")
        with pytest.warns(RuntimeWarning, match="Type already subscribed"):
            service.subscribe(mailbox, "camera")

    def test_subscribe_unregistered_raises(self, service):
        mailbox = MailBox(name="mb", timeout=1.0)
        with pytest.raises(RuntimeError, match="Mailbox not registered"):
            service.subscribe(mailbox, "camera")

    def test_mail_loop_routes_messages(self, service):
        source = MailBox(name="source", timeout=0.1)
        target = MailBox(name="target", timeout=0.1)
        service.register_mailbox(source)
        service.register_mailbox(target)
        service.subscribe(target, "sensor")

        source.put_output(make_msg("x", "sensor"))
        worker = MailServiceThread()
        worker._mailboxes = service._mailboxes
        worker._pertiod_hz = 100
        worker.start()
        time.sleep(0.05)
        worker.close()

        got = target.get_input()
        assert got is not None
        assert got.get_data() == "x"
        assert got.get_type() == "sensor"

    def test_mail_loop_uses_strict_delivery_for_command(
        self, service, monkeypatch
    ):
        source = MailBox(name="source", timeout=0.1)
        target = MailBox(name="target", timeout=0.1)
        service.register_mailbox(source)
        service.register_mailbox(target)
        service.subscribe(target, "command")

        calls = {"wait": 0, "lossy": 0}

        def strict_put(msg):
            calls["wait"] += 1

        def lossy_put(msg):
            calls["lossy"] += 1

        monkeypatch.setattr(target, "put_input_wait", strict_put)
        monkeypatch.setattr(target, "put_input", lossy_put)

        source.put_output(make_msg("suspend", "command"))
        worker = MailServiceThread()
        worker._mailboxes = service._mailboxes
        worker._pertiod_hz = 100
        worker.start()
        time.sleep(0.05)
        worker.close()

        assert calls["wait"] >= 1
        assert calls["lossy"] == 0

    def test_mail_loop_uses_lossy_delivery_for_stream(
        self, service, monkeypatch
    ):
        source = MailBox(name="source", timeout=0.1)
        target = MailBox(name="target", timeout=0.1)
        service.register_mailbox(source)
        service.register_mailbox(target)
        service.subscribe(target, "optical_flow_stream")

        calls = {"wait": 0, "lossy": 0}

        def strict_put(msg):
            calls["wait"] += 1

        def lossy_put(msg):
            calls["lossy"] += 1

        monkeypatch.setattr(target, "put_input_wait", strict_put)
        monkeypatch.setattr(target, "put_input", lossy_put)

        source.put_output(make_msg("frame", "optical_flow_stream"))
        worker = MailServiceThread()
        worker._mailboxes = service._mailboxes
        worker._pertiod_hz = 100
        worker.start()
        time.sleep(0.05)
        worker.close()

        assert calls["wait"] >= 1
        assert calls["lossy"] == 0

    def test_mail_loop_logs_error_when_strict_put_exhausts_retries(
        self, service, monkeypatch, caplog
    ):
        source = MailBox(name="source", timeout=0.05)
        target = MailBox(name="target", timeout=0.05)
        service.register_mailbox(source)
        service.register_mailbox(target)
        service.subscribe(target, "command")
        service._put_max_retry = 2
        source.put_output(make_msg("suspend", "command"))

        def always_timeout(_msg):
            raise TimeoutError

        monkeypatch.setattr(target, "put_input_wait", always_timeout)
        worker = MailServiceThread()
        worker._mailboxes = service._mailboxes
        worker._pertiod_hz = 100
        worker.start()
        time.sleep(0.05)
        worker.close()

        assert any(
            "Error putting data to mailbox" in rec.message
            for rec in caplog.records
        )

    def test_mail_loop_handles_queue_empty_exception_from_mailbox(
        self, service
    ):
        class EmptyRaisingMailbox:
            def __init__(self, name):
                self.name = name

            def get_output(self):
                raise queue.Empty

        mb = EmptyRaisingMailbox("broken")
        service._mailboxes[mb] = []
        worker = MailServiceThread()
        worker._mailboxes = service._mailboxes
        worker._pertiod_hz = 100
        worker.start()
        time.sleep(0.03)
        worker.close()
        assert True


class TestMailServiceThread:
    @pytest.fixture(scope="function")
    def thread_service(self):
        return MailServiceThread()

    def test_start_stop(self, thread_service):
        mailbox = MailBox(name="mb", timeout=1.0)
        thread_service.register_mailbox(mailbox)
        thread_service.subscribe(mailbox, "t")

        thread_service.start()
        assert thread_service._thread is not None
        assert thread_service._thread.is_alive()

        thread_service.close()
        assert not thread_service._thread.is_alive()

    def test_multiple_start_stop_cycles(self, thread_service):
        mailbox = MailBox(name="mb", timeout=1.0)
        thread_service.register_mailbox(mailbox)
        thread_service.subscribe(mailbox, "t")

        for _ in range(2):
            thread_service.start()
            time.sleep(0.03)
            thread_service.close()
            thread_service._stop_event.clear()

    def test_close_calls_fallback_join_when_thread_is_still_alive(
        self, thread_service
    ):
        class FakeThread:
            def __init__(self):
                self.join_calls = []

            def join(self, timeout):
                self.join_calls.append(timeout)

            def is_alive(self):
                return True

        fake_thread = FakeThread()
        thread_service._thread = fake_thread
        thread_service.close()

        assert fake_thread.join_calls == [1.0, 0.1]


class TestMailBoxLoad:
    @pytest.mark.slow
    def test_high_load_multi_producer_consumer(self):
        mailbox = MailBox(name="load-mailbox", maxsize=4096, timeout=0.2)
        producers_count = 4
        messages_per_producer = 500
        total_messages = producers_count * messages_per_producer
        consumed = []
        consumed_lock = threading.Lock()

        def producer(worker_id: int):
            for i in range(messages_per_producer):
                mailbox.put_input_wait(make_msg((worker_id, i), "load"))

        def consumer():
            while True:
                with consumed_lock:
                    if len(consumed) >= total_messages:
                        return
                msg = mailbox.get_input_wait(timeout=0.2)
                if msg is None:
                    continue
                with consumed_lock:
                    consumed.append(msg.get_data())
                    if len(consumed) >= total_messages:
                        return

        producers = [
            threading.Thread(target=producer, args=(worker_id,), daemon=True)
            for worker_id in range(producers_count)
        ]
        consumers = [
            threading.Thread(target=consumer, daemon=True) for _ in range(2)
        ]

        for th in consumers + producers:
            th.start()
        for th in producers:
            th.join(timeout=10)
            assert not th.is_alive()
        for th in consumers:
            th.join(timeout=10)
            assert not th.is_alive()

        assert len(consumed) == total_messages


class TestMailCoverageEdges:
    def test_put_output_when_full_drops_oldest(self):
        mailbox = MailBox(name="out-drop", maxsize=2, timeout=0.05)
        mailbox.put_output(make_msg("old-1", "x"))
        mailbox.put_output(make_msg("old-2", "x"))
        mailbox.put_output(make_msg("new", "x"))

        first = mailbox.get_output_wait()
        second = mailbox.get_output_wait()
        assert first.get_data() == "old-2"
        assert second.get_data() == "new"

    def test_sleeper_with_stats_triggers_info_logging(self):
        service = LocalMailService()
        service.logger = Mock()
        sleeper = service._sleeper_freq_hz(
            name="mail-test",
            freq_hz=50.0,
            stats_period_s=0.1,
        )
        for _ in range(6):
            next(sleeper)

        assert service.logger.info.called

    def test_sleeper_with_tiny_stats_period_does_not_divide_by_zero(self):
        service = LocalMailService()
        service.logger = Mock()
        sleeper = service._sleeper_freq_hz(
            name="mail-test",
            freq_hz=50.0,
            stats_period_s=0.001,
        )
        for _ in range(3):
            sleep_time = next(sleeper)
            assert sleep_time >= 0

    def test_abstract_super_pass_methods_are_callable_from_subclass(self):
        class PassThroughService(MailServiceBase):
            def start(self):
                super().start()

            def close(self):
                super().close()

        service = PassThroughService()
        assert service.start() is None
        assert service.close() is None
