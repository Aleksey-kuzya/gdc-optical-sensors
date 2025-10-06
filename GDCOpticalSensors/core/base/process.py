from dataclasses import dataclass
import multiprocessing as mp
from typing import Callable

from GDCOpticalSensors.core.base.mail import MailBox


@dataclass
class ProcessDescriptor:
    process: mp.Process
    start_event: mp.Event
    stop_event: mp.Event
    mailbox: MailBox


class Process(mp.Process):
    def __init__(
        self,
        target: Callable,
        name: str,
        mailbox_size: int = 4,
        mailbox_timeout: float = 0.01,
    ):
        self._start_event = mp.Event()
        self._stop_event = mp.Event()
        self._mailbox = MailBox(
            name=name,
            maxsize=mailbox_size,
            timeout=mailbox_timeout,
        )

        super().__init__(
            target=target,
            args=(
                self._start_event,
                self._stop_event,
                self._mailbox,
            ),
            name=name,
            daemon=True,
        )

    def get_mailbox(self) -> MailBox:
        return self._mailbox

    def wait_is_started(self, timeout: float = 3.0) -> bool:
        return self._start_event.wait(timeout=timeout)

    def wait_is_stopped(self, timeout: float = 3.0) -> bool:
        return self._stop_event.wait(timeout=timeout)

    def is_started(self) -> bool:
        return self._start_event.is_set() and not self._stop_event.is_set()

    def stop(self):
        self._stop_event.set()
