from dataclasses import dataclass
import multiprocessing as mp
from typing import Callable

from GDCOpticalSensors.core.base.mail import MailBox
from GDCOpticalSensors.core.logger import get_logger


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
        self._logger = get_logger(f"Process.{name}")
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

    def stop_and_join(self, timeout: float = 1.0, force: bool = True) -> bool:
        """
        Мягко попросить процесс завершиться (stop_event), подождать timeout.
        Если не завершился и force=True — terminate/kill.

        Returns:
            bool: True если процесс остановлен, False если пришлось форсировать
            и он всё равно жив.
        """
        try:
            self.stop()
        except Exception:
            # stop_event может быть уже закрыт при интерпретатор shutdown
            self._logger.warning(
                "Failed to set stop event for process %s",
                self.name,
                exc_info=True,
            )

        # ВАЖНО: закрываем очереди ДО join/terminate, иначе feeder-thread
        # mp.Queue может зависнуть в write() (читатель уже умер), и процесс
        # не завершится.
        try:
            self._mailbox.close()
        except Exception:
            self._logger.warning(
                "Failed to close mailbox for process %s",
                self.name,
                exc_info=True,
            )

        try:
            self.join(timeout=timeout)
        except Exception:
            self._logger.warning(
                "Failed to join process %s after soft stop",
                self.name,
                exc_info=True,
            )

        if not self.is_alive():
            return True

        if not force:
            return False

        # Форсируем: terminate -> join -> (если есть) kill
        try:
            self._logger.warning(
                "Process did not stop in %.2fs, terminating...", timeout
            )
            self.terminate()
        except Exception:
            self._logger.warning(
                "Failed to terminate process %s",
                self.name,
                exc_info=True,
            )

        try:
            self.join(timeout=timeout)
        except Exception:
            self._logger.warning(
                "Failed to join process %s after terminate",
                self.name,
                exc_info=True,
            )

        if not self.is_alive():
            return True

        # Python 3.12: mp.Process.kill() доступен
        if hasattr(self, "kill"):
            try:
                self._logger.error(
                    "Process still alive after terminate, killing..."
                )
                self.kill()
            except Exception:
                self._logger.warning(
                    "Failed to kill process %s",
                    self.name,
                    exc_info=True,
                )
            try:
                self.join(timeout=timeout)
            except Exception:
                self._logger.warning(
                    "Failed to join process %s after kill",
                    self.name,
                    exc_info=True,
                )

        return not self.is_alive()
