from abc import ABC, abstractmethod
import multiprocessing as mp
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from GDCOpticalSensors.core.logger import get_logger


class MailBox:
    """Mail box."""

    def __init__(self, name: str, maxsize: int = 4, timeout: float = 0.01):
        """Initialize mail box.

        Args:
            maxsize: Maximum size of the queue.
            timeout: Timeout for the queue.
        """
        self.logger = get_logger("MailBox.{0}".format(name))
        self.name: str = name
        self._input_queue = mp.Queue(maxsize=maxsize)
        self._output_queue = mp.Queue(maxsize=maxsize)
        self._timeout = timeout

    def put_input_wait(self, data: Any, type: str):
        """Put data to input queue. Blocking.

        Args:
            data: Data to put.
            type: Type of the data.
        """
        try:
            self._input_queue.put(
                (data, type), block=True, timeout=self._timeout
            )
        except queue.Full:
            self._input_queue.get()
            self._input_queue.put(
                (data, type), block=True, timeout=self._timeout
            )

    def put_input(self, data: Any, type: str):
        """Put data to input queue. Non-blocking.

        Args:
            data: Data to put.
            type: Type of the data.
        """
        try:
            self._input_queue.put((data, type), block=False)
        except queue.Full:
            self._input_queue.get()
            self._input_queue.put((data, type), block=False)

    def get_input_wait(self) -> Tuple[Any, str]:
        """Get data from input queue. Blocking.

        Returns:
            Tuple[Any, str]: Data and type.
        """
        try:
            data, type = self._input_queue.get(
                block=True, timeout=self._timeout
            )
        except queue.Empty:
            self.logger.debug(
                "Input queue of the {0} is empty".format(self.name),
            )
            return None, None
        return data, type

    def get_input(self) -> Tuple[Any, str]:
        """Get data from input queue. Non-blocking.

        Returns:
            Tuple[Any, str]: Data and type.
        """
        try:
            return self._input_queue.get(block=False)
        except queue.Empty:
            return None, None

    def put_output_wait(self, data: Any, type: str):
        """Put data to output queue. Blocking.

        Args:
            data: Data to put.
            type: Type of the data.
        """
        try:
            self._output_queue.put(
                (data, type), block=True, timeout=self._timeout
            )
        except queue.Full:
            self._output_queue.get()
            self._output_queue.put(
                (data, type), block=True, timeout=self._timeout
            )

    def put_output(self, data: Any, type: str):
        """Put data to output queue. Non-blocking.

        Args:
            data: Data to put.
            type: Type of the data.
        """
        try:
            self._output_queue.put((data, type), block=False)
        except queue.Full:
            self._output_queue.get()
            self._output_queue.put((data, type), block=False)

    def get_output_wait(self) -> Tuple[Any, str]:
        """Get data from output queue. Blocking.

        Returns:
            Tuple[Any, str]: Data and type.
        """
        try:
            return self._output_queue.get(block=True, timeout=self._timeout)
        except queue.Empty:
            return None, None

    def get_output(self) -> Tuple[Any, str]:
        """Get data from output queue. Non-blocking.

        Returns:
            Tuple[Any, str]: Data and type.
        """
        try:
            return self._output_queue.get(block=False)
        except queue.Empty:
            return None, None


class MailServiceBase(ABC):
    """Mail service."""

    def __init__(self):
        self.logger = get_logger("MailServiceBase")

        self._mailboxes: Dict[MailBox, List[str]] = {}
        self._pertiod_hz = 500
        self._put_max_retry = 10
        self._stop_event = mp.Event()

    def _sleeper_freq_hz(
        self, name: str, freq_hz: float, stats_period_s: float = None
    ):
        it = 0
        if stats_period_s is not None:
            it_period_it = int(stats_period_s * freq_hz)

        period_s = 1 / freq_hz
        start_time = time.perf_counter()
        next_time = start_time + period_s

        while True:
            it += 1
            if stats_period_s is not None and it % it_period_it == 0:
                end_time = time.perf_counter()
                self.logger.info(
                    f"{name} freq, hz: {it_period_it / (end_time - start_time)}",
                )
                start_time = end_time

            current_time = time.perf_counter()
            sleep_time = next_time - current_time - 0.0001
            sleep_time = sleep_time if sleep_time > 0 else 0
            next_time += period_s

            yield sleep_time

    def _mail_loop(self):
        sleeper = self._sleeper_freq_hz(
            name="mail",
            freq_hz=self._pertiod_hz,
            stats_period_s=10.0,
        )

        def put_data(mb: MailBox, data: Any, type: str):
            for _ in range(self._put_max_retry):
                try:
                    mb.put_input_wait(data, type)
                    break
                except TimeoutError as e:
                    continue
            else:
                self.logger.error(
                    f"Error putting data to mailbox",
                )

        while not self._stop_event.is_set():
            mail_cache: Dict[str, List[Any]] = {}

            # Get all data from mailboxes
            for mb in self._mailboxes:
                try:
                    data, type = mb.get_output()
                except queue.Empty:
                    # Queue is empty, continue to next mailbox
                    continue
                if data is None or type is None:
                    continue

                if type not in mail_cache:
                    mail_cache[type] = []
                mail_cache[type].append(data)

            # Put data to mailboxes
            for type in mail_cache:
                for mb in self._mailboxes:
                    if type in self._mailboxes[mb]:
                        for data in mail_cache[type]:
                            put_data(mb, data, type)

            sleep_time = next(sleeper)
            time.sleep(sleep_time)

    def register_mailbox(self, mailbox: MailBox):
        if mailbox in self._mailboxes:
            self.logger.warning("Mailbox already registered")
            return

        self._mailboxes[mailbox] = []
        self.logger.info("Mailbox {0} registered".format(mailbox.name))

    def subscribe(self, mailbox: MailBox, type: str):
        mb = self._mailboxes[mailbox] if mailbox in self._mailboxes else None
        if mb is None:
            raise RuntimeError("Mailbox not registered")
        if type in mb:
            import warnings

            warnings.warn("Type already subscribed", RuntimeWarning)
        mb.append(type)

    @abstractmethod
    def start(self):
        pass

    @abstractmethod
    def close(self):
        pass


class MailServiceThread(MailServiceBase):
    """Mail service thread."""

    def __init__(self):
        super().__init__()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._mail_loop)
        self._thread.daemon = True  # Make it a daemon thread
        self._thread.start()

    def close(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                # For daemon threads, we can't terminate them
                # Just wait a bit more and let them finish naturally
                self._thread.join(timeout=0.1)
