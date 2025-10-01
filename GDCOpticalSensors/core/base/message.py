import time
from typing import Any


class Message:
    def __init__(self, type: str, data: Any, timestamp: float = None):
        if timestamp is None:
            self._timestamp = time.perf_counter()
        else:
            self._timestamp = timestamp
        self._data = data
        self._type = type

    def get_data(self):
        return self._data

    def get_type(self):
        return self._type

    def get_timestamp(self):
        return self._timestamp
