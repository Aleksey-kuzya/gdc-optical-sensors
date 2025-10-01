from ipaddress import IPv4Address
import json
import logging
import os
import threading
import time

from pydantic import BaseModel, Field, ValidationError
import pytest

from GDCOpticalSensors.config import manager as m


class CameraConfig(BaseModel):
    host: IPv4Address = IPv4Address("127.0.0.1")
    port: int = 8000


class ConfigForTest(BaseModel):
    version: int = 1
    name: str = "default"
    camera: CameraConfig = Field(default_factory=CameraConfig)


@pytest.fixture(autouse=True)
def stub_logger(monkeypatch):
    def _get_logger(name: str):
        return logging.getLogger(name)

    monkeypatch.setattr(m, "get_logger", _get_logger)
    yield


@pytest.fixture
def config_path(tmp_path):
    return tmp_path / "config.json"


@pytest.fixture
def SyncMgr():
    class _Mgr(m.SyncConfigManager):
        @classmethod
        def get_config_type(cls):
            return ConfigForTest

    _Mgr._config = None
    _Mgr._path = str(m.CONFIG_PATH)
    return _Mgr


def test_load_creates_default_and_saves(SyncMgr, config_path):
    cfg = SyncMgr.load(str(config_path))
    assert isinstance(cfg, ConfigForTest)
    assert config_path.exists()
    on_disk = json.loads(config_path.read_text(encoding="utf-8"))
    assert on_disk == cfg.model_dump(mode="json")


def test_get_then_reload(SyncMgr, config_path):
    SyncMgr.load(str(config_path))
    c1 = SyncMgr.get()
    c2 = SyncMgr.reload()
    assert isinstance(c1, ConfigForTest) and isinstance(c2, ConfigForTest)
    assert c1.model_dump() == c2.model_dump()


def test_patch_and_set(SyncMgr, config_path):
    SyncMgr.load(str(config_path))
    cfg = SyncMgr.patch({"camera": {"port": 9001}})
    assert cfg.camera.port == 9001

    cfg = SyncMgr.set("camera.host", IPv4Address("1.1.1.1"))
    assert str(cfg.camera.host) == "1.1.1.1"

    with pytest.raises(ValidationError):
        SyncMgr.patch({"version": "oops"})


def test_update_from_env(SyncMgr, config_path, monkeypatch):
    SyncMgr.load(str(config_path))
    monkeypatch.setenv("GDC_VERSION", "5")
    monkeypatch.setenv("GDC_CAMERA__PORT", "8100")
    monkeypatch.setenv("GDC_CAMERA__HOST", '"10.10.0.2"')
    cfg = SyncMgr.update_from_env("GDC_")
    assert cfg.version == 5
    assert cfg.camera.port == 8100
    assert str(cfg.camera.host) == "10.10.0.2"


def test_ipv4encoding_on_save(SyncMgr, config_path):
    SyncMgr.load(str(config_path))
    SyncMgr.set("camera.host", IPv4Address("8.8.4.4"))
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    assert raw["camera"]["host"] == "8.8.4.4"


def test_normalization_resaves(SyncMgr, config_path):
    bad = {
        "version": "1",
        "name": "x",
        "camera": {"host": "127.0.0.1", "port": "8001"},
    }
    config_path.write_text(json.dumps(bad), encoding="utf-8")

    cfg = SyncMgr.load(str(config_path))
    assert isinstance(cfg, ConfigForTest)
    assert cfg.version == 1 and cfg.camera.port == 8001

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    assert raw == cfg.model_dump(mode="json")


def test_multithread_saves_respect_file_lock(SyncMgr, config_path):
    SyncMgr.load(str(config_path))

    results = []

    def writer(p):
        try:
            SyncMgr.patch({"camera": {"port": p}}, save=True)
            results.append(True)
        except (BlockingIOError, TimeoutError):
            # This is normal - file lock may be occupied
            results.append(False)

    threads = [
        threading.Thread(target=writer, args=(8200 + i,)) for i in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # At least one operation should have been successful
    successful_writes = sum(1 for r in results if r is True)
    assert successful_writes > 0, "At least one write should succeed"

    cfg = SyncMgr.reload()
    assert 8200 <= cfg.camera.port <= 8204


# --- Additional tests for increased coverage ---


def test_encode_unsupported_type():
    """Test for _encode with unsupported type."""
    with pytest.raises(TypeError, match="Type <class 'int'> not serializable"):
        m.BaseConfigManager._encode(123)


def test_ensure_dir_not_a_directory_error(SyncMgr, tmp_path):
    """Test for case when path exists, but is not a directory."""
    # Create a file instead of a directory
    file_path = tmp_path / "not_a_dir"
    file_path.write_text("test")

    # Try to create a file in this "path"
    config_path = file_path / "config.json"

    with pytest.raises(
        NotADirectoryError, match="exists and is not a directory"
    ):
        SyncMgr._ensure_dir(str(config_path))


def test_acquire_file_lock_timeout(SyncMgr, tmp_path, monkeypatch):
    """Test for timeout when acquiring file lock."""
    config_path = tmp_path / "config.json"

    # Mock fcntl.flock to always return EAGAIN (lock is occupied)
    def mock_flock(fd, operation):
        raise BlockingIOError(11, "Resource temporarily unavailable")

    monkeypatch.setattr("fcntl.flock", mock_flock)

    # Mock time.time to simulate timeout
    call_count = 0
    start_time = time.time()

    def mock_time():
        nonlocal call_count
        call_count += 1
        # After several attempts, return time that exceeds timeout
        if call_count > 5:
            return start_time + 35.0  # more than LOCK_TIMEOUT (30.0)
        return start_time + call_count * 0.1  # gradually increase time

    monkeypatch.setattr(time, "time", mock_time)

    with pytest.raises(
        TimeoutError, match="Could not acquire file lock within"
    ):
        SyncMgr._acquire_file_lock(str(config_path), timeout=30.0)


def test_acquire_file_lock_other_error(SyncMgr, tmp_path, monkeypatch):
    """Test for other errors when acquiring file lock."""
    config_path = tmp_path / "config.json"

    # Mock os.open to cause an error
    def mock_open(*args, **kwargs):
        raise OSError("Permission denied")

    monkeypatch.setattr("os.open", mock_open)

    with pytest.raises(OSError, match="Permission denied"):
        SyncMgr._acquire_file_lock(str(config_path))


def test_release_file_lock_cleanup(SyncMgr, tmp_path, monkeypatch):
    """Test for cleanup when releasing file lock."""
    config_path = tmp_path / "config.json"

    # Create a lock file
    lock_path = f"{config_path}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC)

    # Mock fcntl.flock to cause an error
    def mock_flock(*args, **kwargs):
        raise OSError("Lock error")

    monkeypatch.setattr("fcntl.flock", mock_flock)

    # Should pass without errors (best effort cleanup)
    SyncMgr._release_file_lock(fd, lock_path)


def test_get_without_load(SyncMgr, config_path):
    """Test for get() without prior loading."""
    # Reset state and set correct path
    SyncMgr._config = None
    SyncMgr._path = str(config_path)

    cfg = SyncMgr.get()
    assert isinstance(cfg, ConfigForTest)
    assert config_path.exists()


def test_patch_without_load(SyncMgr, config_path):
    """Test for patch() without prior loading."""
    # Reset state and set correct path
    SyncMgr._config = None
    SyncMgr._path = str(config_path)

    cfg = SyncMgr.patch({"version": 2})
    assert cfg.version == 2
    assert isinstance(cfg, ConfigForTest)


def test_update_from_env_invalid_json(SyncMgr, config_path, monkeypatch):
    """Test for update_from_env with invalid JSON."""
    SyncMgr.load(str(config_path))

    # Set variable with invalid JSON
    monkeypatch.setenv("GDC_VERSION", '{"invalid": json}')

    # Should cause ValidationError when validating
    with pytest.raises(ValidationError):
        SyncMgr.update_from_env(prefix="GDC_")


def test_update_from_env_empty_prefix(SyncMgr, config_path):
    """Test for update_from_env with empty prefix."""
    SyncMgr.load(str(config_path))

    cfg = SyncMgr.update_from_env(prefix="")
    assert isinstance(cfg, ConfigForTest)


def test_update_from_env_double_underscore(SyncMgr, config_path, monkeypatch):
    """Test for update_from_env with double underscores."""
    SyncMgr.load(str(config_path))

    monkeypatch.setenv("GDC_CAMERA__PORT", "9000")
    monkeypatch.setenv("GDC__VERSION", "5")

    cfg = SyncMgr.update_from_env(prefix="GDC_")
    assert cfg.camera.port == 9000
    # GDC__VERSION should be ignored due to empty part
