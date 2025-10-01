import asyncio
from ipaddress import IPv4Address
import json
import logging
import os
import time

from pydantic import BaseModel, Field, ValidationError
import pytest

# Importing the tested module
from GDCOpticalSensors.config import manager as m


# --- Test configuration model ---


class CameraConfig(BaseModel):
    host: IPv4Address = IPv4Address("127.0.0.1")
    port: int = 8000


class ConfigForTest(BaseModel):
    version: int = 1
    name: str = "default"
    camera: CameraConfig = Field(default_factory=CameraConfig)


# --- Fixtures ---


@pytest.fixture(autouse=True)
def stub_logger(monkeypatch):
    """Overriding get_logger."""

    def _get_logger(name: str):
        return logging.getLogger(name)

    monkeypatch.setattr(m, "get_logger", _get_logger)
    yield


@pytest.fixture
def config_path(tmp_path):
    return tmp_path / "config.json"


@pytest.fixture
def AsyncMgr(monkeypatch):
    """Config manager with overriding get_config_type."""

    class _Mgr(m.AsyncConfigManager):
        @classmethod
        def get_config_type(cls):
            return ConfigForTest

    # isolation of internal state between tests
    _Mgr._config = None
    _Mgr._path = str(m.CONFIG_PATH)
    return _Mgr


# --- Tests ---


@pytest.mark.asyncio
async def test_load_creates_default_and_saves(AsyncMgr, config_path):
    cfg = await AsyncMgr.load(str(config_path))
    assert isinstance(cfg, ConfigForTest)
    assert config_path.exists()

    # file really corresponds to model_dump()
    on_disk = json.loads(config_path.read_text(encoding="utf-8"))
    assert on_disk == cfg.model_dump(mode="json")


@pytest.mark.asyncio
async def test_get_then_reload(AsyncMgr, config_path):
    await AsyncMgr.load(str(config_path))
    c1 = await AsyncMgr.get()
    assert isinstance(c1, ConfigForTest)

    c2 = await AsyncMgr.reload()
    assert isinstance(c2, ConfigForTest)
    # object may be the same, but data matches
    assert c2.model_dump() == c1.model_dump()


@pytest.mark.asyncio
async def test_patch_updates_nested_and_validates(AsyncMgr, config_path):
    await AsyncMgr.load(str(config_path))
    cfg = await AsyncMgr.patch({"camera": {"port": 9001}})
    assert cfg.camera.port == 9001

    # Patch, violating types, causes ValidationError
    with pytest.raises(ValidationError):
        await AsyncMgr.patch({"camera": {"port": "not-a-number"}})


@pytest.mark.asyncio
async def test_set_dotted_path(AsyncMgr, config_path):
    await AsyncMgr.load(str(config_path))
    cfg = await AsyncMgr.set("camera.host", IPv4Address("10.0.0.5"))
    assert str(cfg.camera.host) == "10.0.0.5"


@pytest.mark.asyncio
async def test_update_from_env_parses_json_bool_int_and_strings(
    AsyncMgr, config_path, monkeypatch
):
    await AsyncMgr.load(str(config_path))
    monkeypatch.setenv("GDC_VERSION", "2")
    monkeypatch.setenv("GDC_NAME", "sensor-A")
    monkeypatch.setenv("GDC_CAMERA__PORT", "9000")
    monkeypatch.setenv("GDC_CAMERA__HOST", '"192.168.0.10"')  # as JSON string

    cfg = await AsyncMgr.update_from_env(prefix="GDC_")
    assert cfg.version == 2
    assert cfg.name == "sensor-A"
    assert cfg.camera.port == 9000
    assert str(cfg.camera.host) == "192.168.0.10"


@pytest.mark.asyncio
async def test_ipv4address_encoding_on_save(AsyncMgr, config_path):
    await AsyncMgr.load(str(config_path))
    await AsyncMgr.set("camera.host", IPv4Address("8.8.8.8"))
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    # In the file is stored a string
    assert raw["camera"]["host"] == "8.8.8.8"


@pytest.mark.asyncio
async def test_normalization_resaves(AsyncMgr, config_path):
    # Write "bad" file — Pydantic normalizes it, manager will resave it
    bad = {
        "version": "1",
        "name": "x",
        "camera": {"host": "127.0.0.1", "port": "8001"},
    }
    config_path.write_text(json.dumps(bad), encoding="utf-8")

    cfg = await AsyncMgr.load(str(config_path))
    assert isinstance(cfg, ConfigForTest)
    assert cfg.version == 1
    assert cfg.camera.port == 8001

    # Check that on the disk is already normalized dump
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    assert raw == cfg.model_dump(mode="json")


@pytest.mark.asyncio
async def test_concurrent_saves_respect_file_lock(AsyncMgr, config_path):
    await AsyncMgr.load(str(config_path))

    async def writer(port):
        try:
            await AsyncMgr.patch({"camera": {"port": port}}, save=True)
            return True
        except (BlockingIOError, TimeoutError):
            # This is normal - file lock may be occupied
            return False

    # Write different values in parallel — some may fail due to lock
    results = await asyncio.gather(
        *(writer(9000 + i) for i in range(5)), return_exceptions=True
    )

    # At least one operation should have been successful
    successful_writes = sum(1 for r in results if r is True)
    assert successful_writes > 0, "At least one write should succeed"

    # File is valid and parses
    cfg2 = await AsyncMgr.reload()
    assert 9000 <= cfg2.camera.port <= 9004


# --- Additional tests for increased coverage ---


@pytest.mark.asyncio
async def test_encode_unsupported_type():
    """Test for _encode with unsupported type."""
    with pytest.raises(TypeError, match="Type <class 'int'> not serializable"):
        m.BaseConfigManager._encode(123)


@pytest.mark.asyncio
async def test_ensure_dir_not_a_directory_error(AsyncMgr, tmp_path):
    """Test for case when path exists, but is not a directory."""
    # Create a file instead of a directory
    file_path = tmp_path / "not_a_dir"
    file_path.write_text("test")

    # Try to create a file in this "path"
    config_path = file_path / "config.json"

    with pytest.raises(
        NotADirectoryError, match="exists and is not a directory"
    ):
        await AsyncMgr._ensure_dir(str(config_path))


@pytest.mark.asyncio
async def test_acquire_file_lock_timeout(AsyncMgr, tmp_path, monkeypatch):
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
        await AsyncMgr._acquire_file_lock(str(config_path), timeout=30.0)


@pytest.mark.asyncio
async def test_acquire_file_lock_other_error(AsyncMgr, tmp_path, monkeypatch):
    """Test for other errors when acquiring file lock."""
    config_path = tmp_path / "config.json"

    # Mock os.open to cause an error
    def mock_open(*args, **kwargs):
        raise OSError("Permission denied")

    monkeypatch.setattr("os.open", mock_open)

    with pytest.raises(OSError, match="Permission denied"):
        await AsyncMgr._acquire_file_lock(str(config_path))


@pytest.mark.asyncio
async def test_release_file_lock_cleanup(AsyncMgr, tmp_path, monkeypatch):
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
    await AsyncMgr._release_file_lock(fd, lock_path)


@pytest.mark.asyncio
async def test_get_without_load(AsyncMgr, config_path):
    """Test for get() without prior loading."""
    # Reset state and set correct path
    AsyncMgr._config = None
    AsyncMgr._path = str(config_path)

    cfg = await AsyncMgr.get()
    assert isinstance(cfg, ConfigForTest)
    assert config_path.exists()


@pytest.mark.asyncio
async def test_patch_without_load(AsyncMgr, config_path):
    """Test for patch() without prior loading."""
    # Reset state and set correct path
    AsyncMgr._config = None
    AsyncMgr._path = str(config_path)

    cfg = await AsyncMgr.patch({"version": 2})
    assert cfg.version == 2
    assert isinstance(cfg, ConfigForTest)


@pytest.mark.asyncio
async def test_update_from_env_invalid_json(
    AsyncMgr, config_path, monkeypatch
):
    """Test for update_from_env with invalid JSON."""
    await AsyncMgr.load(str(config_path))

    # Set variable with invalid JSON
    monkeypatch.setenv("GDC_VERSION", '{"invalid": json}')

    # Should cause ValidationError when validating
    with pytest.raises(ValidationError):
        await AsyncMgr.update_from_env(prefix="GDC_")


@pytest.mark.asyncio
async def test_update_from_env_empty_prefix(AsyncMgr, config_path):
    """Test for update_from_env with empty prefix."""
    await AsyncMgr.load(str(config_path))

    cfg = await AsyncMgr.update_from_env(prefix="")
    assert isinstance(cfg, ConfigForTest)


@pytest.mark.asyncio
async def test_update_from_env_double_underscore(
    AsyncMgr, config_path, monkeypatch
):
    """Test for update_from_env with double underscores."""
    await AsyncMgr.load(str(config_path))

    monkeypatch.setenv("GDC_CAMERA__PORT", "9000")
    monkeypatch.setenv("GDC__VERSION", "5")

    cfg = await AsyncMgr.update_from_env(prefix="GDC_")
    assert cfg.camera.port == 9000
    # GDC__VERSION should be ignored due to empty part
