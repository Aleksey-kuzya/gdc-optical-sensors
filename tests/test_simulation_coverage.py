"""Extra coverage tests for simulation modules."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from GDCOpticalSensors.config.optical_flow import Config
from GDCOpticalSensors.platforms.sim.controller import (
    ManualSimulationController,
    simulation_controller_loop,
    SimulationController,
)
import GDCOpticalSensors.platforms.sim.controller as sim_controller_module
from GDCOpticalSensors.platforms.video.sim import (
    _blend_weighted,
    _nearest_resize,
    _to_gray,
    bgr_to_nv12,
    CameraState,
    create_sim_video_input_from_config,
    OpenCVRenderer,
    PyBulletRenderer,
    SimVideoInput,
    TextureGenerator,
)
import GDCOpticalSensors.platforms.video.sim as sim_video_module


class _FakeSynth:
    def __init__(self, rf_data=None):
        self._rf_data = rf_data
        self.state = None

    def set_state(self, state):
        self.state = state

    def get_rangefinder_data(self, _t):
        return self._rf_data


class _FakeMav:
    def __init__(self):
        self.request_data_stream_send = Mock()
        self.command_long_send = Mock()
        self.heartbeat_send = Mock()


class _FakeConn:
    def __init__(self, recv=None):
        self.mav = _FakeMav()
        self.target_system = 1
        self.target_component = 1
        self.wait_heartbeat = Mock()
        self.close = Mock()
        self._recv = list(recv or [])

    def recv_match(self, blocking=False):
        _ = blocking
        if self._recv:
            return self._recv.pop(0)
        return None


def test_video_helpers_fallback_paths(monkeypatch):
    bgr = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    monkeypatch.setattr(sim_video_module, "_cv2_has", lambda *names: False)

    gray = _to_gray(bgr)
    assert gray.shape == (1, 2)

    resized = _nearest_resize(np.zeros((2, 2, 3), dtype=np.uint8), 4, 3)
    assert resized.shape == (3, 4, 3)

    mixed = _blend_weighted(
        np.zeros((2, 2, 3), dtype=np.uint8),
        0.5,
        np.full((2, 2, 3), 100, dtype=np.uint8),
        0.5,
        0.0,
    )
    assert mixed.dtype == np.uint8
    assert int(mixed.mean()) > 0


def test_texture_generator_and_nv12_fallback(monkeypatch):
    monkeypatch.setattr(sim_video_module, "_cv2_has", lambda *names: False)
    texture = TextureGenerator.create_grid_with_markers(
        size=64,
        grid_size=16,
        marker_spacing=32,
    )
    assert texture.shape == (64, 64, 3)
    assert int(texture.min()) < int(texture.max())

    bgr = np.random.randint(0, 255, (5, 7, 3), dtype=np.uint8)
    nv12 = bgr_to_nv12(bgr)
    assert nv12.shape == (5 + 2, 7)


def test_renderer_fallback_and_rotation():
    texture = TextureGenerator.create_checkerboard(size=128, tile_size=8)
    renderer = OpenCVRenderer(
        texture=texture,
        map_size_m=20.0,
        camera_fov_deg=60.0,
        output_width=64,
        output_height=48,
        rotation_deg=90,
    )
    renderer._use_cv2_perspective = False

    state = CameraState(x=2.0, y=1.0, altitude=4.0, yaw_rad=1.57)
    frame = renderer.render(state)
    gray = renderer.render_grayscale(state)
    assert frame.shape == (48, 64, 3)
    assert gray.shape == (48, 64)


def test_load_texture_resizes_without_cv2_resize(monkeypatch, tmp_path):
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(
        sim_video_module,
        "_cv2_has",
        lambda *names: names == ("imread", "IMREAD_COLOR"),
    )
    monkeypatch.setattr(
        sim_video_module.cv2,
        "imread",
        lambda *_: img,
        raising=False,
    )
    monkeypatch.setattr(
        sim_video_module.cv2,
        "IMREAD_COLOR",
        1,
        raising=False,
    )
    out = TextureGenerator.load_texture(str(tmp_path / "a.png"), size=16)
    assert out.shape == (16, 16, 3)


def test_load_texture_missing_raises(monkeypatch):
    monkeypatch.setattr(
        sim_video_module,
        "_cv2_has",
        lambda *names: names == ("imread", "IMREAD_COLOR"),
    )
    monkeypatch.setattr(
        sim_video_module.cv2, "imread", lambda *_: None, raising=False
    )
    monkeypatch.setattr(
        sim_video_module.cv2,
        "IMREAD_COLOR",
        1,
        raising=False,
    )
    try:
        TextureGenerator.load_texture("/tmp/definitely-missing.png", size=16)
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass


def test_pybullet_renderer_initialize_raises_when_missing(monkeypatch):
    original_import = __import__

    def _import(name, *args, **kwargs):
        if name == "pybullet":
            raise ImportError("missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _import)
    renderer = PyBulletRenderer(
        texture=np.zeros((16, 16, 3), dtype=np.uint8),
        map_size_m=10.0,
        camera_fov_deg=60.0,
        output_width=16,
        output_height=16,
    )
    try:
        renderer.initialize()
        assert False, "initialize should raise ImportError"
    except ImportError:
        pass


def test_sim_video_pybullet_fallback_to_opencv(monkeypatch):
    video = SimVideoInput(width=32, height=24, fps=60, engine="pybullet")
    monkeypatch.setattr(
        video,
        "_load_or_create_texture",
        lambda: np.zeros((64, 64, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        sim_video_module.PyBulletRenderer,
        "initialize",
        lambda self: (_ for _ in ()).throw(ImportError("no pybullet")),
    )
    video.open()
    assert video._engine == "opencv"
    video.close()


def _build_controller(monkeypatch, rf_data=None, recv=None):
    mailbox = Mock()
    monkeypatch.setattr(
        sim_controller_module.OpticalFlowSyncConfigManager,
        "load",
        lambda: Config(),
    )
    monkeypatch.setattr(
        sim_controller_module,
        "create_sensor_synthesizer_from_config",
        lambda _cfg: _FakeSynth(rf_data=rf_data),
    )
    controller = SimulationController(
        mailbox=mailbox, mavlink_url="udp:127.0.0.1:1"
    )
    controller._conn = _FakeConn(recv=recv)
    return controller, mailbox


def test_simulation_controller_connect_request_and_disconnect(monkeypatch):
    fake_conn = _FakeConn()
    monkeypatch.setattr(
        sim_controller_module.mavutil,
        "mavlink_connection",
        lambda *_args, **_kwargs: fake_conn,
    )
    monkeypatch.setattr(
        sim_controller_module.OpticalFlowSyncConfigManager,
        "load",
        lambda: Config(),
    )
    monkeypatch.setattr(
        sim_controller_module,
        "create_sensor_synthesizer_from_config",
        lambda _cfg: _FakeSynth(),
    )
    controller = SimulationController(mailbox=Mock())
    controller.connect()
    assert fake_conn.wait_heartbeat.called
    assert fake_conn.mav.request_data_stream_send.called
    assert fake_conn.mav.command_long_send.called
    controller.disconnect()
    assert fake_conn.close.called


def test_simulation_controller_request_stream_errors(monkeypatch):
    controller, _ = _build_controller(monkeypatch)
    controller._conn.mav.request_data_stream_send.side_effect = RuntimeError(
        "x"
    )
    controller._conn.mav.command_long_send.side_effect = RuntimeError("y")
    controller._request_telemetry_streams()
    assert controller._conn.mav.request_data_stream_send.called
    assert controller._conn.mav.command_long_send.called


def test_simulation_controller_message_and_publish_paths(monkeypatch):
    rf = SimpleNamespace(distance_cm=123)
    local_msg = SimpleNamespace(
        get_type=lambda: "LOCAL_POSITION_NED",
        x=1.0,
        y=2.0,
        z=-3.0,
        vx=0.1,
        vy=0.2,
        vz=-0.3,
    )
    attitude_msg = SimpleNamespace(
        get_type=lambda: "ATTITUDE",
        roll=0.1,
        pitch=0.2,
        yaw=0.3,
        rollspeed=0.01,
        pitchspeed=0.02,
        yawspeed=0.03,
    )
    controller, mailbox = _build_controller(
        monkeypatch,
        rf_data=rf,
        recv=[local_msg, attitude_msg, None],
    )
    controller._attitude_zero_samples_target = 1
    controller.run_once()
    assert mailbox.put_output.call_count >= 2


def test_simulation_controller_process_none_and_global(monkeypatch):
    controller, _ = _build_controller(monkeypatch)
    controller._process_mavlink_message(None)
    msg = SimpleNamespace(
        get_type=lambda: "GLOBAL_POSITION_INT",
        relative_alt=1234,
    )
    controller._process_mavlink_message(msg)
    assert controller.get_state().camera.altitude > 1.0


def test_simulation_controller_attitude_before_calibration(monkeypatch):
    controller, _ = _build_controller(monkeypatch)
    controller._attitude_zero_samples_target = 999
    msg = SimpleNamespace(
        get_type=lambda: "ATTITUDE",
        roll=0.8,
        pitch=0.7,
        yaw=0.3,
        rollspeed=0.01,
        pitchspeed=0.02,
        yawspeed=0.03,
    )
    controller._process_mavlink_message(msg)
    state = controller.get_state()
    assert state.camera.roll_rad == 0.0
    assert state.camera.pitch_rad == 0.0


def test_simulation_controller_heartbeat_interval(monkeypatch):
    controller, _ = _build_controller(monkeypatch)
    times = iter([10.0, 10.1, 11.2])
    monkeypatch.setattr(
        sim_controller_module.time, "monotonic", lambda: next(times)
    )
    controller._send_heartbeat()
    controller._send_heartbeat()
    controller._send_heartbeat()
    assert controller._conn.mav.heartbeat_send.call_count == 2


def test_simulation_controller_permission_fallback(monkeypatch):
    monkeypatch.setattr(
        sim_controller_module.OpticalFlowSyncConfigManager,
        "load",
        lambda: (_ for _ in ()).throw(PermissionError("denied")),
    )
    monkeypatch.setattr(
        sim_controller_module,
        "create_sensor_synthesizer_from_config",
        lambda _cfg: _FakeSynth(),
    )
    controller = SimulationController(mailbox=Mock())
    assert isinstance(controller._config, Config)


def test_manual_controller_orientation_and_mailbox(monkeypatch):
    mailbox = Mock()
    monkeypatch.setattr(
        sim_controller_module.OpticalFlowSyncConfigManager,
        "load",
        lambda: Config(),
    )
    monkeypatch.setattr(
        sim_controller_module,
        "create_sensor_synthesizer_from_config",
        lambda _cfg: _FakeSynth(rf_data=SimpleNamespace(distance_cm=55)),
    )
    controller = ManualSimulationController(mailbox=mailbox)
    controller.set_orientation(yaw_rad=1.0, pitch_rad=0.2, roll_rad=0.1)
    controller.update(dt=0.2)
    state = controller.get_state()
    assert state.camera.yaw_rad > 0.0
    assert mailbox.put_output.called


def test_sim_video_grayscale_non_opencv_renderer(monkeypatch):
    video = SimVideoInput(width=32, height=24, fps=1000, engine="opencv")
    video._opened = True
    video._last_frame_time = 0.0
    monkeypatch.setattr(sim_video_module.time, "perf_counter", lambda: 1.0)

    class _Renderer:
        def render(self, _state):
            return np.zeros((24, 32, 3), dtype=np.uint8)

    video._renderer = _Renderer()
    gray = video.get_frame_grayscale()
    assert gray.shape == (24, 32)


def test_create_sim_video_input_from_config():
    cfg = Config()
    cfg.simulation.camera.width = 111
    cfg.simulation.camera.height = 77
    cfg.simulation.camera.fps = 55
    cfg.simulation.camera.fov_deg = 80.0
    cfg.simulation.map.size_m = 33.0
    cfg.simulation.map.texture_path = "/tmp/tx.png"
    cfg.simulation.map.tile_repeat = 5
    cfg.simulation.engine = "opencv"
    cfg.simulation.physics.physics_hz = 120
    cfg.simulation.initial_state.altitude_m = 9.0
    cfg.simulation.camera.rotation_deg = 180

    video = create_sim_video_input_from_config(cfg)
    assert video._width == 111
    assert video._height == 77
    assert video._fps == 55


def test_simulation_controller_loop_runs_and_finally(monkeypatch):
    class _DummyController:
        def __init__(self, mailbox, mavlink_url):
            _ = mailbox, mavlink_url
            self.connect = Mock()
            self.disconnect = Mock()
            self.run_once = Mock()

    start_event = Mock()
    stop_event = Mock()
    stop_event.is_set.side_effect = [False, True]

    cfg = Config()
    cfg.simulation.sitl.mavlink_port_out = 14599
    monkeypatch.setattr(
        sim_controller_module.OpticalFlowSyncConfigManager,
        "load",
        lambda: cfg,
    )
    monkeypatch.setattr(
        sim_controller_module, "SimulationController", _DummyController
    )

    simulation_controller_loop(start_event, stop_event, Mock())
    assert start_event.set.called
    assert start_event.clear.called


def test_simulation_controller_loop_keyboard_interrupt(monkeypatch):
    class _DummyController:
        def __init__(self, mailbox, mavlink_url):
            _ = mailbox, mavlink_url

        def connect(self):
            raise KeyboardInterrupt()

        def disconnect(self):
            pass

    cfg = Config()
    monkeypatch.setattr(
        sim_controller_module.OpticalFlowSyncConfigManager,
        "load",
        lambda: cfg,
    )
    monkeypatch.setattr(
        sim_controller_module, "SimulationController", _DummyController
    )
    simulation_controller_loop(Mock(), Mock(), Mock())


def test_simulation_controller_loop_exception_path(monkeypatch):
    class _DummyController:
        def __init__(self, mailbox, mavlink_url):
            _ = mailbox, mavlink_url

        def connect(self):
            pass

        def disconnect(self):
            pass

        def run_once(self):
            raise RuntimeError("boom")

    start_event = Mock()
    stop_event = Mock()
    stop_event.is_set.return_value = False
    cfg = Config()
    monkeypatch.setattr(
        sim_controller_module.OpticalFlowSyncConfigManager,
        "load",
        lambda: cfg,
    )
    monkeypatch.setattr(
        sim_controller_module, "SimulationController", _DummyController
    )
    simulation_controller_loop(start_event, stop_event, Mock())
    assert start_event.set.called
