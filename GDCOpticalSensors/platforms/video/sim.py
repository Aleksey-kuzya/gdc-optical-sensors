"""
SimVideoInput - Virtual video input for SITL simulation.

Provides synthetic camera frames by rendering a textured plane from above,
simulating what an optical flow camera would see on a real drone.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from GDCOpticalSensors.core.base.video import VideoInputBase


def _cv2_has(*names: str) -> bool:
    return all(hasattr(cv2, name) for name in names)


def _nearest_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    src_h, src_w = image.shape[:2]
    x_idx = np.clip(
        np.floor(np.linspace(0, src_w - 1, width)).astype(np.int32),
        0,
        src_w - 1,
    )
    y_idx = np.clip(
        np.floor(np.linspace(0, src_h - 1, height)).astype(np.int32),
        0,
        src_h - 1,
    )
    return image[y_idx[:, None], x_idx[None, :]]


def _to_gray(frame_bgr: np.ndarray) -> np.ndarray:
    if _cv2_has("cvtColor", "COLOR_BGR2GRAY"):
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    b = frame_bgr[:, :, 0].astype(np.float32)
    g = frame_bgr[:, :, 1].astype(np.float32)
    r = frame_bgr[:, :, 2].astype(np.float32)
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    return np.clip(gray, 0, 255).astype(np.uint8)


def _draw_line_np(
    image: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    color: Tuple[int, int, int],
):
    x1, y1 = p1
    x2, y2 = p2
    steps = max(abs(x2 - x1), abs(y2 - y1), 1)
    xs = np.linspace(x1, x2, steps + 1).astype(np.int32)
    ys = np.linspace(y1, y2, steps + 1).astype(np.int32)
    h, w = image.shape[:2]
    mask = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    image[ys[mask], xs[mask]] = np.array(color, dtype=np.uint8)


def _draw_circle_np(
    image: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    color: Tuple[int, int, int],
):
    cx, cy = center
    h, w = image.shape[:2]
    y_min = max(0, cy - radius)
    y_max = min(h, cy + radius + 1)
    x_min = max(0, cx - radius)
    x_max = min(w, cx + radius + 1)
    yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    image[y_min:y_max, x_min:x_max][mask] = np.array(color, dtype=np.uint8)


def _blend_weighted(
    img1: np.ndarray,
    alpha: float,
    img2: np.ndarray,
    beta: float,
    gamma: float = 0.0,
) -> np.ndarray:
    if _cv2_has("addWeighted"):
        return cv2.addWeighted(img1, alpha, img2, beta, gamma)
    mixed = (
        img1.astype(np.float32) * alpha
        + img2.astype(np.float32) * beta
        + gamma
    )
    return np.clip(mixed, 0, 255).astype(np.uint8)


@dataclass
class CameraState:
    """Current state of the virtual camera."""

    x: float = 0.0
    y: float = 0.0
    altitude: float = 5.0
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0

    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    roll_rate: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0


@dataclass
class SimulationState:
    """Full simulation state shared between components."""

    camera: CameraState = field(default_factory=CameraState)
    time_s: float = 0.0
    frame_count: int = 0


class TextureGenerator:
    """Generates or loads textures for the ground plane."""

    @staticmethod
    def create_checkerboard(
        size: int = 2048,
        tile_size: int = 64,
        color1: Tuple[int, int, int] = (200, 200, 200),
        color2: Tuple[int, int, int] = (100, 100, 100),
    ) -> np.ndarray:
        """Create a checkerboard pattern texture."""
        tiles = size // tile_size
        row_idx = np.arange(tiles)
        mask = (row_idx[:, None] + row_idx[None, :]) % 2 == 0
        mask = np.kron(mask, np.ones((tile_size, tile_size), dtype=bool))
        mask = mask[:size, :size]
        texture = np.where(
            mask[..., None],
            np.array(color1, dtype=np.uint8),
            np.array(color2, dtype=np.uint8),
        )
        return texture

    @staticmethod
    def create_noise_texture(
        size: int = 2048,
        scale: float = 0.1,
    ) -> np.ndarray:
        """Create a high-quality procedural noise texture for optical flow.

        Uses multi-scale Perlin-like noise (Gaussian blur layers) for better
        texture detail and natural appearance.
        """
        texture = np.zeros((size, size, 3), dtype=np.uint8)

        # Create base noise
        base_noise = np.random.randint(0, 256, (size, size), dtype=np.uint8)

        if _cv2_has("GaussianBlur"):
            # Multi-layer noise: coarse + fine details
            sigma = max(1.0, size * scale)
            coarse = cv2.GaussianBlur(base_noise, (0, 0), sigma)
            fine = cv2.GaussianBlur(base_noise, (0, 0), sigma / 2)

            # Blend coarse and fine for detail
            blurred = cv2.addWeighted(coarse, 0.6, fine, 0.4, 0)
        else:
            blurred = base_noise

        # Apply to all channels with slight variation
        for c in range(3):
            # Add random variation per channel for more natural look
            channel_noise = np.random.randint(
                0, 64, (size, size), dtype=np.int16
            )
            texture[:, :, c] = np.clip(
                blurred.astype(np.int16) + channel_noise, 0, 255
            ).astype(np.uint8)

        return texture

    @staticmethod
    def create_grid_with_markers(
        size: int = 2048,
        grid_size: int = 128,
        marker_spacing: int = 512,
    ) -> np.ndarray:
        """Create a grid texture with position markers for debugging."""
        texture = np.full((size, size, 3), 180, dtype=np.uint8)

        for i in range(0, size, grid_size):
            if _cv2_has("line"):
                cv2.line(texture, (0, i), (size, i), (120, 120, 120), 1)
                cv2.line(texture, (i, 0), (i, size), (120, 120, 120), 1)
            else:
                _draw_line_np(texture, (0, i), (size - 1, i), (120, 120, 120))
                _draw_line_np(texture, (i, 0), (i, size - 1), (120, 120, 120))

        for i in range(0, size, marker_spacing):
            for j in range(0, size, marker_spacing):
                if _cv2_has("circle"):
                    cv2.circle(texture, (j, i), 20, (50, 50, 200), -1)
                else:
                    _draw_circle_np(texture, (j, i), 20, (50, 50, 200))
                label = "{0},{1}".format(
                    i // marker_spacing,
                    j // marker_spacing,
                )
                if _cv2_has("putText", "FONT_HERSHEY_SIMPLEX"):
                    cv2.putText(
                        texture,
                        label,
                        (j + 25, i + 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        1,
                    )

        return texture

    @staticmethod
    def create_meter_grid_pattern(
        size: int = 2048,
        meters_per_cell: float = 1.0,
        map_size_m: float = 100.0,
        pattern_strength: float = 0.3,
        draw_coordinates: bool = True,
    ) -> np.ndarray:
        """Create an infinite meter-based grid pattern with coordinate labels.

        Args:
            size: Texture size in pixels
            meters_per_cell: Physical size of each grid cell in meters
            map_size_m: Total map size in meters (for coordinate calculation)
            pattern_strength: Strength of the checkerboard pattern (0.0-1.0)
            draw_coordinates: Whether to draw coordinates in cell centers

        Returns:
            BGR texture with meter-based grid
        """
        texture = np.full((size, size, 3), 210, dtype=np.uint8)

        # Calculate pixels per meter
        pixels_per_meter = size / map_size_m
        cell_size_px = int(meters_per_cell * pixels_per_meter)

        # Ensure minimum cell size for visibility
        if cell_size_px < 8:
            cell_size_px = 8

        # Create checkerboard pattern for visual texture
        if pattern_strength > 0:
            tiles_h = (size + cell_size_px - 1) // cell_size_px
            tiles_w = (size + cell_size_px - 1) // cell_size_px
            row_idx = np.arange(tiles_h)
            col_idx = np.arange(tiles_w)
            mask = (row_idx[:, None] + col_idx[None, :]) % 2 == 0

            pattern_color_light = int(220 - 20 * pattern_strength)
            pattern_color_dark = int(200 - 30 * pattern_strength)

            for i in range(tiles_h):
                for j in range(tiles_w):
                    y_start = i * cell_size_px
                    y_end = min((i + 1) * cell_size_px, size)
                    x_start = j * cell_size_px
                    x_end = min((j + 1) * cell_size_px, size)

                    if y_end > y_start and x_end > x_start:
                        color = (
                            pattern_color_light
                            if mask[i, j]
                            else pattern_color_dark
                        )
                        texture[y_start:y_end, x_start:x_end] = color

        # Draw grid lines and labels
        half_map = map_size_m / 2.0

        # First, draw all grid lines
        for cell_idx in range((size + cell_size_px - 1) // cell_size_px + 1):
            pos_px = cell_idx * cell_size_px

            if pos_px < size:
                # Draw grid lines (main lines darker)
                line_color = (80, 80, 80)
                if cell_idx % 2 == 0:
                    line_width = 2
                else:
                    line_width = 1

                if _cv2_has("line"):
                    cv2.line(
                        texture,
                        (0, pos_px),
                        (size - 1, pos_px),
                        line_color,
                        line_width,
                    )
                    cv2.line(
                        texture,
                        (pos_px, 0),
                        (pos_px, size - 1),
                        line_color,
                        line_width,
                    )
                else:
                    _draw_line_np(
                        texture, (0, pos_px), (size - 1, pos_px), line_color
                    )
                    _draw_line_np(
                        texture, (pos_px, 0), (pos_px, size - 1), line_color
                    )

                # Draw meter labels at 2-cell intervals for clarity
                if cell_idx % 2 == 0:
                    meter_value = int(cell_idx * meters_per_cell - half_map)
                    label = f"{meter_value}m"

                    if _cv2_has("putText", "FONT_HERSHEY_SIMPLEX"):
                        # Y-axis label (left side)
                        if pos_px < size - 20:
                            cv2.putText(
                                texture,
                                label,
                                (8, min(pos_px + 16, size - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (40, 40, 40),
                                1,
                            )
                        # X-axis label (top side)
                        if pos_px < size - 40:
                            cv2.putText(
                                texture,
                                label,
                                (min(pos_px + 8, size - 40), 18),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (40, 40, 40),
                                1,
                            )

        # Draw coordinates in center of each cell (format: "x; y")
        if draw_coordinates and _cv2_has("putText", "FONT_HERSHEY_SIMPLEX"):
            cells_count = (size + cell_size_px - 1) // cell_size_px
            for row_idx in range(cells_count):
                for col_idx in range(cells_count):
                    # Calculate center of cell
                    center_x_px = col_idx * cell_size_px + cell_size_px // 2
                    center_y_px = row_idx * cell_size_px + cell_size_px // 2

                    # Skip if center is outside texture
                    if center_x_px >= size or center_y_px >= size:
                        continue

                    # Calculate meter coordinates (relative to map center)
                    x_m = int(col_idx * meters_per_cell - half_map)
                    y_m = int(row_idx * meters_per_cell - half_map)

                    coord_label = "{0}; {1}".format(x_m, y_m)

                    # Determine text color based on background
                    is_light = (row_idx + col_idx) % 2 == 0
                    text_color = (60, 60, 60) if is_light else (140, 140, 140)

                    # Get text size to center it properly
                    text_size, _ = cv2.getTextSize(
                        coord_label,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        1,
                    )
                    text_width, text_height = text_size

                    # Position text at cell center
                    text_x = center_x_px - text_width // 2
                    text_y = center_y_px + text_height // 2

                    cv2.putText(
                        texture,
                        coord_label,
                        (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        text_color,
                        1,
                    )

        return texture

    @staticmethod
    def load_texture(path: str, size: int = 2048) -> np.ndarray:
        """Load texture from file and resize if needed."""
        texture = None
        if _cv2_has("imread", "IMREAD_COLOR"):
            texture = cv2.imread(path, cv2.IMREAD_COLOR)
        if texture is None and path.lower().endswith((".tif", ".tiff")):
            # GeoTIFF fallback path when OpenCV build lacks TIFF support.
            try:
                import tifffile

                arr = tifffile.imread(path)
                if arr.ndim == 2:
                    arr = np.stack([arr, arr, arr], axis=-1)
                elif arr.ndim == 3 and arr.shape[2] > 3:
                    arr = arr[:, :, :3]
                texture = arr.astype(np.uint8, copy=False)
            except Exception:
                try:
                    import rasterio

                    with rasterio.open(path) as ds:
                        if ds.count >= 3:
                            rgb = ds.read([1, 2, 3])
                            texture = np.moveaxis(rgb, 0, -1).astype(np.uint8)
                        else:
                            g = ds.read(1).astype(np.uint8)
                            texture = np.stack([g, g, g], axis=-1)
                except Exception:
                    texture = None
        if texture is None:
            raise FileNotFoundError(f"Cannot load texture: {path}")
        if texture.shape[0] != size or texture.shape[1] != size:
            if _cv2_has("resize"):
                texture = cv2.resize(texture, (size, size))
            else:
                texture = _nearest_resize(texture, size, size)
        return texture


class OpenCVRenderer:
    """Renderer using OpenCV homography with full 3D camera orientation."""

    def __init__(
        self,
        texture: np.ndarray,
        map_size_m: float,
        camera_fov_deg: float,
        output_width: int,
        output_height: int,
        rotation_deg: int = 0,
    ):
        self._texture = texture
        self._texture_gray = _to_gray(texture)
        self._texture_size = texture.shape[0]
        self._map_size_m = map_size_m
        self._fov_rad = math.radians(camera_fov_deg)
        self._output_width = output_width
        self._output_height = output_height
        self._rotation_deg = rotation_deg % 360
        self._rotation_rad = math.radians(self._rotation_deg)
        self._use_cv2_perspective = _cv2_has(
            "getPerspectiveTransform",
            "warpPerspective",
            "BORDER_REPLICATE",
        )

        self._pixels_per_meter = self._texture_size / map_size_m
        self._dst_pts = np.array(
            [
                [0, 0],
                [self._output_width, 0],
                [self._output_width, self._output_height],
                [0, self._output_height],
            ],
            dtype=np.float32,
        )

    def _compute_transform(self, state: CameraState) -> np.ndarray:
        """Compute perspective transform via 3D ray-ground intersection.

        Projects four camera sensor corners through the rotated camera
        (roll, pitch, yaw) onto the ground plane z=0, then builds a
        homography from those texture-space points to the output rectangle.
        """
        half_fov_h = self._fov_rad / 2
        aspect = self._output_width / self._output_height
        half_fov_v = math.atan(math.tan(half_fov_h) / aspect)

        tan_h = math.tan(half_fov_h)
        tan_v = math.tan(half_fov_v)

        # Corner ray directions in camera frame.
        # At zero attitude the optical axis points along world -Z (downward).
        corners_cam = [
            (-tan_h, -tan_v, -1.0),
            (tan_h, -tan_v, -1.0),
            (tan_h, tan_v, -1.0),
            (-tan_h, tan_v, -1.0),
        ]
        if self._rotation_deg != 0:
            # Apply in-plane camera rotation (image rotation) to sensor rays.
            # This avoids projective stretching for 90/270 degree rotations.
            cr2 = math.cos(self._rotation_rad)
            sr2 = math.sin(self._rotation_rad)
            rotated_corners = []
            for dx_c, dy_c, dz_c in corners_cam:
                rdx = dx_c * cr2 - dy_c * sr2
                rdy = dx_c * sr2 + dy_c * cr2
                rotated_corners.append((rdx, rdy, dz_c))
            corners_cam = rotated_corners

        # ATTITUDE roll/pitch are body-frame rotations.
        # For downward-looking camera projection we use opposite sign for
        # pitch/roll to match visual tilt direction in the image.
        roll = -state.roll_rad
        pitch = -state.pitch_rad
        yaw = state.yaw_rad

        # Rotation matrix R = Rz(yaw) · Ry(pitch) · Rx(roll)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)

        R00 = cy * cp
        R01 = cy * sp * sr - sy * cr
        R02 = cy * sp * cr + sy * sr
        R10 = sy * cp
        R11 = sy * sp * sr + cy * cr
        R12 = sy * sp * cr - cy * sr
        R20 = -sp
        R21 = cp * sr
        R22 = cp * cr

        alt = state.altitude
        ox = state.x
        oy = state.y
        half_map = self._map_size_m / 2
        ppm = self._pixels_per_meter

        src_pts = []
        for dx_c, dy_c, dz_c in corners_cam:
            dx = R00 * dx_c + R01 * dy_c + R02 * dz_c
            dy = R10 * dx_c + R11 * dy_c + R12 * dz_c
            dz = R20 * dx_c + R21 * dy_c + R22 * dz_c

            if dz >= 0:
                dz = -0.001
            t = -alt / dz

            px = (ox + t * dx + half_map) * ppm
            py = (oy + t * dy + half_map) * ppm
            src_pts.append([px, py])

        src_pts = np.array(src_pts, dtype=np.float32)
        return cv2.getPerspectiveTransform(src_pts, self._dst_pts)

    def render(self, state: CameraState) -> np.ndarray:
        """Render a BGR frame from the camera's perspective."""
        if not self._use_cv2_perspective:
            return self._render_fallback(state, grayscale=False)
        matrix = self._compute_transform(state)
        frame = cv2.warpPerspective(
            self._texture,
            matrix,
            (self._output_width, self._output_height),
            borderMode=cv2.BORDER_REPLICATE,
        )
        return self._add_drone_position_overlay(frame, state)

    def _add_drone_position_overlay(
        self, frame: np.ndarray, state: CameraState
    ) -> np.ndarray:
        """Add drone position info to top-right corner."""
        if not _cv2_has("putText", "FONT_HERSHEY_SIMPLEX"):
            return frame

        # Display drone position in meters (relative to map center)
        drone_x_m = int(round(state.x))
        drone_y_m = int(round(state.y))

        # Create overlay text in same format as grid coordinates
        overlay_text = "[{0}; {1}]".format(drone_x_m, drone_y_m)

        # Get text size
        text_size, _ = cv2.getTextSize(
            overlay_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            1,
        )
        text_width, text_height = text_size

        # Position in top-right corner with margin
        margin = 10
        text_x = self._output_width - text_width - margin
        text_y = text_height + margin

        # Add text in dark gray (same style as grid coordinates)
        cv2.putText(
            frame,
            overlay_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (60, 60, 60),
            1,
        )

        return frame

    def render_grayscale(self, state: CameraState) -> np.ndarray:
        """Render a grayscale frame (avoids BGR->NV12->Gray roundtrip)."""
        if not self._use_cv2_perspective:
            return self._render_fallback(state, grayscale=True)
        matrix = self._compute_transform(state)
        frame = cv2.warpPerspective(
            self._texture_gray,
            matrix,
            (self._output_width, self._output_height),
            borderMode=cv2.BORDER_REPLICATE,
        )
        return self._add_drone_position_overlay_gray(frame, state)

    def _add_drone_position_overlay_gray(
        self, frame: np.ndarray, state: CameraState
    ) -> np.ndarray:
        """Add drone position info to top-right corner of grayscale frame."""
        if not _cv2_has("putText", "FONT_HERSHEY_SIMPLEX"):
            return frame

        # Display drone position in meters (relative to map center)
        drone_x_m = int(round(state.x))
        drone_y_m = int(round(state.y))

        # Create overlay text in same format as grid coordinates
        overlay_text = "[{0}; {1}]".format(drone_x_m, drone_y_m)

        # Get text size
        text_size, _ = cv2.getTextSize(
            overlay_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            1,
        )
        text_width, text_height = text_size

        # Position in top-right corner with margin
        margin = 10
        text_x = self._output_width - text_width - margin
        text_y = text_height + margin

        # Add text in light gray (same style as grid coordinates)
        cv2.putText(
            frame,
            overlay_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (140, 140, 140),
            1,
        )

        return frame

    def _render_fallback(
        self,
        state: CameraState,
        *,
        grayscale: bool,
    ) -> np.ndarray:
        """Fallback renderer used when cv2 perspective APIs are unavailable."""
        half_map = self._map_size_m / 2.0
        ppm = self._pixels_per_meter
        size = self._texture_size
        cx = int((state.x + half_map) * ppm) % size
        cy = int((state.y + half_map) * ppm) % size

        scale = max(0.05, min(1.0, 5.0 / max(state.altitude, 0.5)))
        win_w = max(16, int(size * scale))
        win_h = max(16, int(win_w * self._output_height / self._output_width))
        y0 = cy - win_h // 2
        x0 = cx - win_w // 2
        ys = (np.arange(y0, y0 + win_h) % size).astype(np.int32)
        xs = (np.arange(x0, x0 + win_w) % size).astype(np.int32)
        patch = self._texture[ys[:, None], xs[None, :]]

        total_yaw = state.yaw_rad + self._rotation_rad
        k = int(round(total_yaw / (math.pi / 2.0))) % 4
        if k:
            patch = np.rot90(patch, k=k)

        frame = _nearest_resize(patch, self._output_width, self._output_height)
        if grayscale:
            return _to_gray(frame)
        return frame


class PyBulletRenderer:
    """Physics-based renderer using PyBullet for more realistic simulation."""

    def __init__(
        self,
        texture: np.ndarray,
        map_size_m: float,
        camera_fov_deg: float,
        output_width: int,
        output_height: int,
        physics_hz: int = 240,
    ):
        self._texture = texture
        self._map_size_m = map_size_m
        self._fov_deg = camera_fov_deg
        self._output_width = output_width
        self._output_height = output_height
        self._physics_hz = physics_hz

        self._bullet_client = None
        self._plane_id = None
        self._initialized = False

    def initialize(self):
        """Initialize PyBullet simulation."""
        try:
            import pybullet as p
            import pybullet_data
        except ImportError as e:
            raise ImportError(
                "PyBullet not installed. Install with: pip install pybullet"
            ) from e

        self._bullet_client = p
        self._physics_client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / self._physics_hz)

        self._plane_id = p.loadURDF("plane.urdf")

        self._apply_texture()
        self._initialized = True

    def _apply_texture(self):
        """Apply the loaded texture to the ground plane."""
        import tempfile

        p = self._bullet_client
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp_path = f.name
            cv2.imwrite(tmp_path, self._texture)
        try:
            tex_id = p.loadTexture(tmp_path)
            if tex_id >= 0:
                p.changeVisualShape(self._plane_id, -1, textureUniqueId=tex_id)
        finally:
            import os

            os.unlink(tmp_path)

    def cleanup(self):
        """Cleanup PyBullet resources."""
        if self._bullet_client and self._initialized:
            self._bullet_client.disconnect()
            self._initialized = False

    def render(self, state: CameraState) -> np.ndarray:
        """Render a frame using PyBullet's built-in renderer."""
        if not self._initialized:
            self.initialize()

        p = self._bullet_client

        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[state.x, state.y, 0],
            distance=state.altitude,
            yaw=math.degrees(state.yaw_rad),
            pitch=-90 + math.degrees(state.pitch_rad),
            roll=math.degrees(state.roll_rad),
            upAxisIndex=2,
        )

        aspect = self._output_width / self._output_height
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=self._fov_deg,
            aspect=aspect,
            nearVal=0.1,
            farVal=1000.0,
        )

        _, _, rgb_img, _, _ = p.getCameraImage(
            width=self._output_width,
            height=self._output_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_TINY_RENDERER,
        )

        frame_rgb = np.array(rgb_img, dtype=np.uint8).reshape(
            (self._output_height, self._output_width, 4)
        )
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGBA2BGR)

        return frame_bgr


def bgr_to_nv12(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR frame to NV12 format."""
    height, width = frame_bgr.shape[:2]
    if _cv2_has("cvtColor", "COLOR_BGR2YUV_I420"):
        frame_yuv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YUV_I420)
        y_plane = frame_yuv[:height]
        u_plane = frame_yuv[height : height + height // 4].reshape(
            (height // 2, width // 2)
        )
        v_plane = frame_yuv[height + height // 4 :].reshape(
            (height // 2, width // 2)
        )
    else:
        h2 = (height // 2) * 2
        w2 = (width // 2) * 2
        bgr = frame_bgr[:h2, :w2].astype(np.float32)
        b = bgr[:, :, 0]
        g = bgr[:, :, 1]
        r = bgr[:, :, 2]
        y_plane = np.clip(0.114 * b + 0.587 * g + 0.299 * r, 0, 255).astype(
            np.uint8
        )
        u_full = np.clip(-0.169 * r - 0.331 * g + 0.5 * b + 128.0, 0, 255)
        v_full = np.clip(0.5 * r - 0.419 * g - 0.081 * b + 128.0, 0, 255)
        u_plane = (
            u_full.reshape(h2 // 2, 2, w2 // 2, 2)
            .mean(axis=(1, 3))
            .astype(np.uint8)
        )
        v_plane = (
            v_full.reshape(h2 // 2, 2, w2 // 2, 2)
            .mean(axis=(1, 3))
            .astype(np.uint8)
        )
        if h2 != height or w2 != width:
            y_full = np.zeros((height, width), dtype=np.uint8)
            y_full[:h2, :w2] = y_plane
            y_plane = y_full

    uv_h = height // 2
    uv_w = (width + 1) // 2
    u_src = u_plane[:uv_h, : min(uv_w, u_plane.shape[1])]
    v_src = v_plane[:uv_h, : min(uv_w, v_plane.shape[1])]
    if u_src.shape[1] < uv_w:
        pad = uv_w - u_src.shape[1]
        u_src = np.pad(u_src, ((0, 0), (0, pad)), mode="edge")
        v_src = np.pad(v_src, ((0, 0), (0, pad)), mode="edge")

    uv_interleaved = np.empty((uv_h, width), dtype=np.uint8)
    uv_interleaved[:, 0::2] = u_src[:, : uv_interleaved[:, 0::2].shape[1]]
    uv_interleaved[:, 1::2] = v_src[:, : uv_interleaved[:, 1::2].shape[1]]

    return np.vstack([y_plane, uv_interleaved])


class SimVideoInput(VideoInputBase):
    """
    Virtual video input for SITL simulation.

    Renders synthetic camera frames from a textured ground plane,
    simulating what an optical flow camera would see.
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        fov_deg: float = 60.0,
        map_size_m: float = 100.0,
        texture_path: str = "",
        tile_repeat: int = 10,
        engine: str = "opencv",
        physics_hz: int = 240,
        initial_altitude: float = 5.0,
        rotation_deg: int = 0,
        grid_enabled: bool = True,
        meters_per_grid_line: Optional[float] = None,
        grid_pattern_strength: float = 0.2,
        noise_enabled: bool = True,
        grid_coordinates_enabled: bool = True,
        shared_state: Optional[SimulationState] = None,
    ):
        super().__init__(name="SimVideoInput")

        self._width = width
        self._height = height
        self._fps = fps
        self._fov_deg = fov_deg
        self._map_size_m = map_size_m
        self._texture_path = texture_path
        self._tile_repeat = tile_repeat
        self._engine = engine
        self._physics_hz = physics_hz
        self._initial_altitude = initial_altitude
        self._rotation_deg = rotation_deg
        self._grid_enabled = grid_enabled
        self._meters_per_grid_line = meters_per_grid_line
        self._grid_pattern_strength = grid_pattern_strength
        self._noise_enabled = noise_enabled
        self._grid_coordinates_enabled = grid_coordinates_enabled

        self._state = shared_state or SimulationState()
        self._state.camera.altitude = initial_altitude

        self._texture: Optional[np.ndarray] = None
        self._renderer = None
        self._opened = False
        self._last_frame_time: float = 0.0
        self._frame_interval: float = 1.0 / fps
        self._external_state_updates: bool = False

    def get_state(self) -> SimulationState:
        """Get current simulation state (for external control)."""
        return self._state

    def set_camera_position(self, x: float, y: float, altitude: float):
        """Set camera position."""
        self._state.camera.x = x
        self._state.camera.y = y
        self._state.camera.altitude = altitude

    def set_camera_velocity(self, vx: float, vy: float, vz: float = 0.0):
        """Set camera velocity (m/s)."""
        self._state.camera.vx = vx
        self._state.camera.vy = vy
        self._state.camera.vz = vz

    def set_camera_orientation(
        self,
        yaw_rad: float = 0.0,
        pitch_rad: float = 0.0,
        roll_rad: float = 0.0,
    ):
        """Set camera orientation."""
        self._state.camera.yaw_rad = yaw_rad
        self._state.camera.pitch_rad = pitch_rad
        self._state.camera.roll_rad = roll_rad

    def update_camera_state(self, camera_state: CameraState):
        """Update full camera state from external simulator/SITL source."""
        cam = self._state.camera
        cam.x = float(camera_state.x)
        cam.y = float(camera_state.y)
        cam.altitude = max(0.5, float(camera_state.altitude))
        cam.yaw_rad = float(camera_state.yaw_rad)
        cam.pitch_rad = float(camera_state.pitch_rad)
        cam.roll_rad = float(camera_state.roll_rad)
        cam.vx = float(camera_state.vx)
        cam.vy = float(camera_state.vy)
        cam.vz = float(camera_state.vz)
        cam.roll_rate = float(camera_state.roll_rate)
        cam.pitch_rate = float(camera_state.pitch_rate)
        cam.yaw_rate = float(camera_state.yaw_rate)
        self._external_state_updates = True

    def _load_or_create_texture(self) -> np.ndarray:
        """Load texture from file or create procedural texture."""
        # High-quality 4K texture for better detail (2x resolution)
        texture_size = 4096

        if self._texture_path:
            try:
                self.logger.info(f"Loading texture from: {self._texture_path}")
                return TextureGenerator.load_texture(
                    self._texture_path, texture_size
                )
            except FileNotFoundError:
                self.logger.warning(
                    "Texture not found: %s, using procedural",
                    self._texture_path,
                )

        if not self._grid_enabled:
            self.logger.info(
                "Creating procedural noise texture (grid disabled)"
            )
            return TextureGenerator.create_noise_texture(
                size=texture_size, scale=0.005
            )

        self.logger.info(
            "Creating high-quality procedural meter-based grid texture"
        )
        # Calculate meters per cell
        if self._meters_per_grid_line is not None:
            meters_per_cell = self._meters_per_grid_line
        else:
            meters_per_cell = max(
                0.5, self._map_size_m / (self._tile_repeat * 4)
            )

        base = TextureGenerator.create_meter_grid_pattern(
            size=texture_size,
            meters_per_cell=meters_per_cell,
            map_size_m=self._map_size_m,
            pattern_strength=self._grid_pattern_strength,
            draw_coordinates=self._grid_coordinates_enabled,
        )

        if self._noise_enabled:
            # Create high-detail noise texture
            noise = TextureGenerator.create_noise_texture(
                size=texture_size, scale=0.005
            )
            # Increase noise contribution for better texture detail
            texture = _blend_weighted(base, 0.6, noise, 0.4, 0.0)
            self.logger.info(
                "High-quality grid texture created: 4096x4096, %.2f "
                "meters per cell, pattern_strength=%.1f, noise=enabled, "
                "infinite tiling via BORDER_REPLICATE",
                meters_per_cell,
                self._grid_pattern_strength,
            )
        else:
            texture = base
            self.logger.info(
                "High-quality grid texture created: 4096x4096, "
                "%.2f meters per cell, pattern_strength=%.1f, "
                "noise=disabled, infinite tiling via "
                "BORDER_REPLICATE",
                meters_per_cell,
                self._grid_pattern_strength,
            )

        return texture

    def _open_impl(self):
        """Open the virtual video input."""
        self._texture = self._load_or_create_texture()

        if self._engine == "pybullet":
            try:
                self._renderer = PyBulletRenderer(
                    texture=self._texture,
                    map_size_m=self._map_size_m,
                    camera_fov_deg=self._fov_deg,
                    output_width=self._width,
                    output_height=self._height,
                    physics_hz=self._physics_hz,
                )
                self._renderer.initialize()
                self.logger.info("Using PyBullet renderer")
            except ImportError:
                self.logger.warning(
                    "PyBullet not available, falling back to OpenCV renderer"
                )
                self._engine = "opencv"

        if self._engine == "opencv":
            self._renderer = OpenCVRenderer(
                texture=self._texture,
                map_size_m=self._map_size_m,
                camera_fov_deg=self._fov_deg,
                output_width=self._width,
                output_height=self._height,
                rotation_deg=self._rotation_deg,
            )
            self.logger.info("Using OpenCV renderer")

        self._opened = True
        self._last_frame_time = time.perf_counter()
        self.logger.info(
            "SimVideoInput opened: %sx%s@%sfps, engine=%s, map=%sm",
            self._width,
            self._height,
            self._fps,
            self._engine,
            self._map_size_m,
        )

    def _close_impl(self):
        """Close the virtual video input."""
        if isinstance(self._renderer, PyBulletRenderer):
            self._renderer.cleanup()
        self._renderer = None
        self._texture = None
        self._opened = False

    def _is_opened_impl(self) -> bool:
        """Check if video input is opened."""
        return self._opened

    def _get_shape_impl(self) -> Tuple[int, int, int]:
        """Get shape of video (height, width, channels)."""
        return (self._height, self._width, 3)

    def _update_physics(self, dt: float):
        """Update camera position based on velocity."""
        cam = self._state.camera
        cam.x += cam.vx * dt
        cam.y += cam.vy * dt
        cam.altitude = max(0.5, cam.altitude + cam.vz * dt)
        cam.yaw_rad += cam.yaw_rate * dt

        half_map = self._map_size_m / 2
        cam.x = max(-half_map * 0.9, min(half_map * 0.9, cam.x))
        cam.y = max(-half_map * 0.9, min(half_map * 0.9, cam.y))

    def _wait_for_frame_interval(self) -> float:
        """Wait until next frame interval and return dt."""
        current_time = time.perf_counter()
        dt = current_time - self._last_frame_time
        time_to_next_frame = self._frame_interval - dt
        if time_to_next_frame > 0.001:
            time.sleep(time_to_next_frame)
            current_time = time.perf_counter()
            dt = current_time - self._last_frame_time
        self._last_frame_time = current_time
        if not self._external_state_updates:
            self._update_physics(dt)
        self._state.time_s += dt
        self._state.frame_count += 1
        return dt

    def _get_frame_impl(self) -> np.ndarray:
        """Get next frame from virtual camera (NV12 format)."""
        self._wait_for_frame_interval()
        frame_bgr = self._renderer.render(self._state.camera)
        return bgr_to_nv12(frame_bgr)

    def get_frame_grayscale(self) -> Optional[np.ndarray]:
        """Get next frame as grayscale, skipping NV12 roundtrip."""
        self._wait_for_frame_interval()
        if isinstance(self._renderer, OpenCVRenderer):
            return self._renderer.render_grayscale(self._state.camera)
        frame_bgr = self._renderer.render(self._state.camera)
        return _to_gray(frame_bgr)


def create_sim_video_input_from_config(config) -> SimVideoInput:
    """Create SimVideoInput from simulation config."""
    sim_cfg = config.simulation
    cam_cfg = sim_cfg.camera
    map_cfg = sim_cfg.map
    phys_cfg = sim_cfg.physics
    init_cfg = sim_cfg.initial_state

    return SimVideoInput(
        width=cam_cfg.width,
        height=cam_cfg.height,
        fps=cam_cfg.fps,
        fov_deg=cam_cfg.fov_deg,
        map_size_m=map_cfg.size_m,
        texture_path=map_cfg.texture_path,
        tile_repeat=map_cfg.tile_repeat,
        engine=sim_cfg.engine,
        physics_hz=phys_cfg.physics_hz,
        initial_altitude=init_cfg.altitude_m,
        rotation_deg=int(getattr(cam_cfg, "rotation_deg", 0)),
        grid_enabled=getattr(map_cfg, "grid_enabled", True),
        meters_per_grid_line=getattr(map_cfg, "meters_per_grid_line", None),
        grid_pattern_strength=getattr(map_cfg, "grid_pattern_strength", 0.2),
        noise_enabled=getattr(map_cfg, "noise_enabled", True),
        grid_coordinates_enabled=getattr(
            map_cfg, "grid_coordinates_enabled", True
        ),
    )
