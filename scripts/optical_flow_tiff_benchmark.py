#!/usr/bin/env python3
"""
Offline benchmark for OpticalFlow kernel validation using GeoTIFF datasets.

This script:
1. Reads tiles from a large TIFF using windowed I/O (no full RAM load)
2. Generates frame pairs with known (ground-truth) pixel shifts
3. Runs the OpticalFlow kernel on each pair
4. Computes metrics: MAE, P95, pass-rate
5. Outputs JSON report and console summary

Usage:
    python scripts/optical_flow_tiff_benchmark.py \\
        --tiff ../datasets/zwin/ortho.tif \\
        --tile-size 640 \\
        --num-samples 100 \\
        --max-shift 20 \\
        --tolerance 2.0 \\
        --output benchmark_results.json
"""

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


try:
    import tifffile

    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False

try:
    import rasterio
    from rasterio.windows import Window

    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

# Add project root to path for direct import without package installation
sys.path.insert(0, str(Path(__file__).parent.parent))

# Mock logger if package logger unavailable (e.g., missing dependencies)
try:
    from GDCOpticalSensors.core.logger import get_logger
except ImportError:
    import logging

    logging.basicConfig(level=logging.INFO)

    def get_logger(name: str):
        return logging.getLogger(name)

    # Patch the module so OpticalFlow can import it
    import types

    fake_logger_module = types.ModuleType("GDCOpticalSensors.core.logger")
    fake_logger_module.get_logger = get_logger
    sys.modules["GDCOpticalSensors.core.logger"] = fake_logger_module
    sys.modules["GDCOpticalSensors.core"] = types.ModuleType(
        "GDCOpticalSensors.core"
    )
    sys.modules["GDCOpticalSensors"] = types.ModuleType("GDCOpticalSensors")

from GDCOpticalSensors.kernel.optical_flow import OpticalFlow  # noqa: E402


@dataclass
class SampleResult:
    """Result for a single frame pair evaluation."""

    sample_id: int
    tile_x: int
    tile_y: int
    gt_dx: float
    gt_dy: float
    estimated_dx: float
    estimated_dy: float
    error_dx: float
    error_dy: float
    epe: float  # End-Point Error (Euclidean distance)
    num_features: int
    dt_seconds: float
    low_texture: bool = False


@dataclass
class BenchmarkReport:
    """Aggregated benchmark report."""

    tiff_path: str
    tiff_width: int
    tiff_height: int
    tile_size: int
    num_samples: int
    max_shift: int
    tolerance_px: float

    # Aggregated metrics
    mae_dx: float = 0.0
    mae_dy: float = 0.0
    mae_epe: float = 0.0
    p95_epe: float = 0.0
    pass_rate: float = 0.0
    low_texture_count: int = 0

    # Track cumulative error (drift at end of route)
    track_drift_px: float = 0.0
    gt_final_displacement_x: float = 0.0
    gt_final_displacement_y: float = 0.0
    est_final_displacement_x: float = 0.0
    est_final_displacement_y: float = 0.0

    # Kernel config snapshot
    kernel_config: dict = field(default_factory=dict)

    # Per-sample results
    samples: List[dict] = field(default_factory=list)

    # Timing
    total_time_seconds: float = 0.0
    avg_time_per_sample_ms: float = 0.0


class TiffReader:
    """
    Abstract TIFF reader with windowed I/O support.
    Attempts rasterio first (best for GeoTIFF), falls back to tifffile.
    """

    def __init__(self, tiff_path: str):
        self.tiff_path = tiff_path
        self._backend: Optional[str] = None
        self._dataset = None
        self._memmap = None
        self.width: int = 0
        self.height: int = 0
        self.channels: int = 1

    def open(self):
        if HAS_RASTERIO:
            try:
                self._dataset = rasterio.open(self.tiff_path)
                self.width = self._dataset.width
                self.height = self._dataset.height
                self.channels = self._dataset.count
                self._backend = "rasterio"
                return
            except Exception as e:
                print(f"[WARN] rasterio failed: {e}, trying tifffile...")

        if HAS_TIFFFILE:
            try:
                self._memmap = tifffile.memmap(self.tiff_path, mode="r")
                if self._memmap.ndim == 2:
                    self.height, self.width = self._memmap.shape
                    self.channels = 1
                elif self._memmap.ndim == 3:
                    self.height, self.width, self.channels = self._memmap.shape
                else:
                    raise ValueError(
                        f"Unexpected TIFF shape: {self._memmap.shape}"
                    )
                self._backend = "tifffile"
                return
            except Exception as e:
                print(f"[WARN] tifffile memmap failed: {e}, trying load...")
                tif = tifffile.TiffFile(self.tiff_path)
                page = tif.pages[0]
                self.width = page.imagewidth
                self.height = page.imagelength
                self.channels = page.samplesperpixel
                self._dataset = tif
                self._backend = "tifffile_pages"
                return

        raise RuntimeError(
            "No TIFF backend available. Install rasterio or tifffile:\n"
            "  pip install rasterio\n"
            "  pip install tifffile"
        )

    def read_window(
        self, x: int, y: int, width: int, height: int
    ) -> np.ndarray:
        """
        Read a rectangular window from the TIFF.
        Returns grayscale uint8 array of shape (height, width).
        """
        if self._backend == "rasterio":
            window = Window(x, y, width, height)
            if self.channels >= 3:
                # Read RGB and convert to grayscale
                rgb = self._dataset.read([1, 2, 3], window=window)
                rgb = np.moveaxis(rgb, 0, -1)  # (C,H,W) -> (H,W,C)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            else:
                gray = self._dataset.read(1, window=window)
            return gray.astype(np.uint8)

        elif self._backend == "tifffile":
            tile = self._memmap[y : y + height, x : x + width]
            if tile.ndim == 3 and tile.shape[2] >= 3:
                gray = cv2.cvtColor(tile[:, :, :3], cv2.COLOR_RGB2GRAY)
            elif tile.ndim == 3 and tile.shape[2] == 1:
                gray = tile[:, :, 0]
            else:
                gray = tile
            return gray.astype(np.uint8)

        elif self._backend == "tifffile_pages":
            page = self._dataset.pages[0]
            tile = page.asarray()[y : y + height, x : x + width]
            if tile.ndim == 3 and tile.shape[2] >= 3:
                gray = cv2.cvtColor(tile[:, :, :3], cv2.COLOR_RGB2GRAY)
            elif tile.ndim == 3 and tile.shape[2] == 1:
                gray = tile[:, :, 0]
            else:
                gray = tile
            return gray.astype(np.uint8)

        raise RuntimeError("No backend initialized")

    def close(self):
        if self._backend == "rasterio" and self._dataset:
            self._dataset.close()
        elif self._backend == "tifffile_pages" and self._dataset:
            self._dataset.close()
        self._dataset = None
        self._memmap = None


class TrackVisualizer:
    """
    Visualization class with zoom/pan support for the preview map.
    """

    def __init__(
        self,
        preview_image: np.ndarray,
        preview_scale: float,
        frame_display_size: int = 640,
        map_display_size: int = 800,
    ):
        self.preview_image = preview_image
        self.preview_scale = preview_scale  # TIFF coords -> preview coords
        self.preview_h, self.preview_w = preview_image.shape[:2]

        self.frame_display_size = frame_display_size
        self.map_display_size = map_display_size

        # Map navigation state
        self.map_zoom = 1.0
        self.map_pan_x = 0.0  # In preview coordinates
        self.map_pan_y = 0.0
        self.follow_mode = True  # Auto-center on current position

        # Colors
        self.gt_color = (255, 100, 0)  # BGR - blue/orange for GT
        self.est_color = (0, 255, 0)  # BGR - green for estimated

    def tiff_to_preview(self, tx: float, ty: float) -> Tuple[float, float]:
        """Convert TIFF coordinates to preview coordinates."""
        return (tx * self.preview_scale, ty * self.preview_scale)

    def preview_to_screen(self, px: float, py: float) -> Tuple[int, int]:
        """Convert preview coords to screen coords (with zoom/pan)."""
        sx = int((px - self.map_pan_x) * self.map_zoom)
        sy = int((py - self.map_pan_y) * self.map_zoom)
        return (sx, sy)

    def tiff_to_screen(self, tx: float, ty: float) -> Tuple[int, int]:
        """Convert TIFF coordinates directly to screen coordinates."""
        px, py = self.tiff_to_preview(tx, ty)
        return self.preview_to_screen(px, py)

    def center_on_tiff(self, tx: float, ty: float):
        """Center the map view on a TIFF coordinate."""
        px, py = self.tiff_to_preview(tx, ty)
        self.map_pan_x = px - self.map_display_size / (2 * self.map_zoom)
        self.map_pan_y = py - self.map_display_size / (2 * self.map_zoom)
        self.clamp_pan()

    def clamp_pan(self):
        """Clamp pan to valid range."""
        max_pan_x = max(
            0, self.preview_w - self.map_display_size / self.map_zoom
        )
        max_pan_y = max(
            0, self.preview_h - self.map_display_size / self.map_zoom
        )
        self.map_pan_x = max(0, min(self.map_pan_x, max_pan_x))
        self.map_pan_y = max(0, min(self.map_pan_y, max_pan_y))

    def zoom_in(self):
        self.map_zoom = min(self.map_zoom * 1.3, 10.0)
        self.clamp_pan()

    def zoom_out(self):
        self.map_zoom = max(self.map_zoom / 1.3, 0.2)
        self.clamp_pan()

    def pan(self, dx: int, dy: int):
        """Pan the map by screen pixels."""
        self.map_pan_x += dx / self.map_zoom
        self.map_pan_y += dy / self.map_zoom
        self.clamp_pan()

    def render(
        self,
        current_frame: np.ndarray,
        start_x: int,
        start_y: int,
        gt_positions: List[Tuple[int, int]],
        est_cumulative: List[Tuple[float, float]],
        gt_dx: float,
        gt_dy: float,
        estimated_dx: float,
        estimated_dy: float,
        epe: float,
        sample_id: int,
        num_features: int,
        low_texture: bool,
        flow_points: Optional[np.ndarray] = None,
        flow_vectors_x: Optional[np.ndarray] = None,
        flow_vectors_y: Optional[np.ndarray] = None,
        tile_x: int = 0,
        tile_y: int = 0,
        current_yaw: float = 0.0,
    ) -> np.ndarray:
        """Render the combined visualization."""

        # Auto-center on current position if follow mode is on
        if self.follow_mode and len(gt_positions) > 0:
            self.center_on_tiff(gt_positions[-1][0], gt_positions[-1][1])

        # === LEFT PANEL: Current frame with features ===
        # Frame is already rotated (yaw_follow) so heading points UP
        h, w = current_frame.shape[:2]

        # Scale frame to display size
        frame_scale = self.frame_display_size / max(h, w)
        frame_h = int(h * frame_scale)
        frame_w = int(w * frame_scale)

        frame_vis = cv2.cvtColor(current_frame, cv2.COLOR_GRAY2BGR)
        frame_vis = cv2.resize(
            frame_vis, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR
        )

        # Draw flow vectors and features (already in camera local coords)
        if (
            flow_points is not None
            and len(flow_points) > 0
            and flow_vectors_x is not None
        ):
            pts = flow_points.reshape(-1, 2)
            for idx in range(min(len(pts), len(flow_vectors_x))):
                x, y = int(pts[idx, 0] * frame_scale), int(
                    pts[idx, 1] * frame_scale
                )
                vx_val = float(flow_vectors_x[idx]) * frame_scale
                vy_val = float(flow_vectors_y[idx]) * frame_scale
                cv2.circle(frame_vis, (x, y), 3, (0, 255, 0), -1)
                vec_end = (int(x + vx_val * 3.0), int(y + vy_val * 3.0))
                cv2.arrowedLine(
                    frame_vis, (x, y), vec_end, (0, 255, 255), 1, tipLength=0.3
                )

        center = (frame_w // 2, frame_h // 2)
        vec_display_scale = 5.0 * frame_scale

        # Transform GT and Est to camera local coords for display
        if abs(current_yaw) > 0.1:
            # Transform world coords to camera local: rotate by -(yaw + 90)
            transform_angle = -(current_yaw + 90)
            rad = np.radians(transform_angle)
            cos_a, sin_a = np.cos(rad), np.sin(rad)
            gt_local_dx = gt_dx * cos_a - gt_dy * sin_a
            gt_local_dy = gt_dx * sin_a + gt_dy * cos_a
            est_local_dx = estimated_dx * cos_a - estimated_dy * sin_a
            est_local_dy = estimated_dx * sin_a + estimated_dy * cos_a
        else:
            gt_local_dx, gt_local_dy = gt_dx, gt_dy
            est_local_dx, est_local_dy = estimated_dx, estimated_dy

        # Draw GT vector (in camera local coords)
        gt_end = (
            int(center[0] + gt_local_dx * vec_display_scale),
            int(center[1] + gt_local_dy * vec_display_scale),
        )
        cv2.arrowedLine(
            frame_vis, center, gt_end, self.gt_color, 2, tipLength=0.2
        )

        # Draw Est vector (in camera local coords)
        est_end = (
            int(center[0] + est_local_dx * vec_display_scale),
            int(center[1] + est_local_dy * vec_display_scale),
        )
        cv2.arrowedLine(
            frame_vis, center, est_end, self.est_color, 2, tipLength=0.2
        )

        # Draw heading indicator pointing UP (direction of travel)
        if abs(current_yaw) > 0.1:
            heading_length = 50
            cv2.arrowedLine(
                frame_vis,
                (center[0], center[1] + 10),
                (center[0], center[1] - heading_length),
                (255, 255, 255),
                2,
                tipLength=0.2,
            )
            cv2.putText(
                frame_vis,
                "FWD",
                (center[0] + 5, center[1] - heading_length + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )

        # Info text (show both world and local coords when yaw_follow)
        if abs(current_yaw) > 0.1:
            cv2.putText(
                frame_vis,
                f"GT(world): ({gt_dx: .2f}, {gt_dy: .2f})",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.gt_color,
                1,
            )
            cv2.putText(
                frame_vis,
                f"GT(cam): ({gt_local_dx: .2f}, {gt_local_dy: .2f})",
                (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.gt_color,
                1,
            )
            cv2.putText(
                frame_vis,
                f"Est(world): ({estimated_dx: .2f}, {estimated_dy: .2f})",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.est_color,
                1,
            )
            cv2.putText(
                frame_vis,
                f"Heading: {current_yaw: .1f} deg",
                (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 100),
                1,
            )
            info_y = 120
        else:
            cv2.putText(
                frame_vis,
                f"GT: ({gt_dx: .2f}, {gt_dy: .2f})",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                self.gt_color,
                1,
            )
            cv2.putText(
                frame_vis,
                f"Est: ({estimated_dx: .2f}, {estimated_dy: .2f})",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                self.est_color,
                1,
            )
            info_y = 75

        epe_color = (
            (0, 255, 0)
            if epe < 2.0
            else (0, 165, 255) if epe < 5.0 else (0, 0, 255)
        )
        cv2.putText(
            frame_vis,
            f"EPE: {epe: .3f} px",
            (10, info_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            epe_color,
            1,
        )

        status_color = (0, 0, 255) if low_texture else (0, 255, 0)
        status_text = (
            "LOW TEXTURE" if low_texture else f"Features: {num_features}"
        )
        cv2.putText(
            frame_vis,
            status_text,
            (10, info_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            status_color,
            1,
        )

        cv2.putText(
            frame_vis,
            f"Frame {sample_id}",
            (10, frame_h - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
        )
        cv2.putText(
            frame_vis,
            f"TIFF: ({tile_x}, {tile_y})",
            (10, frame_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (150, 150, 150),
            1,
        )

        # === RIGHT PANEL: Map with tracks ===
        # Extract visible region from preview
        vis_x = int(self.map_pan_x)
        vis_y = int(self.map_pan_y)
        vis_w = int(self.map_display_size / self.map_zoom)
        vis_h = int(self.map_display_size / self.map_zoom)

        # Clamp to preview bounds
        vis_x = max(0, min(vis_x, self.preview_w - 1))
        vis_y = max(0, min(vis_y, self.preview_h - 1))
        vis_w = min(vis_w, self.preview_w - vis_x)
        vis_h = min(vis_h, self.preview_h - vis_y)

        if vis_w > 0 and vis_h > 0:
            visible = self.preview_image[
                vis_y : vis_y + vis_h, vis_x : vis_x + vis_w
            ].copy()
            map_vis = cv2.resize(
                visible,
                (self.map_display_size, self.map_display_size),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            map_vis = np.zeros(
                (self.map_display_size, self.map_display_size, 3),
                dtype=np.uint8,
            )

        if map_vis.ndim == 2:
            map_vis = cv2.cvtColor(map_vis, cv2.COLOR_GRAY2BGR)

        # Draw start marker
        start_screen = self.tiff_to_screen(start_x, start_y)
        if (
            0 <= start_screen[0] < self.map_display_size
            and 0 <= start_screen[1] < self.map_display_size
        ):
            cv2.circle(map_vis, start_screen, 8, (255, 255, 255), 2)
            cv2.circle(map_vis, start_screen, 4, (0, 255, 255), -1)

        # Draw GT track
        if len(gt_positions) >= 2:
            for i in range(len(gt_positions) - 1):
                p1 = self.tiff_to_screen(
                    gt_positions[i][0], gt_positions[i][1]
                )
                p2 = self.tiff_to_screen(
                    gt_positions[i + 1][0], gt_positions[i + 1][1]
                )
                cv2.line(map_vis, p1, p2, self.gt_color, 1, cv2.LINE_AA)
        if len(gt_positions) > 0:
            gt_end_pt = self.tiff_to_screen(
                gt_positions[-1][0], gt_positions[-1][1]
            )
            cv2.circle(map_vis, gt_end_pt, 6, self.gt_color, -1)
            cv2.circle(map_vis, gt_end_pt, 6, (255, 255, 255), 1)

        # Draw estimated track
        if len(est_cumulative) >= 2:
            for i in range(len(est_cumulative) - 1):
                abs_x1 = start_x + est_cumulative[i][0]
                abs_y1 = start_y + est_cumulative[i][1]
                abs_x2 = start_x + est_cumulative[i + 1][0]
                abs_y2 = start_y + est_cumulative[i + 1][1]
                p1 = self.tiff_to_screen(abs_x1, abs_y1)
                p2 = self.tiff_to_screen(abs_x2, abs_y2)
                cv2.line(map_vis, p1, p2, self.est_color, 1, cv2.LINE_AA)
        if len(est_cumulative) > 0:
            abs_x = start_x + est_cumulative[-1][0]
            abs_y = start_y + est_cumulative[-1][1]
            est_end_pt = self.tiff_to_screen(abs_x, abs_y)
            cv2.circle(map_vis, est_end_pt, 6, self.est_color, -1)
            cv2.circle(map_vis, est_end_pt, 6, (255, 255, 255), 1)

        # Draw error line
        if len(gt_positions) > 0 and len(est_cumulative) > 0:
            gt_end_pt = self.tiff_to_screen(
                gt_positions[-1][0], gt_positions[-1][1]
            )
            abs_x = start_x + est_cumulative[-1][0]
            abs_y = start_y + est_cumulative[-1][1]
            est_end_pt = self.tiff_to_screen(abs_x, abs_y)
            cv2.line(map_vis, gt_end_pt, est_end_pt, (0, 0, 255), 1)

        # Calculate drift
        if len(gt_positions) > 0 and len(est_cumulative) > 0:
            gt_rel_x = gt_positions[-1][0] - start_x
            gt_rel_y = gt_positions[-1][1] - start_y
            est_rel_x = est_cumulative[-1][0]
            est_rel_y = est_cumulative[-1][1]
            drift = np.sqrt(
                (est_rel_x - gt_rel_x) ** 2 + (est_rel_y - gt_rel_y) ** 2
            )
        else:
            drift = 0.0

        # Info overlay on map
        drift_color = (
            (0, 255, 0)
            if drift < 20
            else (0, 165, 255) if drift < 100 else (0, 0, 255)
        )
        cv2.putText(
            map_vis,
            f"Drift: {drift: .1f} px",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            drift_color,
            2,
        )

        zoom_str = f"Zoom: {self.map_zoom: .1f}x"
        cv2.putText(
            map_vis,
            zoom_str,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )

        follow_str = (
            "Follow: ON" if self.follow_mode else "Follow: OFF (F to toggle)"
        )
        follow_color = (0, 255, 0) if self.follow_mode else (100, 100, 100)
        cv2.putText(
            map_vis,
            follow_str,
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            follow_color,
            1,
        )

        # Legend
        cv2.putText(
            map_vis,
            "GT",
            (10, self.map_display_size - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            self.gt_color,
            1,
        )
        cv2.line(
            map_vis,
            (40, self.map_display_size - 40),
            (80, self.map_display_size - 40),
            self.gt_color,
            2,
        )

        cv2.putText(
            map_vis,
            "Est",
            (10, self.map_display_size - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            self.est_color,
            1,
        )
        cv2.line(
            map_vis,
            (40, self.map_display_size - 15),
            (80, self.map_display_size - 15),
            self.est_color,
            2,
        )

        # === Match heights and combine ===
        # Pad frame to match map height
        if frame_h < self.map_display_size:
            pad_top = (self.map_display_size - frame_h) // 2
            pad_bottom = self.map_display_size - frame_h - pad_top
            frame_vis = cv2.copyMakeBorder(
                frame_vis,
                pad_top,
                pad_bottom,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(30, 30, 30),
            )

        combined = np.hstack([frame_vis, map_vis])

        # Header bar
        header = np.zeros((40, combined.shape[1], 3), dtype=np.uint8)
        header[:] = (40, 40, 40)
        cv2.putText(
            header,
            f"Optical Flow Benchmark - Frame {sample_id}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            header,
            "Q=quit SPACE=pause R=reset F=follow +/-=zoom WASD=pan",
            (400, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 150, 150),
            1,
        )

        return np.vstack([header, combined])


def interactive_route_editor(
    reader: "TiffReader",
    preview_max_size: int = 4000,
) -> List[Tuple[int, int]]:
    """
    Interactive route editor using OpenCV.
    Shows a preview of the TIFF and allows clicking waypoints.

    Controls:
    - Left click: Add waypoint
    - Right click: Remove last waypoint
    - Mouse wheel: Zoom in/out
    - Middle click + drag: Pan
    - +/-: Zoom in/out
    - R: Reset view
    - Enter/Space: Confirm route
    - Escape: Cancel
    - C: Clear all waypoints

    Returns list of (x, y) waypoints in TIFF coordinates.
    """
    import hashlib

    # Calculate preview scale (high res for zoom capability)
    scale = min(
        preview_max_size / reader.width, preview_max_size / reader.height
    )
    preview_w = int(reader.width * scale)
    preview_h = int(reader.height * scale)

    # Check for cached preview
    key_str = f"{reader.tiff_path}: {reader.width}: {reader.height}"
    key_str += f": {preview_max_size}"
    cache_key = hashlib.md5(key_str.encode()).hexdigest()[:12]
    cache_dir = Path(reader.tiff_path).parent / ".preview_cache"
    cache_file = cache_dir / f"preview_{cache_key}.png"

    preview = None
    if cache_file.exists():
        print("[INFO] Loading cached preview...")
        preview = cv2.imread(str(cache_file))
        if preview is not None and preview.shape[:2] == (preview_h, preview_w):
            print(
                f"[INFO] Preview loaded from cache ({preview_w}x{preview_h})"
            )
        else:
            preview = None

    if preview is None:
        print(f"[INFO] Generating preview ({preview_w}x{preview_h})...")
        print("[INFO] (Preview will be cached for instant loading next time)")

        # Use rasterio decimated read for proper full-image resize
        if reader._backend == "rasterio" and reader._dataset is not None:
            from rasterio.enums import Resampling

            if reader.channels >= 3:
                data = reader._dataset.read(
                    [1, 2, 3],
                    out_shape=(3, preview_h, preview_w),
                    resampling=Resampling.bilinear,
                )
                preview = np.moveaxis(data, 0, -1).astype(np.uint8)
                preview = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
            else:
                data = reader._dataset.read(
                    1,
                    out_shape=(preview_h, preview_w),
                    resampling=Resampling.bilinear,
                )
                preview = cv2.cvtColor(
                    data.astype(np.uint8), cv2.COLOR_GRAY2BGR
                )
        else:
            # Fallback: read in strips
            print("[INFO] Reading image in strips...")
            strip_h = 2048
            preview = np.zeros((preview_h, preview_w, 3), dtype=np.uint8)

            for y_start in range(0, reader.height, strip_h):
                y_end = min(y_start + strip_h, reader.height)
                strip = reader.read_window(
                    0, y_start, reader.width, y_end - y_start
                )

                py_start = int(y_start * scale)
                py_end = int(y_end * scale)

                if py_end > py_start:
                    strip_resized = cv2.resize(
                        strip,
                        (preview_w, py_end - py_start),
                        interpolation=cv2.INTER_AREA,
                    )
                    if strip_resized.ndim == 2:
                        strip_resized = cv2.cvtColor(
                            strip_resized, cv2.COLOR_GRAY2BGR
                        )
                    preview[py_start:py_end] = strip_resized

                progress = y_end / reader.height * 100
                print(
                    f"\r[INFO] Loading: {progress: .0f}%",
                    end="",
                    flush=True,
                )

            print("\r[INFO] Preview generated.        ")

        # Save to cache
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(cache_file), preview, [cv2.IMWRITE_PNG_COMPRESSION, 6]
            )
            print(f"[INFO] Preview cached: {cache_file}")
        except Exception as e:
            print(f"[WARN] Could not cache preview: {e}")

    waypoints: List[Tuple[int, int]] = []  # In preview coordinates

    # Zoom and pan state - start with full preview visible (fit to screen)
    # Assume max screen size ~1920x1080, leave some margin for window chrome
    screen_w, screen_h = 1800, 1000

    # Calculate zoom to fit entire preview in window
    fit_zoom = min(screen_w / preview_w, screen_h / preview_h)
    zoom = min(
        1.0, fit_zoom
    )  # Don't zoom in beyond 1x, only zoom out if needed

    # Window size to show the whole preview at current zoom
    view_w = min(screen_w, int(preview_w * zoom))
    view_h = min(screen_h, int(preview_h * zoom))

    pan_x, pan_y = 0, 0  # Top-left corner of view in preview coords
    panning = False
    pan_start_x, pan_start_y = 0, 0
    pan_start_px, pan_start_py = 0, 0
    mouse_x, mouse_y = 0, 0  # Current mouse position

    def screen_to_preview(sx: int, sy: int) -> Tuple[int, int]:
        """Convert screen coordinates to preview coordinates."""
        px = int(pan_x + sx / zoom)
        py = int(pan_y + sy / zoom)
        return px, py

    def preview_to_screen(px: int, py: int) -> Tuple[int, int]:
        """Convert preview coordinates to screen coordinates."""
        sx = int((px - pan_x) * zoom)
        sy = int((py - pan_y) * zoom)
        return sx, sy

    def clamp_pan():
        nonlocal pan_x, pan_y
        max_pan_x = max(0, preview_w - view_w / zoom)
        max_pan_y = max(0, preview_h - view_h / zoom)
        pan_x = max(0, min(pan_x, max_pan_x))
        pan_y = max(0, min(pan_y, max_pan_y))

    def mouse_callback(event, x, y, flags, param):
        nonlocal zoom, pan_x, pan_y, panning
        nonlocal pan_start_x, pan_start_y, pan_start_px, pan_start_py
        nonlocal mouse_x, mouse_y

        mouse_x, mouse_y = x, y

        # Shift+Left or Middle button for panning
        shift_held = (flags & cv2.EVENT_FLAG_SHIFTKEY) != 0

        if event == cv2.EVENT_LBUTTONDOWN:
            if shift_held:
                # Shift+Left click = start panning
                panning = True
                pan_start_x, pan_start_y = x, y
                pan_start_px, pan_start_py = pan_x, pan_y
            else:
                px, py = screen_to_preview(x, y)
                if 0 <= px < preview_w and 0 <= py < preview_h:
                    waypoints.append((px, py))
                    # Debug: show coordinates
                    tiff_x, tiff_y = int(px / scale), int(py / scale)
                    print(f"[DEBUG] Click: ({x}, {y}) -> ({tiff_x}, {tiff_y})")

        elif event == cv2.EVENT_LBUTTONUP:
            if panning:
                panning = False

        elif event == cv2.EVENT_RBUTTONDOWN:
            if waypoints:
                waypoints.pop()

        elif event == cv2.EVENT_MBUTTONDOWN:
            panning = True
            pan_start_x, pan_start_y = x, y
            pan_start_px, pan_start_py = pan_x, pan_y

        elif event == cv2.EVENT_MBUTTONUP:
            panning = False

        elif event == cv2.EVENT_MOUSEMOVE:
            if panning:
                dx = (pan_start_x - x) / zoom
                dy = (pan_start_y - y) / zoom
                pan_x = pan_start_px + dx
                pan_y = pan_start_py + dy
                clamp_pan()

        elif event == cv2.EVENT_MOUSEWHEEL:
            # Zoom centered on mouse position
            px, py = screen_to_preview(x, y)

            if flags > 0:  # Scroll up = zoom in
                zoom = min(zoom * 1.2, 8.0)
            else:  # Scroll down = zoom out
                zoom = max(zoom / 1.2, 0.25)

            # Adjust pan to keep mouse point fixed
            pan_x = px - x / zoom
            pan_y = py - y / zoom
            clamp_pan()

    window_name = "Route Editor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, view_w, view_h)
    # Try to maximize/fullscreen the window
    try:
        cv2.setWindowProperty(
            window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )
    except Exception:
        pass  # Fullscreen not supported on all platforms
    cv2.setMouseCallback(window_name, mouse_callback)

    print(
        f"[INFO] Preview: {preview_w}x{preview_h}, "
        f"Window: {view_w}x{view_h}, Zoom: {zoom: .2f}x"
    )

    print("[INFO] Route Editor Controls:")
    print("  Left click      - Add waypoint")
    print("  Right click     - Remove last waypoint")
    print("  Shift+drag      - Pan view (trackpad-friendly)")
    print("  Mouse wheel     - Zoom in/out")
    print("  Arrow keys/WASD - Pan view")
    print("  +/-             - Zoom in/out")
    print("  R               - Reset view")
    print("  C               - Clear all waypoints")
    print("  Enter/Space     - Confirm route")
    print("  Escape          - Cancel")

    while True:
        # Calculate visible region
        vis_x = int(pan_x)
        vis_y = int(pan_y)
        vis_w = int(view_w / zoom)
        vis_h = int(view_h / zoom)

        # Clamp to preview bounds
        vis_x = max(0, min(vis_x, preview_w - 1))
        vis_y = max(0, min(vis_y, preview_h - 1))
        vis_w = min(vis_w, preview_w - vis_x)
        vis_h = min(vis_h, preview_h - vis_y)

        # Extract and resize visible region
        if vis_w > 0 and vis_h > 0:
            visible = preview[
                vis_y : vis_y + vis_h, vis_x : vis_x + vis_w
            ].copy()
            display = cv2.resize(
                visible, (view_w, view_h), interpolation=cv2.INTER_LINEAR
            )
        else:
            display = np.zeros((view_h, view_w, 3), dtype=np.uint8)

        # Draw route lines
        if len(waypoints) >= 2:
            for i in range(len(waypoints) - 1):
                p1 = preview_to_screen(waypoints[i][0], waypoints[i][1])
                p2 = preview_to_screen(
                    waypoints[i + 1][0], waypoints[i + 1][1]
                )
                cv2.line(display, p1, p2, (0, 255, 0), max(1, int(2 * zoom)))

        # Draw waypoints
        for i, (wx, wy) in enumerate(waypoints):
            sx, sy = preview_to_screen(wx, wy)
            if -20 < sx < view_w + 20 and -20 < sy < view_h + 20:
                radius = max(4, int(8 * zoom))
                color = (
                    (0, 0, 255)
                    if i == 0
                    else (
                        (255, 0, 0)
                        if i == len(waypoints) - 1
                        else (0, 255, 255)
                    )
                )
                cv2.circle(display, (sx, sy), radius, color, -1)
                cv2.circle(
                    display,
                    (sx, sy),
                    radius,
                    (255, 255, 255),
                    max(1, int(zoom)),
                )
                cv2.putText(
                    display,
                    str(i + 1),
                    (sx + 10, sy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )

        # Status text
        mouse_px, mouse_py = screen_to_preview(mouse_x, mouse_y)
        mouse_tiff_x, mouse_tiff_y = int(mouse_px / scale), int(
            mouse_py / scale
        )
        zoom_str = f"{zoom: .1f}x" if zoom >= 1.0 else f"{zoom: .2f}x (fit)"
        pos_str = f"({mouse_tiff_x}, {mouse_tiff_y})"
        status = f"WP: {len(waypoints)} | Zoom: {zoom_str} | Pos: {pos_str}"
        if len(waypoints) >= 2:
            total_dist = 0
            for i in range(len(waypoints) - 1):
                dx = waypoints[i + 1][0] - waypoints[i][0]
                dy = waypoints[i + 1][1] - waypoints[i][1]
                total_dist += np.sqrt(dx * dx + dy * dy)
            status += f" | Route: {total_dist / scale: .0f} px"
        cv2.putText(
            display,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            display,
            "LClick=add, Shift+drag/WASD=pan, Wheel=zoom, Enter=confirm",
            (10, view_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
        )

        cv2.imshow(window_name, display)
        key = cv2.waitKey(30) & 0xFF

        # Pan step (larger when zoomed out)
        pan_step = int(100 / zoom)

        if key == 27:  # Escape
            cv2.destroyWindow(window_name)
            return []
        elif key in (13, 32):  # Enter or Space
            break
        elif key == ord("c") or key == ord("C"):
            waypoints.clear()
        elif key == ord("+") or key == ord("="):
            zoom = min(zoom * 1.5, 8.0)
            clamp_pan()
        elif key == ord("-") or key == ord("_"):
            zoom = max(zoom / 1.5, 0.25)
            clamp_pan()
        elif key == ord("r") or key == ord("R"):
            zoom = min(1.0, fit_zoom)  # Reset to fit view
            pan_x, pan_y = 0, 0
        # Arrow keys and WASD for panning
        elif key == 81 or key == ord("a") or key == ord("A"):  # Left
            pan_x -= pan_step
            clamp_pan()
        elif key == 83 or key == ord("d") or key == ord("D"):  # Right
            pan_x += pan_step
            clamp_pan()
        elif key == 82 or key == ord("w") or key == ord("W"):  # Up
            pan_y -= pan_step
            clamp_pan()
        elif key == 84 or key == ord("s") or key == ord("S"):  # Down
            pan_y += pan_step
            clamp_pan()

    cv2.destroyWindow(window_name)

    if len(waypoints) < 2:
        print("[WARN] Need at least 2 waypoints for a route")
        return []

    # Convert preview coordinates to TIFF coordinates
    tiff_waypoints = [(int(x / scale), int(y / scale)) for x, y in waypoints]

    print(f"[INFO] Route defined: {len(tiff_waypoints)} waypoints")
    for i, (x, y) in enumerate(tiff_waypoints):
        print(f"  [{i + 1}] ({x}, {y})")

    return tiff_waypoints


def interpolate_route(
    waypoints: List[Tuple[int, int]],
    step: int = 1,
) -> List[Tuple[float, float, float, float]]:
    """
    Interpolate between waypoints to create dense positions.
    Returns list of (x, y, dir_x, dir_y) tuples with float coordinates.

    Note: Coordinates are kept as floats to avoid quantization artifacts
    that cause jerky motion (x or y jumping by 0/1 between frames).
    Round to int only when reading tiles from TIFF.
    """
    if len(waypoints) < 2:
        return []

    positions = []

    for i in range(len(waypoints) - 1):
        x1, y1 = waypoints[i]
        x2, y2 = waypoints[i + 1]

        dx = x2 - x1
        dy = y2 - y1
        dist = np.sqrt(dx * dx + dy * dy)

        if dist < 1:
            continue

        # Normalize direction
        dir_x = dx / dist
        dir_y = dy / dist

        # Generate positions along this segment (keep as float!)
        num_steps = int(dist / step)
        for s in range(num_steps):
            x = float(x1 + s * step * dir_x)
            y = float(y1 + s * step * dir_y)
            positions.append((x, y, dir_x, dir_y))

    return positions


def generate_track_positions(
    track_type: str,
    width: int,
    height: int,
    tile_size: int,
    margin_frac: float = 0.1,
    spacing: Optional[int] = None,
    step: int = 1,
) -> List[Tuple[float, float, float, float]]:
    """Generate (x, y, dir_x, dir_y) positions for a flight track pattern.

    Returns float coordinates to avoid quantization artifacts.
    """
    margin_x = int(width * margin_frac)
    margin_y = int(height * margin_frac)
    spacing = spacing or tile_size

    x_min, x_max = margin_x + tile_size // 2, width - margin_x - tile_size // 2
    y_min, y_max = (
        margin_y + tile_size // 2,
        height - margin_y - tile_size // 2,
    )

    positions = []

    if track_type == "lawnmower":
        # Zigzag pattern (like mowing a lawn)
        y = float(y_min)
        direction = 1  # 1 = right, -1 = left
        while y < y_max:
            if direction == 1:
                x = float(x_min)
                while x < x_max:
                    positions.append((x, y, 1.0, 0.0))  # Moving right
                    x += step
            else:
                x = float(x_max)
                while x > x_min:
                    positions.append((x, y, -1.0, 0.0))  # Moving left
                    x -= step
            # Add transition down
            for dy_step in range(0, spacing, step):
                if y + dy_step < y_max:
                    positions.append((x, y + dy_step, 0.0, 1.0))  # Moving down
            y += spacing
            direction *= -1

    elif track_type == "spiral":
        # Spiral inward from edges
        left, right = float(x_min), float(x_max)
        top, bottom = float(y_min), float(y_max)

        while left < right and top < bottom:
            # Top edge: left to right
            x = left
            while x < right:
                positions.append((x, top, 1.0, 0.0))
                x += step
            top += spacing

            # Right edge: top to bottom
            y = top
            while y < bottom:
                positions.append((right, y, 0.0, 1.0))
                y += step
            right -= spacing

            # Bottom edge: right to left
            x = right
            while x > left:
                positions.append((x, bottom, -1.0, 0.0))
                x -= step
            bottom -= spacing

            # Left edge: bottom to top
            y = bottom
            while y > top:
                positions.append((left, y, 0.0, -1.0))
                y -= step
            left += spacing

    elif track_type == "diagonal":
        # Diagonal stripes across the map
        norm = np.sqrt(2)
        for start_x in range(x_min, x_max, spacing):
            x, y = float(start_x), float(y_min)
            while x < x_max and y < y_max:
                positions.append((x, y, 1.0 / norm, 1.0 / norm))
                x += step
                y += step

        for start_y in range(y_min + spacing, y_max, spacing):
            x, y = float(x_min), float(start_y)
            while x < x_max and y < y_max:
                positions.append((x, y, 1.0 / norm, 1.0 / norm))
                x += step
                y += step

    elif track_type == "random-walk":
        # Random walk within bounds
        rng = np.random.default_rng(42)
        x, y = float((x_min + x_max) // 2), float((y_min + y_max) // 2)
        for _ in range(10000):
            # Random direction
            angle = rng.uniform(0, 2 * np.pi)
            dx, dy = np.cos(angle), np.sin(angle)
            positions.append((x, y, dx, dy))
            x = float(np.clip(x + step * dx, x_min, x_max))
            y = float(np.clip(y + step * dy, y_min, y_max))

    return positions


def estimate_texture_quality(gray: np.ndarray, threshold: float = 5.0) -> bool:
    """
    Estimate if tile has sufficient texture for optical flow.
    Returns True if low-texture (problematic), False if OK.
    """
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var < threshold


def direction_to_yaw(dir_x: float, dir_y: float) -> float:
    """
    Convert movement direction vector to yaw angle (in degrees).

    Convention:
    - dir_x positive = moving right in TIFF coordinates
    - dir_y positive = moving down in TIFF coordinates
    - Returns angle in degrees where 0 = moving right, 90 = moving down

    The returned angle should be used to rotate the camera/image so that
    the camera "looks" in the direction of movement.
    """
    if abs(dir_x) < 1e-6 and abs(dir_y) < 1e-6:
        return 0.0

    # atan2(y, x) gives angle from positive X axis
    # In image coords: positive X = right, positive Y = down
    # atan2 convention: counter-clockwise positive from X axis
    # But in image coords, "down" is positive Y, so atan2(dy, dx) gives:
    # - 0 for moving right
    # - 90 for moving down (but atan2 returns pi/2 which is positive)
    angle = np.degrees(np.arctan2(dir_y, dir_x))

    return angle


def run_benchmark(
    tiff_path: str,
    tile_size: int = 640,
    max_shift: int = 20,
    tolerance: float = 2.0,
    verbose: bool = True,
    visualize: bool = False,
    vis_delay: int = 1,
    flight_sim: bool = False,
    flight_speed: float = 15.0,
    flight_fps: float = 60.0,
    gsd_override: Optional[float] = None,
    altitude: Optional[float] = None,
    real_camera: bool = False,
    camera_fov: float = 60.0,
    track_type: Optional[str] = None,
    track_margin: float = 0.1,
    track_spacing: Optional[int] = None,
    waypoints: Optional[List[Tuple[int, int]]] = None,
    route_file: Optional[str] = None,
    yaw_follow: bool = False,
) -> BenchmarkReport:
    """
    Run the optical flow benchmark on a TIFF dataset.
    """

    # Open TIFF
    reader = TiffReader(tiff_path)
    reader.open()

    # Get GSD from TIFF if using rasterio
    gsd = gsd_override
    if gsd is None and reader._backend == "rasterio":
        try:
            gsd = abs(reader._dataset.transform[0])
        except Exception:
            gsd = None

    if verbose:
        print(f"[INFO] TIFF: {tiff_path}")
        print(
            f"[INFO] Size: {reader.width}x{reader.height}, "
            f"channels: {reader.channels}"
        )
        print(f"[INFO] Backend: {reader._backend}")
        if gsd:
            print(f"[INFO] GSD: {gsd: .4f} m/pixel ({gsd*100: .2f} cm/pixel)")

    # Validate tile size fits
    margin = max_shift + 10
    effective_width = reader.width - 2 * margin - tile_size
    effective_height = reader.height - 2 * margin - tile_size

    if effective_width < 0 or effective_height < 0:
        raise ValueError(
            f"Tile size {tile_size} + margin {margin} too large for image "
            f"{reader.width}x{reader.height}"
        )

    # Real camera mode - set defaults matching GDCOpticalSensors launcher
    if real_camera:
        flight_sim = True
        tile_size = 640  # Match camera width
        flight_fps = 60.0  # dst_fps from config
        if verbose:
            print("[INFO] === Real Camera Mode (GDCOpticalSensors) ===")
            print("[INFO] Resolution: 640x480 @ 60fps")

    # Calculate effective GSD from altitude if specified (overrides TIFF GSD)
    tiff_gsd = gsd  # Save original TIFF GSD for reference
    resample_scale = 1.0  # Scale factor for resampling tiles
    if altitude is not None:
        # GSD = altitude * tan(FOV/2) * 2 / image_width
        # For camera with FOV and altitude, calculate ground coverage
        fov_rad = np.radians(camera_fov)
        ground_width = 2 * altitude * np.tan(fov_rad / 2)
        camera_gsd = ground_width / tile_size

        if tiff_gsd and tiff_gsd > 0:
            # Scale factor: how much to downsample TIFF to match camera view
            resample_scale = camera_gsd / tiff_gsd

        if verbose:
            print("[INFO] === Altitude-based GSD Calculation ===")
            print(f"[INFO] Altitude: {altitude: .0f} m")
            print(f"[INFO] Camera FOV: {camera_fov: .0f}°")
            print(f"[INFO] Ground coverage: {ground_width: .1f} m")
            print(f"[INFO] Camera GSD: {camera_gsd*100: .2f} cm/pixel")
            if tiff_gsd:
                print(f"[INFO] TIFF GSD: {tiff_gsd*100: .2f} cm/pixel")
                print(f"[INFO] Resample scale: {resample_scale: .2f}x")
        gsd = camera_gsd

    # Calculate flight shift for track step calculation
    flight_shift_px = None
    if flight_sim:
        if gsd is None:
            raise ValueError(
                "Flight simulation requires GSD. "
                "Use --gsd, --altitude, or ensure TIFF has georeference."
            )

        # Calculate per-frame shift in meters
        meters_per_frame = flight_speed / flight_fps

        # Convert to pixels
        pixels_per_frame = meters_per_frame / gsd

        flight_shift_px = pixels_per_frame

        if verbose:
            print("[INFO] === Flight Simulation ===")
            print(f"[INFO] Speed: {flight_speed: .1f} m/s")
            print(f"[INFO] FPS: {flight_fps: .0f} Hz")
            yaw_status = "ON (rotates with direction)" if yaw_follow else "OFF"
            print(f"[INFO] Yaw follow: {yaw_status}")
            print(f"[INFO] GSD: {gsd*100: .2f} cm/pixel")
            cm_per_frame = meters_per_frame * 100
            px_str = f"{pixels_per_frame: .2f}"
            print(
                f"[INFO] Per-frame shift: {cm_per_frame: .1f} cm = {px_str} px"
            )
            if altitude is None:
                # Estimate altitude from GSD
                half_fov = np.radians(camera_fov / 2)
                altitude_est = gsd * tile_size / (2 * np.tan(half_fov))
                print(f"[INFO] Est. altitude: ~{altitude_est: .0f} m")

    # Track mode - generate positions for entire map coverage
    track_positions = None

    # Calculate track step
    if flight_shift_px is not None:
        track_step = max(1, int(flight_shift_px * resample_scale))
    else:
        track_step = max(1, int(5 * resample_scale))

    tiff_tile_size = (
        int(tile_size * resample_scale) if resample_scale > 1.0 else tile_size
    )

    # Interactive route or waypoints
    if track_type == "interactive":
        route_waypoints = interactive_route_editor(reader)
        if not route_waypoints:
            raise ValueError("No route defined - cancelled by user")
        track_positions = interpolate_route(route_waypoints, step=track_step)

        # Save route to file if specified
        if route_file:
            route_data = {
                "tiff": tiff_path,
                "waypoints": route_waypoints,
                "num_waypoints": len(route_waypoints),
            }
            with open(route_file, "w") as f:
                json.dump(route_data, f, indent=2)
            print(f"[INFO] Route saved to: {route_file}")

        if verbose:
            print("[INFO] === Interactive Route ===")
            print(f"[INFO] Waypoints: {len(route_waypoints)}")
            print(f"[INFO] Interpolated positions: {len(track_positions)}")
            print(f"[INFO] Track step: {track_step} px")

    elif waypoints is not None and len(waypoints) >= 2:
        track_positions = interpolate_route(waypoints, step=track_step)
        if verbose:
            print("[INFO] === Custom Waypoints ===")
            print(f"[INFO] Waypoints: {len(waypoints)}")
            print(f"[INFO] Interpolated positions: {len(track_positions)}")
            print(f"[INFO] Track step: {track_step} px")

    elif track_type is not None:
        track_positions = generate_track_positions(
            track_type=track_type,
            width=reader.width,
            height=reader.height,
            tile_size=tiff_tile_size,
            margin_frac=track_margin,
            spacing=track_spacing or tiff_tile_size,
            step=track_step,
        )
        if verbose:
            print(f"[INFO] === Track Mode: {track_type} ===")
            print(f"[INFO] Track positions: {len(track_positions)}")
            print(f"[INFO] Track margin: {track_margin*100: .0f}%")
            print(f"[INFO] Track step: {track_step} px")

    # Track is required
    if track_positions is None:
        raise ValueError(
            "Track is required. Use --track, --waypoints, or --route-file "
            "to define a flight path."
        )

    num_samples = len(track_positions)

    # Prepare OpticalFlow kernel
    of = OpticalFlow()
    of.scale_factor = 1.0  # No downscaling for precise measurement
    of.crop_factor = 1.0  # No cropping

    # Suppress verbose kernel logging for cleaner output
    import logging

    logging.getLogger("FlightAssistant.OpticalFlow").setLevel(logging.ERROR)

    # Capture kernel config for report
    det_params = of.get_feature_detection_params()
    kernel_config = {
        "amplification_factor": of.get_amplification_factor(),
        "outlier_threshold": of.get_outlier_threshold(),
        "base_feature_params": det_params,
        "rev_flow_enabled": of.config.rev_flow_enabled,
    }

    results: List[SampleResult] = []
    start_time = time.perf_counter()

    # For visualization: load preview image (same resolution as route editor)
    preview_image = None
    preview_scale = 1.0
    if visualize:
        import hashlib

        preview_max_size = 4000  # Same as interactive_route_editor
        preview_scale = min(
            preview_max_size / reader.width, preview_max_size / reader.height
        )
        preview_w = int(reader.width * preview_scale)
        preview_h = int(reader.height * preview_scale)

        # Check cache (same cache as route editor)
        dims = f"{reader.width}: {reader.height}: {preview_max_size}"
        key_str = f"{tiff_path}: {dims}"
        cache_key = hashlib.md5(key_str.encode()).hexdigest()[:12]
        cache_dir = Path(tiff_path).parent / ".preview_cache"
        cache_file = cache_dir / f"preview_{cache_key}.png"

        if cache_file.exists():
            if verbose:
                print("[INFO] Loading cached preview...")
            preview_image = cv2.imread(str(cache_file))
            if preview_image is not None and preview_image.shape[:2] != (
                preview_h,
                preview_w,
            ):
                preview_image = None

        if preview_image is None:
            if verbose:
                print(f"[INFO] Generating preview ({preview_w}x{preview_h})")
            if reader._backend == "rasterio" and reader._dataset is not None:
                from rasterio.enums import Resampling

                if reader.channels >= 3:
                    data = reader._dataset.read(
                        [1, 2, 3],
                        out_shape=(3, preview_h, preview_w),
                        resampling=Resampling.bilinear,
                    )
                    preview_image = np.moveaxis(data, 0, -1).astype(np.uint8)
                    preview_image = cv2.cvtColor(
                        preview_image, cv2.COLOR_RGB2BGR
                    )
                else:
                    data = reader._dataset.read(
                        1,
                        out_shape=(preview_h, preview_w),
                        resampling=Resampling.bilinear,
                    )
                    preview_image = cv2.cvtColor(
                        data.astype(np.uint8), cv2.COLOR_GRAY2BGR
                    )
            else:
                # Fallback: create simple preview by reading strips
                preview_image = np.zeros(
                    (preview_h, preview_w, 3), dtype=np.uint8
                )
                strip_h = 2048
                for y_start in range(0, reader.height, strip_h):
                    y_end = min(y_start + strip_h, reader.height)
                    strip = reader.read_window(
                        0, y_start, reader.width, y_end - y_start
                    )
                    py_start = int(y_start * preview_scale)
                    py_end = int(y_end * preview_scale)
                    if py_end > py_start:
                        strip_resized = cv2.resize(
                            strip,
                            (preview_w, py_end - py_start),
                            interpolation=cv2.INTER_AREA,
                        )
                        if strip_resized.ndim == 2:
                            strip_resized = cv2.cvtColor(
                                strip_resized, cv2.COLOR_GRAY2BGR
                            )
                        preview_image[py_start:py_end] = strip_resized
                    progress = y_end / reader.height * 100
                    print(
                        f"\r[INFO] Loading: {progress: .0f}%",
                        end="",
                        flush=True,
                    )
                print()

            # Cache it
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(cache_file),
                    preview_image,
                    [cv2.IMWRITE_PNG_COMPRESSION, 6],
                )
                if verbose:
                    print(f"[INFO] Preview cached: {cache_file}")
            except Exception:
                pass

        if verbose:
            print(f"[INFO] Preview loaded: {preview_w}x{preview_h}")

    # Create visualizer
    track_visualizer = None
    if visualize and preview_image is not None:
        track_visualizer = TrackVisualizer(
            preview_image=preview_image,
            preview_scale=preview_scale,
            frame_display_size=640,
            map_display_size=800,
        )

    # Accumulated tracks for visualization
    # gt_positions: actual TIFF coordinates (float for smooth interpolation)
    # est_cumulative: cumulative sum of estimated vectors from start
    gt_positions: List[Tuple[float, float]] = []
    est_cumulative: List[Tuple[float, float]] = [
        (0.0, 0.0)
    ]  # Start at (0, 0) offset
    start_tile_x: float = 0.0
    start_tile_y: float = 0.0

    for i in range(num_samples):
        # Track mode: один кадр за итерацию, как в реальном исполнении
        tile_x, tile_y, dir_x, dir_y = track_positions[i]

        # Ground truth = сдвиг от предыдущей позиции (для i > 0)
        if i > 0:
            prev_x, prev_y, _, _ = track_positions[i - 1]
            tiff_dx = tile_x - prev_x
            tiff_dy = tile_y - prev_y

            if resample_scale > 1.0:
                gt_dx = tiff_dx / resample_scale
                gt_dy = tiff_dy / resample_scale
            else:
                gt_dx = float(tiff_dx)
                gt_dy = float(tiff_dy)
        else:
            # Первый кадр - инициализация, GT не имеет смысла
            gt_dx, gt_dy = 0.0, 0.0

        # Read base tile (larger to allow shifting and resampling)
        # If resampling, we need to read a larger area from TIFF
        read_tile_size = (
            int(tile_size * resample_scale)
            if resample_scale > 1.0
            else tile_size
        )
        read_margin = (
            int(abs(int(max_shift)) * resample_scale) + 2
            if resample_scale > 1.0
            else abs(int(max_shift)) + 1
        )
        extended_size = read_tile_size + 2 * read_margin

        # Center the tile on waypoint (waypoint = center of frame)
        # Use floor for reading, keep fractional part for subpixel shift
        half_tile = read_tile_size // 2
        read_x = int(np.floor(tile_x - read_margin - half_tile))
        read_y = int(np.floor(tile_y - read_margin - half_tile))

        # Subpixel offset (fractional part of tile position)
        subpix_x = (tile_x - read_margin - half_tile) - read_x
        subpix_y = (tile_y - read_margin - half_tile) - read_y

        base_tile = reader.read_window(
            read_x,
            read_y,
            extended_size,
            extended_size,
        )

        # Resample if needed (simulate camera view at altitude)
        if resample_scale > 1.0:
            # Downsample to simulate camera at higher altitude
            new_size = int(extended_size / resample_scale)
            base_tile = cv2.resize(
                base_tile, (new_size, new_size), interpolation=cv2.INTER_AREA
            )
            crop_offset = int(read_margin / resample_scale)
            # Scale subpixel offset accordingly
            subpix_x = subpix_x / resample_scale
            subpix_y = subpix_y / resample_scale
        else:
            crop_offset = abs(int(max_shift)) + 1

        # Calculate rotation angle for yaw_follow
        # We want the movement direction to point UP in the image
        rotation_angle = 0.0
        current_yaw = 0.0  # Heading in world coords (0=right, 90=down)
        if (
            yaw_follow
            and track_positions is not None
            and i < len(track_positions)
        ):
            _, _, dir_x, dir_y = track_positions[i]
            # direction_to_yaw returns angle where 0=right, 90=down
            current_yaw = direction_to_yaw(dir_x, dir_y)
            # To make this direction point UP, rotate by -(yaw + 90)
            rotation_angle = -(current_yaw + 90)

        # Extract and rotate frame with subpixel interpolation
        if yaw_follow and abs(rotation_angle) > 0.1:
            # Read larger area to avoid edge artifacts
            margin = int(tile_size * 0.4)
            ext_start = max(0, crop_offset - margin)
            ext_end = min(base_tile.shape[0], crop_offset + tile_size + margin)
            ext_size = ext_end - ext_start

            extended = base_tile[ext_start:ext_end, ext_start:ext_end].copy()

            # Combined rotation + subpixel translation matrix
            h_ext, w_ext = extended.shape[:2]
            cx, cy = w_ext / 2, h_ext / 2
            M = cv2.getRotationMatrix2D((cx, cy), rotation_angle, 1.0)
            # Add subpixel shift to translation component
            M[0, 2] -= subpix_x
            M[1, 2] -= subpix_y

            rotated = cv2.warpAffine(
                extended,
                M,
                (w_ext, h_ext),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

            # Crop center
            c = (ext_size - tile_size) // 2
            current_frame = rotated[
                c : c + tile_size, c : c + tile_size
            ].copy()
        else:
            # Apply subpixel shift using warpAffine for smooth motion
            # This avoids jerky movement from integer pixel jumps
            if abs(subpix_x) > 0.01 or abs(subpix_y) > 0.01:
                # Translation matrix for subpixel shift
                M = np.float32([[1, 0, -subpix_x], [0, 1, -subpix_y]])
                base_tile = cv2.warpAffine(
                    base_tile,
                    M,
                    (base_tile.shape[1], base_tile.shape[0]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )

            current_frame = base_tile[
                crop_offset : crop_offset + tile_size,
                crop_offset : crop_offset + tile_size,
            ].copy()

        # Check texture quality
        low_texture = estimate_texture_quality(current_frame)

        # Pre-process current frame
        frame_processed = of.pre_process(current_frame)

        # Simulate frame timing (60 FPS)
        capture_time = i / 60.0

        # Run kernel - один вызов process() как в реальности
        t0 = time.perf_counter()
        pts, vx, vy, dt = of.process(
            frame_processed, capture_time=capture_time
        )
        sample_dt = time.perf_counter() - t0

        # Первый кадр - инициализация, пропускаем в результатах
        if i == 0:
            if verbose:
                print("[INFO] Frame 0: init (kernel stores as prev_image)")
            continue

        # Get estimated flow (in camera local coords if rotated)
        est_local_dx = -of.get_roll_vector()
        est_local_dy = -of.get_pitch_vector()

        # Transform estimated from camera local to world coordinates
        if yaw_follow and abs(rotation_angle) > 0.1:
            # Image was rotated by rotation_angle
            # To get world coords: rotate vector by -rotation_angle
            rad = np.radians(-rotation_angle)
            cos_a, sin_a = np.cos(rad), np.sin(rad)
            estimated_dx = est_local_dx * cos_a - est_local_dy * sin_a
            estimated_dy = est_local_dx * sin_a + est_local_dy * cos_a
        else:
            estimated_dx = est_local_dx
            estimated_dy = est_local_dy

        # Compute errors
        error_dx = estimated_dx - gt_dx
        error_dy = estimated_dy - gt_dy
        epe = np.sqrt(error_dx**2 + error_dy**2)

        num_features = len(pts) if pts is not None and len(pts) > 0 else 0

        # Update accumulated tracks for visualization
        # Store first position as start
        if len(gt_positions) == 0:
            start_tile_x = tile_x
            start_tile_y = tile_y

        # GT positions: actual TIFF coordinates
        gt_positions.append((tile_x, tile_y))

        # Estimated cumulative: add vector (converted to TIFF px if resampled)
        if resample_scale > 1.0:
            est_dx_tiff = estimated_dx * resample_scale
            est_dy_tiff = estimated_dy * resample_scale
        else:
            est_dx_tiff = estimated_dx
            est_dy_tiff = estimated_dy

        est_cumulative.append(
            (
                est_cumulative[-1][0] + est_dx_tiff,
                est_cumulative[-1][1] + est_dy_tiff,
            )
        )

        # Visualization
        if visualize and track_visualizer is not None:
            vis_frame = track_visualizer.render(
                current_frame=current_frame,
                start_x=start_tile_x,
                start_y=start_tile_y,
                gt_positions=gt_positions,
                est_cumulative=est_cumulative,
                gt_dx=gt_dx,
                gt_dy=gt_dy,
                estimated_dx=estimated_dx,
                estimated_dy=estimated_dy,
                epe=epe,
                sample_id=i,
                num_features=num_features,
                low_texture=low_texture,
                flow_points=pts if pts is not None and len(pts) > 0 else None,
                flow_vectors_x=vx if vx is not None and len(vx) > 0 else None,
                flow_vectors_y=vy if vy is not None and len(vy) > 0 else None,
                tile_x=tile_x,
                tile_y=tile_y,
                current_yaw=current_yaw,
            )
            cv2.imshow("Optical Flow Benchmark", vis_frame)
            key = cv2.waitKey(vis_delay)

            if key == ord("q") or key == 27:  # Q or ESC to quit
                print("\n[INFO] Visualization stopped by user")
                break
            elif key == ord(" "):  # Space to pause
                print("[INFO] Paused. Press any key to continue...")
                cv2.waitKey(0)
            elif key == ord("r") or key == ord("R"):  # Reset track
                gt_positions = [(tile_x, tile_y)]
                est_cumulative = [(0.0, 0.0)]
                start_tile_x = tile_x
                start_tile_y = tile_y
                print("[INFO] Track reset")
            elif key == ord("f") or key == ord("F"):  # Toggle follow mode
                track_visualizer.follow_mode = not track_visualizer.follow_mode
                mode = "ON" if track_visualizer.follow_mode else "OFF"
                print(f"[INFO] Follow mode: {mode}")
            elif key == ord("+") or key == ord("="):  # Zoom in
                track_visualizer.zoom_in()
            elif key == ord("-") or key == ord("_"):  # Zoom out
                track_visualizer.zoom_out()
            elif key == ord("w") or key == ord("W") or key == 82:  # Pan up
                track_visualizer.follow_mode = False
                track_visualizer.pan(0, -50)
            elif key == ord("s") or key == ord("S") or key == 84:  # Pan down
                track_visualizer.follow_mode = False
                track_visualizer.pan(0, 50)
            elif key == ord("a") or key == ord("A") or key == 81:  # Pan left
                track_visualizer.follow_mode = False
                track_visualizer.pan(-50, 0)
            elif key == ord("d") or key == ord("D") or key == 83:  # Pan right
                track_visualizer.follow_mode = False
                track_visualizer.pan(50, 0)

        result = SampleResult(
            sample_id=i,
            tile_x=int(tile_x),
            tile_y=int(tile_y),
            gt_dx=gt_dx,
            gt_dy=gt_dy,
            estimated_dx=estimated_dx,
            estimated_dy=estimated_dy,
            error_dx=error_dx,
            error_dy=error_dy,
            epe=epe,
            num_features=num_features,
            dt_seconds=sample_dt,
            low_texture=low_texture,
        )
        results.append(result)

        if verbose and (i + 1) % 10 == 0:
            print(
                f"[INFO] Progress: {i + 1}/{num_samples}, EPE: {epe: .3f} px"
            )

    total_time = time.perf_counter() - start_time
    reader.close()

    if visualize:
        cv2.destroyAllWindows()

    # Compute aggregated metrics
    valid_results = [r for r in results if not r.low_texture]
    all_epe = (
        np.array([r.epe for r in valid_results])
        if valid_results
        else np.array([0.0])
    )
    all_error_dx = (
        np.array([r.error_dx for r in valid_results])
        if valid_results
        else np.array([0.0])
    )
    all_error_dy = (
        np.array([r.error_dy for r in valid_results])
        if valid_results
        else np.array([0.0])
    )

    mae_dx = float(np.mean(np.abs(all_error_dx)))
    mae_dy = float(np.mean(np.abs(all_error_dy)))
    mae_epe = float(np.mean(all_epe))
    p95_epe = float(np.percentile(all_epe, 95)) if len(all_epe) > 0 else 0.0
    pass_count = int(np.sum(all_epe <= tolerance))
    pass_rate = pass_count / len(valid_results) if valid_results else 0.0
    low_texture_count = sum(1 for r in results if r.low_texture)

    # Calculate track cumulative error (drift)
    track_drift_px = 0.0
    gt_final_displacement_x = 0.0
    gt_final_displacement_y = 0.0
    est_final_displacement_x = 0.0
    est_final_displacement_y = 0.0

    if len(gt_positions) > 0 and len(est_cumulative) > 0:
        gt_final_displacement_x = gt_positions[-1][0] - start_tile_x
        gt_final_displacement_y = gt_positions[-1][1] - start_tile_y
        est_final_displacement_x = est_cumulative[-1][0]
        est_final_displacement_y = est_cumulative[-1][1]
        track_drift_px = float(
            np.sqrt(
                (est_final_displacement_x - gt_final_displacement_x) ** 2
                + (est_final_displacement_y - gt_final_displacement_y) ** 2
            )
        )

    report = BenchmarkReport(
        tiff_path=str(Path(tiff_path).resolve()),
        tiff_width=reader.width,
        tiff_height=reader.height,
        tile_size=tile_size,
        num_samples=num_samples,
        max_shift=max_shift,
        tolerance_px=tolerance,
        mae_dx=mae_dx,
        mae_dy=mae_dy,
        mae_epe=mae_epe,
        p95_epe=p95_epe,
        pass_rate=pass_rate,
        low_texture_count=low_texture_count,
        track_drift_px=track_drift_px,
        gt_final_displacement_x=gt_final_displacement_x,
        gt_final_displacement_y=gt_final_displacement_y,
        est_final_displacement_x=est_final_displacement_x,
        est_final_displacement_y=est_final_displacement_y,
        kernel_config=kernel_config,
        samples=[asdict(r) for r in results],
        total_time_seconds=total_time,
        avg_time_per_sample_ms=(
            (total_time / num_samples) * 1000 if num_samples > 0 else 0
        ),
    )

    return report


def print_summary(report: BenchmarkReport):
    """Print a human-readable summary of the benchmark results."""
    print("\n" + "=" * 60)
    print("OPTICAL FLOW BENCHMARK RESULTS")
    print("=" * 60)
    print(f"TIFF: {report.tiff_path}")
    print(f"Image size: {report.tiff_width}x{report.tiff_height}")
    print(f"Tile size: {report.tile_size}x{report.tile_size}")
    low_tex = report.low_texture_count
    print(f"Samples: {report.num_samples} (low-texture excluded: {low_tex})")
    print(f"Max shift: ±{report.max_shift} px")
    print(f"Tolerance: {report.tolerance_px} px")
    print("-" * 60)
    print("METRICS:")
    print(f"  MAE (dx):     {report.mae_dx: .3f} px")
    print(f"  MAE (dy):     {report.mae_dy: .3f} px")
    print(f"  MAE (EPE):    {report.mae_epe: .3f} px")
    print(f"  P95 (EPE):    {report.p95_epe: .3f} px")
    tol = report.tolerance_px
    print(f"  Pass rate:    {report.pass_rate * 100: .1f}% (EPE <= {tol} px)")
    print("-" * 60)
    print("TIMING:")
    print(f"  Total time:   {report.total_time_seconds: .2f} s")
    print(f"  Avg per sample: {report.avg_time_per_sample_ms: .1f} ms")
    print("-" * 60)
    print("TRACK CUMULATIVE ERROR (Route End-to-End):")
    print(
        f"  GT displacement:  ({report.gt_final_displacement_x: .1f}, "
        f"{report.gt_final_displacement_y: .1f}) px"
    )
    print(
        f"  Est displacement: ({report.est_final_displacement_x: .1f}, "
        "{report.est_final_displacement_y:.1f}) px"
    )
    print(f"  Track Drift:      {report.track_drift_px: .1f} px")
    print("-" * 60)

    # Quality assessment
    thresholds = {
        "mae": 1.5,
        "p95": 3.0,
        "pass_rate": 0.90,
    }
    passed = (
        report.mae_epe <= thresholds["mae"]
        and report.p95_epe <= thresholds["p95"]
        and report.pass_rate >= thresholds["pass_rate"]
    )

    print("QUALITY ASSESSMENT:")
    mae_ok = report.mae_epe <= thresholds["mae"]
    p95_ok = report.p95_epe <= thresholds["p95"]
    rate_ok = report.pass_rate >= thresholds["pass_rate"]
    rate_pct = thresholds["pass_rate"] * 100
    mae_res = "PASS" if mae_ok else "FAIL"
    p95_res = "PASS" if p95_ok else "FAIL"
    print(f"  MAE <= {thresholds['mae']} px:     {mae_res}")
    print(f"  P95 <= {thresholds['p95']} px:     {p95_res}")
    print(f"  Pass-rate >= {rate_pct: .0f}%: {'PASS' if rate_ok else 'FAIL'}")
    print("=" * 60)
    print(f"OVERALL: {'PASS' if passed else 'FAIL'}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Optical Flow kernel benchmark on GeoTIFF dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--tiff", "-t", required=True, help="Path to input TIFF file"
    )
    parser.add_argument(
        "--tile-size",
        "-s",
        type=int,
        default=640,
        help="Size of tiles to extract (default: 640)",
    )
    parser.add_argument(
        "--max-shift",
        "-m",
        type=int,
        default=20,
        help="Maximum shift in pixels (default: 20)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=2.0,
        help="Error tolerance in pixels for pass-rate (default: 2.0)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output JSON report file path (optional)",
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true", help="Suppress progress output"
    )
    parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Show real-time visualization of optical flow",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=1,
        help="Delay between frames in ms for visualization (default: 1)",
    )

    # Flight simulation parameters
    parser.add_argument(
        "--flight-sim",
        action="store_true",
        help="Enable flight simulation mode with physical parameters",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=15.0,
        help="Flight speed in m/s (default: 15.0 for Gatewing X100)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=60.0,
        help="Camera frame rate in Hz (default: 60)",
    )
    parser.add_argument(
        "--gsd",
        type=float,
        default=None,
        help="Override GSD in m/pixel (default: read from TIFF)",
    )
    parser.add_argument(
        "--altitude",
        type=float,
        default=None,
        help="Flight altitude in meters (calculates GSD from FOV)",
    )

    # Real camera simulation (matches GDCOpticalSensors launcher config)
    parser.add_argument(
        "--real-camera",
        action="store_true",
        help="Use real camera params from config (640x480 @ 60fps)",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=60.0,
        help="Camera horizontal FOV in degrees (default: 60)",
    )
    parser.add_argument(
        "--yaw-follow",
        action="store_true",
        help="Rotate camera to follow movement direction (yaw)",
    )

    # Track/route options
    parser.add_argument(
        "--track",
        type=str,
        choices=[
            "lawnmower",
            "spiral",
            "diagonal",
            "random-walk",
            "interactive",
        ],
        default=None,
        help="Flight track pattern or 'interactive' to draw route",
    )
    parser.add_argument(
        "--waypoints",
        type=str,
        default=None,
        help="Waypoints as JSON [[x,y], ...] array",
    )
    parser.add_argument(
        "--route-file",
        type=str,
        default=None,
        help="Load/save route from/to JSON file",
    )
    parser.add_argument(
        "--track-margin",
        type=float,
        default=0.25,
        help="Margin from edges as fraction (default: 0.25)",
    )
    parser.add_argument(
        "--track-spacing",
        type=int,
        default=None,
        help="Spacing between track lines in pixels (default: tile_size)",
    )

    args = parser.parse_args()

    # Validate TIFF exists
    tiff_path = Path(args.tiff)
    if not tiff_path.exists():
        print(f"[ERROR] TIFF file not found: {tiff_path}")
        sys.exit(1)

    # Handle waypoints from various sources
    waypoints = None
    if args.waypoints:
        waypoints = json.loads(args.waypoints)
    elif (
        args.route_file
        and Path(args.route_file).exists()
        and args.track != "interactive"
    ):
        # Load route from file (unless interactive mode - will save to it)
        with open(args.route_file, "r") as f:
            route_data = json.load(f)
            waypoints = route_data.get("waypoints", route_data)
            if isinstance(waypoints, dict):
                waypoints = waypoints.get("waypoints", [])
        print(
            f"[INFO] Loaded {len(waypoints)} waypoints from {args.route_file}"
        )

    # Run benchmark
    report = run_benchmark(
        tiff_path=str(tiff_path),
        tile_size=args.tile_size,
        max_shift=args.max_shift,
        tolerance=args.tolerance,
        verbose=not args.quiet,
        visualize=args.visualize,
        vis_delay=args.delay,
        flight_sim=args.flight_sim,
        flight_speed=args.speed,
        flight_fps=args.fps,
        gsd_override=args.gsd,
        altitude=args.altitude,
        real_camera=args.real_camera,
        camera_fov=args.camera_fov,
        track_type=args.track,
        track_margin=args.track_margin,
        track_spacing=args.track_spacing,
        waypoints=waypoints,
        route_file=args.route_file if args.track == "interactive" else None,
        yaw_follow=args.yaw_follow,
    )

    # Print summary
    print_summary(report)

    # Save JSON report if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Custom encoder for numpy types
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                if isinstance(obj, np.floating):
                    return float(obj)
                if isinstance(obj, np.bool_):
                    return bool(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                asdict(report),
                f,
                indent=2,
                ensure_ascii=False,
                cls=NumpyEncoder,
            )
        print(f"\n[INFO] Report saved to: {output_path}")

    # Print track error summary
    print("\n" + "=" * 60)
    print("TRACK ERROR SUMMARY")
    print("=" * 60)
    print(f"Mean Absolute Error (EPE):  {report.mae_epe: .3f} px")
    print(f"95th Percentile Error:      {report.p95_epe: .3f} px")
    print(f"Pass Rate:                  {report.pass_rate * 100: .1f}%")
    print(
        f"Track Drift (End-to-End):   {report.track_drift_px: .1f} px",
    )
    print(
        "  GT final position:        "
        f"({report.gt_final_displacement_x: .1f}, "
        f"{report.gt_final_displacement_y: .1f}) px"
    )
    print(
        "  Est final position:       "
        f"({report.est_final_displacement_x: .1f}, "
        f"{report.est_final_displacement_y: .1f}) px"
    )
    print(f"Low Texture Frames:         {report.low_texture_count}")
    print(f"Total Frames Processed:     {report.num_samples}")
    print(
        f"Average Time per Frame:     {report.avg_time_per_sample_ms: .1f} ms"
    )
    print("=" * 60)

    # Keep window open - wait for user input before exit
    print("\n[INFO] Benchmark completed. Press Enter to exit...")
    input()


if __name__ == "__main__":
    main()
