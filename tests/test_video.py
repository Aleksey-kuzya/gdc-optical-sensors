"""
Tests for video modules: VideoInterface and VideoBase.
"""

import numpy as np
import pytest

from GDCOpticalSensors.core.base.video import VideoInputBase
from GDCOpticalSensors.core.interface.video import Profile


class ConcreteVideoImplementation(VideoInputBase):
    """Concrete implementation of VideoBase for testing."""

    def __init__(self):
        super().__init__()
        self._mock_opened = False
        self._mock_shape = (480, 640, 3)
        self._mock_frame = np.zeros(self._mock_shape, dtype=np.uint8)

    def _open_impl(self):
        self._mock_opened = True

    def _close_impl(self):
        self._mock_opened = False

    def _get_frame_impl(self):
        return self._mock_frame.copy()

    def _get_shape_impl(self):
        return self._mock_shape

    def _is_opened_impl(self):
        return self._mock_opened


class TestVideoBase:
    """Test suite for VideoBase class."""

    @pytest.fixture
    def video_implementation(self):
        """Fixture providing a concrete video implementation."""
        return ConcreteVideoImplementation()

    def test_initialization(self, video_implementation):
        """Test VideoBase initialization."""
        video = video_implementation

        assert video._opened is False
        assert video._shape is None
        assert hasattr(video, "logger")
        assert video.logger.name == "FlightAssistant.VideoInput"

    def test_is_opened_initial_state(self, video_implementation):
        """Test is_opened method returns False initially."""
        video = video_implementation

        assert video.is_opened() is False
        assert video._opened is False

    def test_open_video(self, video_implementation):
        """Test opening video."""
        video = video_implementation

        # Initially closed
        assert not video.is_opened()

        # Open video
        video.open()

        # Should be opened now
        assert video.is_opened()
        assert video._opened is True

    def test_close_video(self, video_implementation):
        """Test closing video."""
        video = video_implementation

        # Open first
        video.open()
        assert video.is_opened()

        # Close video
        video.close()

        # Should be closed now
        assert not video.is_opened()
        assert video._opened is False

    def test_close_already_closed_video(self, video_implementation):
        """Test closing already closed video."""
        video = video_implementation

        # Should not raise error
        video.close()
        assert not video.is_opened()

    def test_open_already_opened_video(self, video_implementation):
        """Test opening already opened video."""
        video = video_implementation

        # Open first
        video.open()

        # Try to open again
        video.open()

        # Should still be opened
        assert video.is_opened()

    def test_get_frame_when_closed(self, video_implementation):
        """Test get_frame raises RuntimeError when video is closed."""
        video = video_implementation

        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_frame()

    def test_get_frame_when_opened(self, video_implementation):
        """Test get_frame returns frame when video is opened."""
        video = video_implementation

        # Open video
        video.open()

        frame = video.get_frame()
        assert frame is not None
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (480, 640, 3)

    def test_get_shape_when_closed(self, video_implementation):
        """Test get_shape raises RuntimeError when video is closed."""
        video = video_implementation

        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_shape()

    def test_get_shape_when_opened(self, video_implementation):
        """Test get_shape returns shape when video is opened."""
        video = video_implementation

        # Open video
        video.open()

        shape = video.get_shape()
        assert shape == (480, 640, 3)

    def test_get_shape_cached(self, video_implementation):
        """Test get_shape caches the result."""
        video = video_implementation

        # Open video
        video.open()

        # First call should set _shape
        shape1 = video.get_shape()
        assert video._shape == shape1

        # Second call should return cached value
        shape2 = video.get_shape()
        assert shape1 == shape2


class TestVideoBaseIntegration:
    """Integration tests for VideoBase."""

    @pytest.fixture
    def video_implementation(self):
        """Fixture providing a concrete video implementation."""
        return ConcreteVideoImplementation()

    def test_full_video_workflow(self, video_implementation):
        """Test complete workflow: open, get frame and shape, close."""
        video = video_implementation

        # 1. Initial state
        assert not video.is_opened()

        # 2. Open video
        video.open()
        assert video.is_opened()

        # 3. Get shape and frame
        shape = video.get_shape()
        assert shape == (480, 640, 3)

        frame = video.get_frame()
        assert frame is not None
        assert frame.shape == shape

        # 4. Close video
        video.close()
        assert not video.is_opened()

        # 5. Verify closed state
        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_frame()
        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_shape()

    def test_multiple_open_close_cycles(self, video_implementation):
        """Test multiple open/close cycles."""
        video = video_implementation

        for i in range(3):
            # Open
            video.open()
            assert video.is_opened()

            # Get frame
            frame = video.get_frame()
            assert frame is not None

            # Close
            video.close()
            assert not video.is_opened()

    def test_state_consistency_after_operations(self, video_implementation):
        """Test that video state remains consistent after operations."""
        video = video_implementation

        # Test operations on closed video - all should raise RuntimeError
        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_frame()
        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_shape()

        # Open video
        video.open()

        # Now everything should work
        assert video.get_frame() is not None
        assert video.get_shape() is not None

        # Close and verify state again
        video.close()
        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_frame()


class TestVideoBaseEdgeCases:
    """Edge case tests for VideoBase."""

    @pytest.fixture
    def video_implementation(self):
        """Fixture providing a concrete video implementation."""
        return ConcreteVideoImplementation()

    @pytest.fixture
    def failing_video_implementation(self):
        """Fixture providing a video implementation that fails operations."""

        class FailingVideoImplementation(VideoInputBase):
            def _open_impl(self):
                raise RuntimeError("Failed to open video")

            def _close_impl(self):
                raise RuntimeError("Failed to close video")

            def _get_frame_impl(self):
                raise RuntimeError("Failed to get frame")

            def _get_shape_impl(self):
                raise RuntimeError("Failed to get shape")

            def _is_opened_impl(self):
                return False

        return FailingVideoImplementation()

    def test_implementation_failures_propagate(
        self, failing_video_implementation
    ):
        """Test that implementation failures propagate correctly."""
        video = failing_video_implementation

        # These should raise RuntimeError
        with pytest.raises(RuntimeError, match="Failed to open video"):
            video.open()

        # Since open failed, accessors should fail with "not opened".
        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_frame()
        with pytest.raises(RuntimeError, match="Video is not opened"):
            video.get_shape()

    def test_shape_caching_behavior(self, video_implementation):
        """Test shape caching behavior."""
        video = video_implementation

        # Open video
        video.open()

        # Get shape - should call implementation and cache
        shape1 = video.get_shape()
        assert video._shape == shape1

        # Modify the mock shape in implementation
        video._mock_shape = (720, 1280, 3)

        # Get shape again - should return cached value, not new mock shape
        shape2 = video.get_shape()
        assert shape2 == shape1  # Should be cached value
        assert shape2 != video._mock_shape  # Should not be the new mock shape

        # Close and reopen to clear cache
        video.close()
        assert video._shape == shape1  # Cache should still be there

        video.open()
        # _shape is only reset on new calls, cached value persists
        shape3 = video.get_shape()
        assert shape3 == shape1  # Still cached


class TestVideoBasePerformance:
    """Performance tests for VideoBase."""

    @pytest.fixture
    def video_implementation(self):
        """Fixture providing a concrete video implementation."""
        return ConcreteVideoImplementation()

    @pytest.mark.slow
    def test_multiple_frame_retrieval_performance(self, video_implementation):
        """Test performance of multiple frame retrievals."""
        import time

        video = video_implementation

        # Open video
        video.open()

        start_time = time.time()

        # Get 100 frames
        for _ in range(100):
            frame = video.get_frame()
            assert frame is not None

        end_time = time.time()
        execution_time = end_time - start_time

        # Should complete in reasonable time (less than 1 second)
        assert execution_time < 1.0

        video.close()

    @pytest.mark.slow
    def test_rapid_open_close_performance(self, video_implementation):
        """Test performance of rapid open/close operations."""
        import time

        video = video_implementation

        start_time = time.time()

        # Rapid open/close cycles
        for _ in range(50):
            video.open()
            assert video.is_opened()
            video.close()
            assert not video.is_opened()

        end_time = time.time()
        execution_time = end_time - start_time

        # Should complete in reasonable time (less than 1 second)
        assert execution_time < 1.0


class TestVideoInterface:
    """Test suite for VideoInterface (basic interface tests)."""

    def test_profile_dataclass(self):
        """Test Profile dataclass functionality."""
        profile = Profile(width=640, height=480, fps=30)

        assert profile.width == 640
        assert profile.height == 480
        assert profile.fps == 30

    def test_profile_equality(self):
        """Test Profile equality comparison."""
        profile1 = Profile(width=640, height=480, fps=30)
        profile2 = Profile(width=640, height=480, fps=30)
        profile3 = Profile(width=1280, height=720, fps=60)

        assert profile1 == profile2
        assert profile1 != profile3
        assert profile2 != profile3

    def test_profile_in_list(self):
        """Test Profile in list functionality."""
        profile1 = Profile(width=640, height=480, fps=30)
        profile2 = Profile(width=1280, height=720, fps=60)
        profile3 = Profile(width=640, height=480, fps=30)  # Same as profile1

        profiles = [profile1, profile2]

        assert profile1 in profiles
        assert profile2 in profiles
        assert profile3 in profiles  # Should be equal to profile1
