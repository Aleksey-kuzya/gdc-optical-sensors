#!/usr/bin/env python3
"""
Standalone test for simulation video backend.
Tests the virtual camera without SITL or MAVLink.
"""

from pathlib import Path
import sys
import time


PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    import cv2

    from GDCOpticalSensors.platforms.video.sim import SimVideoInput

    print("=" * 60)
    print("Simulation Video Backend Test")
    print("=" * 60)

    # Create virtual video input
    video = SimVideoInput(
        width=640,
        height=480,
        fps=30,
        fov_deg=60.0,
        map_size_m=100.0,
        engine="opencv",
        initial_altitude=5.0,
    )

    print("Opening virtual camera...")
    video.open()
    print(f"Camera opened: {video.is_opened()}")

    # Set initial velocity (simulate moving drone)
    video.set_camera_velocity(vx=2.0, vy=1.0, vz=0.0)

    state = video.get_state()
    print(
        "Initial state: "
        f"x={state.camera.x: .2f}, "
        f"y={state.camera.y: .2f}, "
        f"alt={state.camera.altitude: .2f}"
    )

    print("\nGenerating frames...")
    print("Press 'q' to quit, 's' to save frame\n")

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            # Get frame (NV12 format)
            frame_nv12 = video._get_frame_impl()
            frame_count += 1

            # Convert NV12 to BGR for display
            height = 480
            y_plane = frame_nv12[:height, :]

            # Simple grayscale display (Y plane only)
            frame_gray = y_plane

            # Add info overlay
            state = video.get_state()
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0

            info_text = [
                f"FPS: {fps: .1f}",
                f"Frame: {frame_count}",
                f"Pos: ({state.camera.x: .1f}, {state.camera.y: .1f})",
                f"Alt: {state.camera.altitude: .1f}m",
                f"Vel: ({state.camera.vx: .1f}, {state.camera.vy: .1f})",
            ]

            display = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
            for i, text in enumerate(info_text):
                cv2.putText(
                    display,
                    text,
                    (10, 25 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )

            cv2.imshow("Simulation Camera", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                filename = f"sim_frame_{frame_count}.png"
                cv2.imwrite(filename, display)
                print(f"Saved: {filename}")

            # Print status every second
            if frame_count % 30 == 0:
                print(
                    f"Frame {frame_count}: "
                    f"pos=({state.camera.x: .1f}, {state.camera.y: .1f}), "
                    f"alt={state.camera.altitude: .1f}m, fps={fps: .1f}"
                )

    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        video.close()
        cv2.destroyAllWindows()

    print(f"\nTotal frames: {frame_count}")
    print(f"Average FPS: {frame_count / (time.time() - start_time): .1f}")


if __name__ == "__main__":
    main()
