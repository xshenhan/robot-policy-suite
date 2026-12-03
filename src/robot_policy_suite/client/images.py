"""Controller-side camera frame helpers: color order and rectification, at camera resolution.

Resizing to the model's input size happens on the server.
"""
import numpy as np

# Rectification the controller applies to camera frames before sending them; it must match the
# videos the checkpoint was trained on. Clients may also send the integer codes 0/1/2.
DISTORTION_MODES = {
    "none": 0,                # frames as the camera delivers them (pinhole cameras, e.g. RealSense)
    "empirical": 1,           # fisheye rectification with the controller's built-in (empirical) parameters
    "calibrated_fisheye": 2,  # each fisheye camera rectified with its recorded calibration (K, D), as
                              # `python -m robot_policy_suite.data.arx_rosbag` does for training videos
}


def distortion_mode(value):
    """Return the rectification name in `DISTORTION_MODES` for a name or an integer code.

    Raises:
        ValueError: If `value` is neither a known name nor a known code.
    """
    if isinstance(value, str) and value in DISTORTION_MODES:
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        for name, number in DISTORTION_MODES.items():
            if value == number:
                return name
    raise ValueError(f"Unknown camera rectification {value!r}; use one of {', '.join(DISTORTION_MODES)}")


def raw_rgb(frame, processor=None, channel="RGB"):
    """Rectify a camera frame once and return it as RGB at the camera's resolution.

    Args:
        frame: A uint8 [H, W, 3] camera frame.
        processor: Optional rectifier whose `prep(frame)` is applied first.
        channel: Color order of `frame`, "RGB" or "BGR".

    Returns:
        An RGB uint8 [H, W, 3] copy of the frame.

    Raises:
        ValueError: If the frame is not uint8 [H, W, 3] or `channel` is unknown.
    """
    frame = processor.prep(frame) if processor is not None else frame
    frame = np.asarray(frame)
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a uint8 color frame")
    if channel not in {"RGB", "BGR"}:
        raise ValueError(f"Unknown frame channel: {channel}")
    return (frame if channel == "RGB" else frame[..., ::-1]).copy()
