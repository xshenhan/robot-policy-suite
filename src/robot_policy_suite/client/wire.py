"""MessagePack wire format of the ZMQ transport (protocol ``rps/1``).

Messages are MessagePack maps. NumPy arrays of bool, integer or float dtype travel as extension
type 42 holding ``[dtype.str, shape, raw bytes]``. This module has no controller or model imports.
"""
import msgpack
import numpy as np

PROTOCOL = "rps/1"  # Sent in every request and reply.
_ARRAY = 42  # MessagePack extension type code of a NumPy array.


def _encode(value):
    """msgpack `default` hook: encode a numeric NumPy array as an array extension.

    Raises TypeError for any other type msgpack cannot pack, ValueError for non-numeric arrays.
    """
    if not isinstance(value, np.ndarray):
        raise TypeError(f"Unsupported wire value: {type(value).__name__}")
    if value.dtype.kind not in "buif":
        raise ValueError("Expected a numeric array")
    array = np.ascontiguousarray(value)
    return msgpack.ExtType(_ARRAY, msgpack.packb(
        [array.dtype.str, list(array.shape), array.tobytes()], use_bin_type=True))


def _decode(code, value):
    if code != _ARRAY:
        raise ValueError(f"Unknown wire extension: {code}")
    dtype, shape, data = msgpack.unpackb(value, raw=False)
    dtype = np.dtype(dtype)
    if dtype.kind not in "buif":
        raise ValueError("Expected a numeric array")
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def pack(message):
    """Encode `message` to bytes; NumPy arrays become array extensions."""
    return msgpack.packb(message, default=_encode, use_bin_type=True)


def unpack(data):
    """Decode bytes from `pack`; array extensions become writable NumPy arrays."""
    return msgpack.unpackb(data, raw=False, ext_hook=_decode)
