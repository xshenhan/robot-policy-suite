"""Accuracy of `data.xr1.matrix_to_rotvec` against scipy's rotation vectors."""
import numpy as np
import pytest

from robot_policy_suite.data.xr1 import _aa2rotm, matrix_to_rotvec

Rotation = pytest.importorskip("scipy.spatial.transform").Rotation


def test_random_rotations_match_scipy():
    rotations = Rotation.random(4000, random_state=0)
    result = matrix_to_rotvec(rotations.as_matrix())
    np.testing.assert_allclose(result, rotations.as_rotvec(), atol=1e-12)
    # XR1 stores poses as float32 matrices; the only error allowed is that of rounding the input.
    single = rotations.as_matrix().astype(np.float32)
    expected = Rotation.from_matrix(single.astype(np.float64)).as_rotvec()
    np.testing.assert_allclose(matrix_to_rotvec(single), expected, atol=1e-6)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-6, 1e-3])
def test_small_angles(angle):
    axes = Rotation.random(500, random_state=1).as_rotvec()
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    rotvecs = axes * angle
    np.testing.assert_allclose(matrix_to_rotvec(Rotation.from_rotvec(rotvecs).as_matrix()), rotvecs, atol=1e-15)
    np.testing.assert_array_equal(matrix_to_rotvec(np.eye(3)), np.zeros(3))


@pytest.mark.parametrize("offset", [0.0, 1e-9, 1e-7, 1e-6])
def test_rotations_near_pi(offset):
    axes = Rotation.random(1000, random_state=2).as_rotvec()
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    matrices = Rotation.from_rotvec(axes * (np.pi - offset)).as_matrix()
    result = matrix_to_rotvec(matrices)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), np.pi - offset, atol=1e-9)
    # At pi itself the axis sign is arbitrary; the rotation must still be the same.
    np.testing.assert_allclose(_aa2rotm(result), matrices, atol=1e-9)
    if offset > 0:
        sign = np.sign(np.sum(result * axes, axis=1, keepdims=True))
        np.testing.assert_allclose(result * sign, axes * (np.pi - offset), atol=1e-7)
        np.testing.assert_allclose(result, Rotation.from_matrix(matrices).as_rotvec(), atol=1e-7)


def test_batch_shapes_and_dtype():
    matrices = Rotation.random(24, random_state=3).as_matrix()
    expected = Rotation.from_matrix(matrices).as_rotvec()
    for shape in [(24,), (4, 6), (2, 3, 4)]:
        result = matrix_to_rotvec(matrices.reshape(*shape, 3, 3))
        assert result.shape == (*shape, 3) and result.dtype == np.float64
        np.testing.assert_allclose(result.reshape(-1, 3), expected, atol=1e-12)
    single = matrix_to_rotvec(matrices[0].astype(np.float32))
    assert single.shape == (3,) and single.dtype == np.float64
    assert matrix_to_rotvec(np.zeros((0, 3, 3))).shape == (0, 3)
