"""Tests for the core compute API."""

import numpy as np
import pytest

from mesh2tsdf import compute, normalize_mesh_to_unit_box, mesh2tsdf, mesh_sign_mask


def _simple_triangle():
    """A single triangle in [-1, 1]^3."""
    vertices = np.array([
        [0.0, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0],
    ], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    return vertices, faces


def _unit_cube():
    """A unit cube centered at origin, fitting in [-0.5, 0.5]^3."""
    vertices = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # -z
        [4, 6, 5], [4, 7, 6],  # +z
        [0, 4, 5], [0, 5, 1],  # -y
        [2, 6, 7], [2, 7, 3],  # +y
        [0, 3, 7], [0, 7, 4],  # -x
        [1, 5, 6], [1, 6, 2],  # +x
    ], dtype=np.int32)
    return vertices, faces


class TestNormalizeMeshToUnitBox:
    def test_output_in_range(self):
        vertices = np.random.randn(100, 3) * 10
        normalized, center, scale = normalize_mesh_to_unit_box(vertices)
        assert normalized.min() >= -1.0
        assert normalized.max() <= 1.0

    def test_center_and_scale(self):
        vertices = np.array([[1, 2, 3], [5, 6, 7]], dtype=np.float64)
        normalized, center, scale = normalize_mesh_to_unit_box(vertices)
        np.testing.assert_allclose(center, [3, 4, 5])

    def test_mesh_scale_param(self):
        vertices = np.array([[-1, -1, -1], [1, 1, 1]], dtype=np.float64)
        norm_08, _, _ = normalize_mesh_to_unit_box(vertices, mesh_scale=0.8)
        norm_05, _, _ = normalize_mesh_to_unit_box(vertices, mesh_scale=0.5)
        assert abs(norm_08).max() > abs(norm_05).max()


class TestMesh2tsdf:
    def test_output_shape(self):
        vertices, faces = _simple_triangle()
        result = mesh2tsdf(vertices, faces, truncation=0.1, size=8, backend="python")
        assert result.shape == (8, 8, 8)
        assert result.dtype == np.float32

    def test_values_in_range(self):
        vertices, faces = _simple_triangle()
        truncation = 0.2
        result = mesh2tsdf(vertices, faces, truncation=truncation, size=8, backend="python")
        assert result.min() >= 0.0
        assert result.max() <= truncation + 1e-6

    def test_signed_distance(self):
        vertices, faces = _unit_cube()
        result = mesh2tsdf(vertices, faces, truncation=0.5, size=8, signed_distance=True, backend="python")
        assert result.min() < 0.0
        assert result.max() > 0.0


class TestMeshSignMask:
    def test_output_shape(self):
        vertices, faces = _unit_cube()
        mask = mesh_sign_mask(vertices, faces, size=8, backend="python")
        assert mask.shape == (8, 8, 8)
        assert mask.dtype == np.float32

    def test_values_are_signs(self):
        vertices, faces = _unit_cube()
        mask = mesh_sign_mask(vertices, faces, size=8, backend="python")
        unique = set(np.unique(mask))
        assert unique <= {-1.0, 1.0}

    def test_has_interior(self):
        vertices, faces = _unit_cube()
        mask = mesh_sign_mask(vertices, faces, size=16, backend="python")
        assert (mask < 0).any()


class TestCompute:
    def test_basic_sdf(self):
        vertices, faces = _unit_cube()
        result = compute(vertices, faces, clamp_distance=0.3, size=8, backend="python")
        assert result.shape == (8, 8, 8)
        assert result.min() < 0.0

    def test_unsigned(self):
        vertices, faces = _unit_cube()
        result = compute(vertices, faces, clamp_distance=0.3, size=8, signed_distance=False, backend="python")
        assert result.min() >= 0.0
