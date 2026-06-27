"""Tests for backend resolution and consistency."""

import numpy as np
import pytest

from mesh2tsdf._tsdf import _resolve_backend_module, mesh2tsdf


def _simple_triangle():
    vertices = np.array([
        [0.0, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0],
    ], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    return vertices, faces


class TestBackendResolution:
    def test_python_returns_none(self):
        assert _resolve_backend_module("python") is None

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            _resolve_backend_module("invalid_backend")

    def test_auto_does_not_raise(self):
        _resolve_backend_module("auto")


class TestBackendConsistency:
    def test_cpp_matches_python(self):
        try:
            _resolve_backend_module("cpp")
        except RuntimeError:
            pytest.skip("C++ backend not available")

        vertices, faces = _simple_triangle()
        truncation = 0.2
        size = 8

        python_result = mesh2tsdf(vertices, faces, truncation, size, backend="python")
        cpp_result = mesh2tsdf(vertices, faces, truncation, size, backend="cpp")

        np.testing.assert_allclose(python_result, cpp_result, atol=0.02)

    def test_cuda_matches_python(self):
        try:
            _resolve_backend_module("cuda")
        except RuntimeError:
            pytest.skip("CUDA backend not available")

        vertices, faces = _simple_triangle()
        truncation = 0.2
        size = 8

        python_result = mesh2tsdf(vertices, faces, truncation, size, backend="python")
        cuda_result = mesh2tsdf(vertices, faces, truncation, size, backend="cuda")

        np.testing.assert_allclose(python_result, cuda_result, atol=0.02)
