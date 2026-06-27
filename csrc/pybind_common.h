#ifndef MESH2TSDF_PYBIND_COMMON_H
#define MESH2TSDF_PYBIND_COMMON_H

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <vector>

#include "vec.h"

namespace py = pybind11;

namespace mesh2tsdf_py {

inline std::vector<Vec3d> parse_vertices(
    py::array_t<double, py::array::c_style | py::array::forcecast> vertices) {
  if (vertices.ndim() != 2 || vertices.shape(1) != 3) {
    throw std::runtime_error("vertices must have shape (N, 3)");
  }

  auto view = vertices.unchecked<2>();
  std::vector<Vec3d> parsed;
  parsed.reserve(static_cast<std::size_t>(vertices.shape(0)));
  for (py::ssize_t i = 0; i < vertices.shape(0); ++i) {
    parsed.emplace_back(view(i, 0), view(i, 1), view(i, 2));
  }
  return parsed;
}

inline std::vector<Vec3i> parse_faces(
    py::array_t<int, py::array::c_style | py::array::forcecast> faces) {
  if (faces.ndim() != 2 || faces.shape(1) != 3) {
    throw std::runtime_error("faces must have shape (M, 3)");
  }

  auto view = faces.unchecked<2>();
  std::vector<Vec3i> parsed;
  parsed.reserve(static_cast<std::size_t>(faces.shape(0)));
  for (py::ssize_t i = 0; i < faces.shape(0); ++i) {
    parsed.emplace_back(view(i, 0), view(i, 1), view(i, 2));
  }
  return parsed;
}

inline py::array_t<float> vector_to_grid(const std::vector<float>& values, int size) {
  py::array_t<float> grid({size, size, size});
  auto view = grid.mutable_unchecked<3>();
  for (int i = 0; i < size; ++i) {
    for (int j = 0; j < size; ++j) {
      for (int k = 0; k < size; ++k) {
        view(i, j, k) = values[i + size * (j + size * k)];
      }
    }
  }
  return grid;
}

}  // namespace mesh2tsdf_py

#endif
