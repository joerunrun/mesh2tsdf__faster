#include "pybind_common.h"
#include "tsdf_cuda.h"

using namespace mesh2tsdf_py;

py::array_t<float> compute_udf_cuda(
    py::array_t<double, py::array::c_style | py::array::forcecast> vertices,
    py::array_t<int, py::array::c_style | py::array::forcecast> faces,
    double truncation,
    int size,
    double sample_spacing_factor,
    double step_size_factor,
    double direction_ratio_small,
    double direction_ratio_medium,
    int direction_budget_small,
    int direction_budget_medium,
    int direction_budget_large,
    int edge_interp_count,
    int vertex_pair_interp_count) {
  const std::vector<Vec3d> parsed_vertices = parse_vertices(vertices);
  const std::vector<Vec3i> parsed_faces = parse_faces(faces);
  mesh2tsdf::TsdfTuningParams params;
  params.sample_spacing_factor = sample_spacing_factor;
  params.step_size_factor = step_size_factor;
  params.direction_ratio_small = direction_ratio_small;
  params.direction_ratio_medium = direction_ratio_medium;
  params.direction_budget_small = direction_budget_small;
  params.direction_budget_medium = direction_budget_medium;
  params.direction_budget_large = direction_budget_large;
  params.edge_interp_count = edge_interp_count;
  params.vertex_pair_interp_count = vertex_pair_interp_count;
  return vector_to_grid(
      mesh2tsdf::compute_udf_cuda(parsed_vertices, parsed_faces, truncation, size, params),
      size);
}

py::array_t<float> compute_sign_mask_cuda(
    py::array_t<double, py::array::c_style | py::array::forcecast> vertices,
    py::array_t<int, py::array::c_style | py::array::forcecast> faces,
    int size) {
  const std::vector<Vec3d> parsed_vertices = parse_vertices(vertices);
  const std::vector<Vec3i> parsed_faces = parse_faces(faces);
  return vector_to_grid(
      mesh2tsdf::compute_sign_mask_cuda(parsed_vertices, parsed_faces, size),
      size);
}

py::array_t<float> compute_exact_udf_cuda(
    py::array_t<double, py::array::c_style | py::array::forcecast> vertices,
    py::array_t<int, py::array::c_style | py::array::forcecast> faces,
    int size) {
  const std::vector<Vec3d> parsed_vertices = parse_vertices(vertices);
  const std::vector<Vec3i> parsed_faces = parse_faces(faces);
  return vector_to_grid(
      mesh2tsdf::compute_exact_udf_cuda(parsed_vertices, parsed_faces, size),
      size);
}

PYBIND11_MODULE(core_cuda, m) {
  m.def("compute_udf",
        &compute_udf_cuda,
        py::arg("vertices"),
        py::arg("faces"),
        py::arg("truncation"),
        py::arg("size") = 128,
        py::arg("sample_spacing_factor") = 1.0,
        py::arg("step_size_factor") = 1.0,
        py::arg("direction_ratio_small") = 2.0,
        py::arg("direction_ratio_medium") = 4.0,
        py::arg("direction_budget_small") = 1,
        py::arg("direction_budget_medium") = 3,
        py::arg("direction_budget_large") = 5,
        py::arg("edge_interp_count") = 0,
        py::arg("vertex_pair_interp_count") = 0,
        "Compute a narrow-band unsigned distance field with the CUDA backend.");

  m.def("compute_sign_mask",
        &compute_sign_mask_cuda,
        py::arg("vertices"),
        py::arg("faces"),
        py::arg("size") = 128,
        "Compute an inside/outside sign mask with the CUDA backend.");

  m.def("compute_exact_udf",
        &compute_exact_udf_cuda,
        py::arg("vertices"),
        py::arg("faces"),
        py::arg("size") = 128,
        "Compute the exact unsigned-distance ground-truth field with the CUDA backend.");
}
