#include "tsdf_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "util.h"

namespace mesh2tsdf {

namespace {

// Architecture: “CPU prepares data, GPU executes in bulk.”
//
// CPU handles complex branching geometry logic (sampling, direction selection).
// GPU handles massively parallel simple work (ray propagation, atomicMin).
//
// Workflow:
// 1. CPU expands face/edge/vertex samples and directions into flat ray arrays
// 2. GPU runs two simple kernels:
//    - fill: initialize the entire UDF array to truncation
//    - propagate: one thread per ray, walk along ray and atomicMin into grid

constexpr double kWorldMin = -1.0;
constexpr double kWorldMax = 1.0;
constexpr double kWorldExtent = kWorldMax - kWorldMin;
constexpr double kEps = 1e-8;
constexpr double kCosineThreshold = 0.98;

constexpr float kEpsF = 1e-8f;
constexpr float kPiF = 3.14159265358979323846f;
constexpr int kThreadsPerBlock = 256;

struct GridSpec {
  int size;
  double truncation;
  double dx;
  double sample_spacing;
  double step_size;
  double center_origin;

  GridSpec(int size_in, double truncation_in, const TsdfTuningParams& params)
      : size(size_in),
        truncation(truncation_in),
        dx(kWorldExtent / static_cast<double>(size_in)),
        sample_spacing(std::max(params.sample_spacing_factor * dx, kEps)),
        step_size(std::max(params.step_size_factor * dx, kEps)),
        center_origin(kWorldMin + 0.5 * dx) {}
};

struct FlatRayBuffer {
  std::vector<float3> origins;
  std::vector<float3> directions;
};

struct FlatAdjacency {
  std::vector<int> offsets;
  std::vector<int> face_ids;
};

struct EdgeRef {
  int a = 0;
  int b = 0;
  int face_id = 0;
};

struct FlatRayBuildReport {
  std::size_t reserved_rays = 0;
  std::size_t face_rays = 0;
  std::size_t edge_rays = 0;
  std::size_t vertex_rays = 0;
  double adjacency_ms = 0.0;
  double reserve_ms = 0.0;
  double face_emit_ms = 0.0;
  double edge_emit_ms = 0.0;
  double vertex_emit_ms = 0.0;
  bool skipped_edge_vertex = false;
};

struct StructuredSampleBuffer {
  std::vector<float3> face_origins;
  std::vector<float3> face_normals;
  std::vector<float3> edge_origins;
  std::vector<float3> edge_basis_u;
  std::vector<float3> edge_basis_v;
  std::vector<float3> vertex_origins;
};

struct StructuredSampleBuildReport {
  std::size_t face_samples = 0;
  std::size_t edge_samples = 0;
  std::size_t vertex_samples = 0;
  std::size_t effective_rays = 0;
  int edge_direction_count = 0;
  int vertex_direction_count = 0;
  double edge_unique_ms = 0.0;
  double reserve_ms = 0.0;
  double face_emit_ms = 0.0;
  double edge_emit_ms = 0.0;
  double vertex_emit_ms = 0.0;
  bool skipped_edge_vertex = false;
};

struct DeviceAllocation {
  void* ptr = nullptr;

  DeviceAllocation() = default;
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;

  DeviceAllocation(DeviceAllocation&& other) noexcept : ptr(other.ptr) {
    other.ptr = nullptr;
  }

  DeviceAllocation& operator=(DeviceAllocation&& other) noexcept {
    if (this != &other) {
      if (ptr != nullptr) {
        cudaFree(ptr);
      }
      ptr = other.ptr;
      other.ptr = nullptr;
    }
    return *this;
  }

  ~DeviceAllocation() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }

  template <typename T>
  T* as(std::size_t offset_bytes = 0) const {
    return reinterpret_cast<T*>(static_cast<char*>(ptr) + offset_bytes);
  }
};

inline void check_cuda(cudaError_t error, const char* message) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(error));
  }
}

inline bool env_flag_enabled(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return false;
  }
  const std::string flag(value);
  return flag != "0" && flag != "false" && flag != "False" && flag != "FALSE";
}

inline bool cuda_report_enabled() {
  // Enable detailed timing report via environment variable.
  // Usage: set MESH2TSDF_CUDA_REPORT=1
  return env_flag_enabled("MESH2TSDF_CUDA_REPORT");
}

inline bool cuda_skip_edge_vertex_enabled() {
  // Aggressive speed mode: skip edge/vertex passes (face-only).
  // Reduces host preprocessing but may degrade quality at thin edges and sharp corners.
  return env_flag_enabled("MESH2TSDF_CUDA_SKIP_EDGE_VERTEX");
}

inline bool cuda_fast_mode_enabled() {
  // Structured fast mode:
  // - Keeps face/edge/vertex sample points
  // - Does not expand all directions per-point on CPU
  // - Edge directions use a fixed ring orthogonal to the tangent
  // - Vertex directions use GPU-generated spherical direction sets
  return env_flag_enabled("MESH2TSDF_CUDA_FAST_MODE");
}

inline double bytes_to_mib(std::size_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

inline double elapsed_ms(std::chrono::steady_clock::time_point start,
                         std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

struct MemorySnapshot {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
};

inline MemorySnapshot query_device_memory() {
  MemorySnapshot snapshot;
  check_cuda(cudaMemGetInfo(&snapshot.free_bytes, &snapshot.total_bytes), "cudaMemGetInfo");
  return snapshot;
}

struct DeviceEventTimer {
  bool enabled = false;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;

  explicit DeviceEventTimer(bool enabled_in) : enabled(enabled_in) {
    if (!enabled) {
      return;
    }
    check_cuda(cudaEventCreate(&start), "cudaEventCreate start");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate stop");
  }

  DeviceEventTimer(const DeviceEventTimer&) = delete;
  DeviceEventTimer& operator=(const DeviceEventTimer&) = delete;

  ~DeviceEventTimer() {
    if (start != nullptr) {
      cudaEventDestroy(start);
    }
    if (stop != nullptr) {
      cudaEventDestroy(stop);
    }
  }

  void record_start() {
    if (enabled) {
      check_cuda(cudaEventRecord(start), "cudaEventRecord start");
    }
  }

  void record_stop() {
    if (enabled) {
      check_cuda(cudaEventRecord(stop), "cudaEventRecord stop");
    }
  }

  float elapsed_milliseconds() {
    if (!enabled) {
      return 0.0f;
    }
    check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize stop");
    float value = 0.0f;
    check_cuda(cudaEventElapsedTime(&value, start, stop), "cudaEventElapsedTime");
    return value;
  }
};

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
  const std::size_t mask = alignment - 1;
  return (value + mask) & ~mask;
}

inline void validate_mesh(const std::vector<Vec3d>& vertices,
                          const std::vector<Vec3i>& faces,
                          int size,
                          double truncation) {
  if (size <= 0) {
    throw std::runtime_error("size must be positive");
  }
  if (truncation <= 0.0) {
    throw std::runtime_error("truncation must be positive");
  }
  for (const Vec3d& vertex : vertices) {
    if (vertex[0] < kWorldMin - kEps || vertex[0] > kWorldMax + kEps ||
        vertex[1] < kWorldMin - kEps || vertex[1] > kWorldMax + kEps ||
        vertex[2] < kWorldMin - kEps || vertex[2] > kWorldMax + kEps) {
      throw std::runtime_error("vertices must already be normalized into [-1, 1]");
    }
  }
  for (const Vec3i& face : faces) {
    if (face[0] < 0 || face[1] < 0 || face[2] < 0 ||
        face[0] >= static_cast<int>(vertices.size()) ||
        face[1] >= static_cast<int>(vertices.size()) ||
        face[2] >= static_cast<int>(vertices.size())) {
      throw std::runtime_error("faces contain invalid vertex indices");
    }
  }
}

inline void validate_tuning_params(const TsdfTuningParams& params) {
  if (params.sample_spacing_factor <= 0.0) {
    throw std::runtime_error("sample_spacing_factor must be positive");
  }
  if (params.step_size_factor <= 0.0) {
    throw std::runtime_error("step_size_factor must be positive");
  }
  if (params.direction_ratio_small <= 0.0 ||
      params.direction_ratio_medium < params.direction_ratio_small) {
    throw std::runtime_error("direction_ratio thresholds must be positive and ordered");
  }
  if (params.direction_budget_small <= 0 ||
      params.direction_budget_medium <= 0 ||
      params.direction_budget_large <= 0) {
    throw std::runtime_error("direction budgets must be positive");
  }
  if (params.edge_interp_count < 0 || params.vertex_pair_interp_count < 0) {
    throw std::runtime_error("interpolation counts must be non-negative");
  }
}

inline Vec3d safe_normalized(const Vec3d& value) {
  const double magnitude = mag(value);
  if (magnitude < kEps) {
    return Vec3d(0.0, 0.0, 0.0);
  }
  return value / magnitude;
}

inline bool is_nonzero(const Vec3d& value) {
  return mag2(value) > kEps * kEps;
}

inline int direction_budget(double truncation,
                            double voxel_size,
                            const TsdfTuningParams& params) {
  const double ratio = truncation / std::max(voxel_size, kEps);
  if (ratio <= params.direction_ratio_small) {
    return params.direction_budget_small;
  }
  if (ratio <= params.direction_ratio_medium) {
    return params.direction_budget_medium;
  }
  return params.direction_budget_large;
}

inline void deduplicate_directions(std::vector<Vec3d>& directions) {
  std::vector<Vec3d> unique;
  unique.reserve(directions.size());
  for (const Vec3d& direction : directions) {
    const Vec3d normalized = safe_normalized(direction);
    if (!is_nonzero(normalized)) {
      continue;
    }
    bool keep = true;
    for (const Vec3d& existing : unique) {
      if (std::fabs(dot(normalized, existing)) >= kCosineThreshold) {
        keep = false;
        break;
      }
    }
    if (keep) {
      unique.push_back(normalized);
    }
  }
  directions.swap(unique);
}

inline void trim_direction_budget(std::vector<Vec3d>& directions, int budget) {
  deduplicate_directions(directions);
  if (budget > 0 && static_cast<int>(directions.size()) > budget) {
    directions.resize(static_cast<std::size_t>(budget));
  }
}

inline int triangle_sample_subdivisions(const Vec3d& v0,
                                        const Vec3d& v1,
                                        const Vec3d& v2,
                                        double spacing) {
  const double max_edge = std::max(dist(v0, v1), std::max(dist(v1, v2), dist(v2, v0)));
  return std::max(1, static_cast<int>(std::ceil(max_edge / std::max(spacing, kEps))));
}

inline std::size_t triangle_sample_count(const Vec3d& v0,
                                         const Vec3d& v1,
                                         const Vec3d& v2,
                                         double spacing) {
  const int subdivisions = triangle_sample_subdivisions(v0, v1, v2, spacing);
  const int interior = (subdivisions - 1) * (subdivisions - 2) / 2;
  return interior > 0 ? static_cast<std::size_t>(interior) : 1u;
}

template <typename Fn>
inline void for_each_triangle_sample(const Vec3d& v0,
                                     const Vec3d& v1,
                                     const Vec3d& v2,
                                     double spacing,
                                     Fn&& fn) {
  const int subdivisions = triangle_sample_subdivisions(v0, v1, v2, spacing);
  bool emitted = false;
  for (int i = 1; i < subdivisions; ++i) {
    for (int j = 1; j < subdivisions - i; ++j) {
      const int k = subdivisions - i - j;
      const double inv = 1.0 / static_cast<double>(subdivisions);
      fn(inv * (static_cast<double>(i) * v0 + static_cast<double>(j) * v1 +
                static_cast<double>(k) * v2));
      emitted = true;
    }
  }
  if (!emitted) {
    fn((v0 + v1 + v2) / 3.0);
  }
}

inline int edge_sample_subdivisions(const Vec3d& v0,
                                    const Vec3d& v1,
                                    double spacing) {
  const double length = dist(v0, v1);
  if (length < kEps) {
    return 1;
  }
  return std::max(1, static_cast<int>(std::ceil(length / std::max(spacing, kEps))));
}

inline std::size_t edge_sample_count(const Vec3d& v0,
                                     const Vec3d& v1,
                                     double spacing) {
  const int subdivisions = edge_sample_subdivisions(v0, v1, spacing);
  const int interior = subdivisions - 1;
  return interior > 0 ? static_cast<std::size_t>(interior) : 1u;
}

template <typename Fn>
inline void for_each_edge_sample(const Vec3d& v0,
                                 const Vec3d& v1,
                                 double spacing,
                                 Fn&& fn) {
  const double length = dist(v0, v1);
  if (length < kEps) {
    fn(v0);
    return;
  }

  const int subdivisions = edge_sample_subdivisions(v0, v1, spacing);
  bool emitted = false;
  for (int i = 1; i < subdivisions; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(subdivisions);
    fn((1.0 - t) * v0 + t * v1);
    emitted = true;
  }
  if (!emitted) {
    fn((v0 + v1) / 2.0);
  }
}

inline std::vector<EdgeRef> build_sorted_edge_refs(const std::vector<Vec3i>& faces) {
  std::vector<EdgeRef> edge_refs;
  edge_refs.reserve(faces.size() * 3);
  for (int face_id = 0; face_id < static_cast<int>(faces.size()); ++face_id) {
    const Vec3i& face = faces[face_id];
    for (int local_id = 0; local_id < 3; ++local_id) {
      const int a = face[local_id];
      const int b = face[(local_id + 1) % 3];
      const std::pair<int, int> edge = std::minmax(a, b);
      edge_refs.push_back(EdgeRef{edge.first, edge.second, face_id});
    }
  }
  std::sort(edge_refs.begin(), edge_refs.end(), [](const EdgeRef& lhs, const EdgeRef& rhs) {
    if (lhs.a != rhs.a) {
      return lhs.a < rhs.a;
    }
    if (lhs.b != rhs.b) {
      return lhs.b < rhs.b;
    }
    return lhs.face_id < rhs.face_id;
  });
  return edge_refs;
}

inline FlatAdjacency build_vertex_to_faces_flat(std::size_t num_vertices,
                                                const std::vector<Vec3i>& faces) {
  FlatAdjacency adjacency;
  adjacency.offsets.assign(num_vertices + 1, 0);
  for (int face_id = 0; face_id < static_cast<int>(faces.size()); ++face_id) {
    const Vec3i& face = faces[face_id];
    ++adjacency.offsets[static_cast<std::size_t>(face[0]) + 1];
    ++adjacency.offsets[static_cast<std::size_t>(face[1]) + 1];
    ++adjacency.offsets[static_cast<std::size_t>(face[2]) + 1];
  }
  for (std::size_t i = 1; i < adjacency.offsets.size(); ++i) {
    adjacency.offsets[i] += adjacency.offsets[i - 1];
  }
  adjacency.face_ids.resize(adjacency.offsets.back());
  std::vector<int> cursor = adjacency.offsets;
  for (int face_id = 0; face_id < static_cast<int>(faces.size()); ++face_id) {
    const Vec3i& face = faces[face_id];
    adjacency.face_ids[static_cast<std::size_t>(cursor[face[0]]++)] = face_id;
    adjacency.face_ids[static_cast<std::size_t>(cursor[face[1]]++)] = face_id;
    adjacency.face_ids[static_cast<std::size_t>(cursor[face[2]]++)] = face_id;
  }
  return adjacency;
}

inline void edge_directions_from_refs(const std::vector<EdgeRef>& edge_refs,
                                      std::size_t begin,
                                      std::size_t end,
                                      const std::vector<Vec3d>& vertices,
                                      const std::vector<Vec3d>& face_normals,
                                      int budget,
                                      const TsdfTuningParams& params,
                                      std::vector<Vec3d>& directions) {
  directions.clear();
  if (begin >= end) {
    return;
  }

  Vec3d normal_sum(0.0, 0.0, 0.0);
  for (std::size_t i = begin; i < end; ++i) {
    normal_sum += face_normals[edge_refs[i].face_id];
  }

  Vec3d bisector = safe_normalized(normal_sum);
  if (!is_nonzero(bisector)) {
    bisector = face_normals[edge_refs[begin].face_id];
  }
  if (is_nonzero(bisector)) {
    directions.push_back(bisector);
  }

  if (budget > 1) {
    const int limit = std::min<int>(budget - 1, static_cast<int>(end - begin));
    for (int i = 0; i < limit; ++i) {
      directions.push_back(face_normals[edge_refs[begin + static_cast<std::size_t>(i)].face_id]);
    }
  }

  if (params.edge_interp_count > 0 && (end - begin) >= 2) {
    const Vec3d n0 = face_normals[edge_refs[begin].face_id];
    const Vec3d n1 = face_normals[edge_refs[begin + 1].face_id];
    for (int interp_id = 1; interp_id <= params.edge_interp_count; ++interp_id) {
      const double t =
          static_cast<double>(interp_id) / static_cast<double>(params.edge_interp_count + 1);
      directions.push_back(safe_normalized((1.0 - t) * n0 + t * n1));
    }
  }

  if (budget > 3) {
    const Vec3d tangent =
        safe_normalized(vertices[edge_refs[begin].b] - vertices[edge_refs[begin].a]);
    const int limit = std::min<int>(2, static_cast<int>(end - begin));
    for (int i = 0; i < limit; ++i) {
      directions.push_back(
          safe_normalized(cross(tangent, face_normals[edge_refs[begin + static_cast<std::size_t>(i)].face_id])));
    }
  }

  trim_direction_budget(directions, budget);
}

inline void vertex_directions_from_flat_adjacency(const FlatAdjacency& adjacency,
                                                  int vertex_id,
                                                  const std::vector<Vec3d>& face_normals,
                                                  int budget,
                                                  const TsdfTuningParams& params,
                                                  std::vector<Vec3d>& directions) {
  directions.clear();
  const int start = adjacency.offsets[static_cast<std::size_t>(vertex_id)];
  const int end = adjacency.offsets[static_cast<std::size_t>(vertex_id) + 1];
  if (start >= end) {
    return;
  }

  Vec3d normal_sum(0.0, 0.0, 0.0);
  for (int i = start; i < end; ++i) {
    normal_sum += face_normals[adjacency.face_ids[static_cast<std::size_t>(i)]];
  }
  directions.push_back(safe_normalized(normal_sum));

  if (budget > 1) {
    const int limit = std::min(end - start, budget - 1);
    for (int i = 0; i < limit; ++i) {
      directions.push_back(face_normals[adjacency.face_ids[static_cast<std::size_t>(start + i)]]);
    }
  }

  if (params.vertex_pair_interp_count > 0 && (end - start) >= 2) {
    const int pair_limit = std::min(end - start - 1, params.vertex_pair_interp_count);
    for (int i = 0; i < pair_limit; ++i) {
      directions.push_back(
          safe_normalized(face_normals[adjacency.face_ids[static_cast<std::size_t>(start + i)]] +
                          face_normals[adjacency.face_ids[static_cast<std::size_t>(start + i + 1)]]));
    }
  }

  trim_direction_budget(directions, budget);
}

inline float3 to_float3(const Vec3d& value) {
  // Convert from double (used on CPU side) to float3 for CUDA hot path.
  // Consumer GPUs have much higher float throughput than double.
  // The exact GT path retains double for high-precision reference.
  return make_float3(static_cast<float>(value[0]),
                     static_cast<float>(value[1]),
                     static_cast<float>(value[2]));
}

inline void orthonormal_basis_from_tangent(const Vec3d& tangent,
                                           Vec3d& basis_u,
                                           Vec3d& basis_v) {
  Vec3d reference =
      (std::fabs(tangent[0]) < 0.9) ? Vec3d(1.0, 0.0, 0.0) : Vec3d(0.0, 1.0, 0.0);
  basis_u = safe_normalized(cross(tangent, reference));
  if (!is_nonzero(basis_u)) {
    reference = Vec3d(0.0, 0.0, 1.0);
    basis_u = safe_normalized(cross(tangent, reference));
  }
  basis_v = safe_normalized(cross(tangent, basis_u));
}

inline StructuredSampleBuffer build_structured_samples(
    const std::vector<Vec3d>& vertices,
    const std::vector<Vec3i>& faces,
    const std::vector<Vec3d>& face_normals,
    const GridSpec& grid,
    const TsdfTuningParams& params,
    StructuredSampleBuildReport* report = nullptr) {
  StructuredSampleBuffer samples;
  StructuredSampleBuildReport local_report;
  local_report.skipped_edge_vertex = cuda_skip_edge_vertex_enabled();

  const int direction_count = std::max(1, direction_budget(grid.truncation, grid.dx, params));
  local_report.edge_direction_count = direction_count;
  local_report.vertex_direction_count = direction_count;

  std::vector<EdgeRef> edge_refs;
  const auto edge_unique_start = std::chrono::steady_clock::now();
  if (!local_report.skipped_edge_vertex) {
    edge_refs = build_sorted_edge_refs(faces);
  }
  const auto edge_unique_end = std::chrono::steady_clock::now();
  local_report.edge_unique_ms = elapsed_ms(edge_unique_start, edge_unique_end);

  const auto reserve_start = std::chrono::steady_clock::now();
  std::size_t face_samples = 0;
  std::size_t edge_samples = 0;
  for (const Vec3i& face : faces) {
    face_samples += triangle_sample_count(
        vertices[face[0]], vertices[face[1]], vertices[face[2]], grid.sample_spacing);
  }
  if (!local_report.skipped_edge_vertex) {
    std::size_t edge_begin = 0;
    while (edge_begin < edge_refs.size()) {
      std::size_t edge_end = edge_begin + 1;
      while (edge_end < edge_refs.size() &&
             edge_refs[edge_end].a == edge_refs[edge_begin].a &&
             edge_refs[edge_end].b == edge_refs[edge_begin].b) {
        ++edge_end;
      }
      edge_samples += edge_sample_count(vertices[edge_refs[edge_begin].a],
                                        vertices[edge_refs[edge_begin].b],
                                        grid.sample_spacing);
      edge_begin = edge_end;
    }
  }
  const std::size_t vertex_samples = local_report.skipped_edge_vertex ? 0u : vertices.size();

  samples.face_origins.reserve(face_samples);
  samples.face_normals.reserve(face_samples);
  samples.edge_origins.reserve(edge_samples);
  samples.edge_basis_u.reserve(edge_samples);
  samples.edge_basis_v.reserve(edge_samples);
  samples.vertex_origins.reserve(vertex_samples);
  const auto reserve_end = std::chrono::steady_clock::now();
  local_report.reserve_ms = elapsed_ms(reserve_start, reserve_end);

  const auto face_emit_start = std::chrono::steady_clock::now();
  for (int face_id = 0; face_id < static_cast<int>(faces.size()); ++face_id) {
    const Vec3i& face = faces[face_id];
    const Vec3d normal = face_normals[face_id];
    if (!is_nonzero(normal)) {
      continue;
    }
    const float3 normal_f = to_float3(normal);
    for_each_triangle_sample(
        vertices[face[0]], vertices[face[1]], vertices[face[2]], grid.sample_spacing,
        [&](const Vec3d& sample) {
          samples.face_origins.push_back(to_float3(sample));
          samples.face_normals.push_back(normal_f);
          ++local_report.face_samples;
        });
  }
  const auto face_emit_end = std::chrono::steady_clock::now();
  local_report.face_emit_ms = elapsed_ms(face_emit_start, face_emit_end);

  if (!local_report.skipped_edge_vertex) {
    const auto edge_emit_start = std::chrono::steady_clock::now();
    std::size_t edge_begin = 0;
    while (edge_begin < edge_refs.size()) {
      std::size_t edge_end = edge_begin + 1;
      while (edge_end < edge_refs.size() &&
             edge_refs[edge_end].a == edge_refs[edge_begin].a &&
             edge_refs[edge_end].b == edge_refs[edge_begin].b) {
        ++edge_end;
      }

      const Vec3d tangent = safe_normalized(
          vertices[edge_refs[edge_begin].b] - vertices[edge_refs[edge_begin].a]);
      if (is_nonzero(tangent)) {
        Vec3d basis_u;
        Vec3d basis_v;
        orthonormal_basis_from_tangent(tangent, basis_u, basis_v);
        if (is_nonzero(basis_u) && is_nonzero(basis_v)) {
          const float3 basis_u_f = to_float3(basis_u);
          const float3 basis_v_f = to_float3(basis_v);
          for_each_edge_sample(vertices[edge_refs[edge_begin].a],
                               vertices[edge_refs[edge_begin].b],
                               grid.sample_spacing,
                               [&](const Vec3d& sample) {
                                 samples.edge_origins.push_back(to_float3(sample));
                                 samples.edge_basis_u.push_back(basis_u_f);
                                 samples.edge_basis_v.push_back(basis_v_f);
                                 ++local_report.edge_samples;
                               });
        }
      }
      edge_begin = edge_end;
    }
    const auto edge_emit_end = std::chrono::steady_clock::now();
    local_report.edge_emit_ms = elapsed_ms(edge_emit_start, edge_emit_end);

    const auto vertex_emit_start = std::chrono::steady_clock::now();
    for (const Vec3d& vertex : vertices) {
      samples.vertex_origins.push_back(to_float3(vertex));
      ++local_report.vertex_samples;
    }
    const auto vertex_emit_end = std::chrono::steady_clock::now();
    local_report.vertex_emit_ms = elapsed_ms(vertex_emit_start, vertex_emit_end);
  }

  local_report.effective_rays = 2 * local_report.face_samples +
                                static_cast<std::size_t>(direction_count) *
                                    (local_report.edge_samples + local_report.vertex_samples);

  if (report != nullptr) {
    *report = local_report;
  }
  return samples;
}

inline FlatRayBuffer build_flat_rays(const std::vector<Vec3d>& vertices,
                                     const std::vector<Vec3i>& faces,
                                     const std::vector<Vec3d>& face_normals,
                                     const GridSpec& grid,
                                     const TsdfTuningParams& params,
                                     FlatRayBuildReport* report = nullptr) {
  // Flatten complex geometry into a flat ray array for GPU parallel processing.
  // Output: origins[n] = ray start, directions[n] = ray direction.
  // The GPU does not need to know whether a ray came from a face, edge, or vertex.
  FlatRayBuffer rays;
  FlatRayBuildReport local_report;
  local_report.skipped_edge_vertex = cuda_skip_edge_vertex_enabled();
  const int budget = direction_budget(grid.truncation, grid.dx, params);

  std::vector<EdgeRef> edge_refs;
  FlatAdjacency vertex_to_faces;
  const auto adjacency_start = std::chrono::steady_clock::now();
  if (!local_report.skipped_edge_vertex) {
    edge_refs = build_sorted_edge_refs(faces);
    vertex_to_faces = build_vertex_to_faces_flat(vertices.size(), faces);
  }
  const auto adjacency_end = std::chrono::steady_clock::now();
  local_report.adjacency_ms = elapsed_ms(adjacency_start, adjacency_end);

  const auto reserve_start = std::chrono::steady_clock::now();
  std::size_t reserved_rays = 0;
  for (const Vec3i& face : faces) {
    reserved_rays += 2 * triangle_sample_count(
        vertices[face[0]], vertices[face[1]], vertices[face[2]], grid.sample_spacing);
  }
  if (!local_report.skipped_edge_vertex) {
    std::size_t edge_begin = 0;
    while (edge_begin < edge_refs.size()) {
      std::size_t edge_end = edge_begin + 1;
      while (edge_end < edge_refs.size() &&
             edge_refs[edge_end].a == edge_refs[edge_begin].a &&
             edge_refs[edge_end].b == edge_refs[edge_begin].b) {
        ++edge_end;
      }
      const int face_count = static_cast<int>(edge_end - edge_begin);
      const int dir_upper = std::min(
          budget,
          1 + std::max(0, std::min(budget - 1, face_count)) + params.edge_interp_count +
              std::min(2, face_count));
      reserved_rays += 2 * edge_sample_count(vertices[edge_refs[edge_begin].a],
                                             vertices[edge_refs[edge_begin].b],
                                             grid.sample_spacing) *
                       static_cast<std::size_t>(std::max(dir_upper, 0));
      edge_begin = edge_end;
    }
    for (int vertex_id = 0; vertex_id < static_cast<int>(vertices.size()); ++vertex_id) {
      const int face_count = vertex_to_faces.offsets[static_cast<std::size_t>(vertex_id) + 1] -
                             vertex_to_faces.offsets[static_cast<std::size_t>(vertex_id)];
      if (face_count <= 0) {
        continue;
      }
      const int dir_upper = std::min(
          budget,
          1 + std::max(0, std::min(budget - 1, face_count)) +
              std::min(params.vertex_pair_interp_count, std::max(0, face_count - 1)));
      reserved_rays += 2 * static_cast<std::size_t>(std::max(dir_upper, 0));
    }
  }
  rays.origins.reserve(reserved_rays);
  rays.directions.reserve(reserved_rays);
  local_report.reserved_rays = reserved_rays;
  const auto reserve_end = std::chrono::steady_clock::now();
  local_report.reserve_ms = elapsed_ms(reserve_start, reserve_end);

  auto append_bidirectional_ray = [&rays](const Vec3d& origin, const Vec3d& direction) {
    const Vec3d normalized = safe_normalized(direction);
    if (!is_nonzero(normalized)) {
      return;
    }
    rays.origins.push_back(to_float3(origin));
    rays.directions.push_back(to_float3(normalized));
    rays.origins.push_back(to_float3(origin));
    rays.directions.push_back(to_float3(-normalized));
  };

  const auto face_emit_start = std::chrono::steady_clock::now();
  for (int face_id = 0; face_id < static_cast<int>(faces.size()); ++face_id) {
    const Vec3i& face = faces[face_id];
    const Vec3d normal = face_normals[face_id];
    if (!is_nonzero(normal)) {
      continue;
    }
    for_each_triangle_sample(
        vertices[face[0]], vertices[face[1]], vertices[face[2]], grid.sample_spacing,
        [&](const Vec3d& sample) {
          append_bidirectional_ray(sample, normal);
          local_report.face_rays += 2;
        });
  }
  const auto face_emit_end = std::chrono::steady_clock::now();
  local_report.face_emit_ms = elapsed_ms(face_emit_start, face_emit_end);

  if (!local_report.skipped_edge_vertex) {
    std::vector<Vec3d> direction_scratch;
    direction_scratch.reserve(static_cast<std::size_t>(
        std::max(8, 1 + budget + params.edge_interp_count + params.vertex_pair_interp_count)));

    const auto edge_emit_start = std::chrono::steady_clock::now();
    std::size_t edge_begin = 0;
    while (edge_begin < edge_refs.size()) {
      std::size_t edge_end = edge_begin + 1;
      while (edge_end < edge_refs.size() &&
             edge_refs[edge_end].a == edge_refs[edge_begin].a &&
             edge_refs[edge_end].b == edge_refs[edge_begin].b) {
        ++edge_end;
      }

      edge_directions_from_refs(
          edge_refs, edge_begin, edge_end, vertices, face_normals, budget, params, direction_scratch);
      if (!direction_scratch.empty()) {
        const int edge_a = edge_refs[edge_begin].a;
        const int edge_b = edge_refs[edge_begin].b;
        for_each_edge_sample(vertices[edge_a], vertices[edge_b], grid.sample_spacing,
                             [&](const Vec3d& sample) {
                               for (const Vec3d& direction : direction_scratch) {
                                 append_bidirectional_ray(sample, direction);
                                 local_report.edge_rays += 2;
                               }
                             });
      }
      edge_begin = edge_end;
    }
    const auto edge_emit_end = std::chrono::steady_clock::now();
    local_report.edge_emit_ms = elapsed_ms(edge_emit_start, edge_emit_end);

    const auto vertex_emit_start = std::chrono::steady_clock::now();
    for (int vertex_id = 0; vertex_id < static_cast<int>(vertices.size()); ++vertex_id) {
      vertex_directions_from_flat_adjacency(
          vertex_to_faces, vertex_id, face_normals, budget, params, direction_scratch);
      for (const Vec3d& direction : direction_scratch) {
        append_bidirectional_ray(vertices[vertex_id], direction);
        local_report.vertex_rays += 2;
      }
    }
    const auto vertex_emit_end = std::chrono::steady_clock::now();
    local_report.vertex_emit_ms = elapsed_ms(vertex_emit_start, vertex_emit_end);
  }

  if (report != nullptr) {
    *report = local_report;
  }
  return rays;
}

// Device kernels

__host__ __device__ inline float3 operator+(const float3& a, const float3& b) {
  return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__host__ __device__ inline float3 operator-(const float3& a, const float3& b) {
  return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__host__ __device__ inline float3 operator*(const float3& v, float s) {
  return make_float3(v.x * s, v.y * s, v.z * s);
}

__host__ __device__ inline float3 operator*(float s, const float3& v) {
  return v * s;
}

__device__ inline int flatten(int i, int j, int k, int size) {
  return i + size * (j + size * k);
}

// Map continuous coordinate to nearest voxel center index.
// __float2int_rn = round-to-nearest (standard CUDA coord-to-index instruction).
__device__ inline bool world_to_grid_index(const float3& point,
                                           int size,
                                           float center_origin,
                                           float dx,
                                           int& i,
                                           int& j,
                                           int& k) {
  i = __float2int_rn((point.x - center_origin) / dx);
  j = __float2int_rn((point.y - center_origin) / dx);
  k = __float2int_rn((point.z - center_origin) / dx);
  return i >= 0 && i < size && j >= 0 && j < size && k >= 0 && k < size;
}

__device__ inline float atomic_min_float(float* address, float value) {
  int* address_as_i = reinterpret_cast<int*>(address);
  int old = *address_as_i;
  while (value < __int_as_float(old)) {
    const int assumed = old;
    old = atomicCAS(address_as_i, assumed, __float_as_int(value));
    if (old == assumed) {
      break;
    }
  }
  return __int_as_float(old);
}

__device__ inline unsigned int fast_hash_u32(unsigned int x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__device__ inline float hash_unit_float(unsigned int x) {
  return static_cast<float>(fast_hash_u32(x) & 0x00ffffffu) / 16777216.0f;
}

__device__ inline float3 fibonacci_direction(int sample_id, int dir_id, int dir_count) {
  const float inv = 1.0f / static_cast<float>(dir_count);
  const float z = 1.0f - 2.0f * (static_cast<float>(dir_id) + 0.5f) * inv;
  const float radius = sqrtf(fmaxf(0.0f, 1.0f - z * z));
  const float golden_angle = kPiF * (3.0f - sqrtf(5.0f));
  const float phase = 2.0f * kPiF * hash_unit_float(static_cast<unsigned int>(sample_id) + 0x9e3779b9u);
  const float phi = static_cast<float>(dir_id) * golden_angle + phase;
  float sine = 0.0f;
  float cosine = 0.0f;
  sincosf(phi, &sine, &cosine);
  return make_float3(radius * cosine, radius * sine, z);
}

__global__ void fill_float_kernel(float* data, int count, float value) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < count) {
    data[tid] = value;
  }
}

// Core UDF kernel: one thread per ray, uniform execution flow across threads.
__global__ void propagate_rays_kernel(const float3* ray_origins,
                                      const float3* ray_directions,
                                      int num_rays,
                                      float* udf,
                                      int size,
                                      float center_origin,
                                      float dx,
                                      float step_size,
                                      float truncation,
                                      int num_steps) {
  // One thread per ray: classic CUDA data-parallel pattern.
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_rays) {
    return;
  }

  const float3 origin = ray_origins[tid];
  const float3 direction = ray_directions[tid];

  int i = -1;
  int j = -1;
  int k = -1;
  if (world_to_grid_index(origin, size, center_origin, dx, i, j, k)) {
    atomic_min_float(&udf[flatten(i, j, k, size)], 0.0f);
  }

  // Walk along ray direction step by step.
  for (int step = 1; step <= num_steps; ++step) {
    const float distance = fminf(static_cast<float>(step) * step_size, truncation);
    const float3 point = origin + distance * direction;
    if (!world_to_grid_index(point, size, center_origin, dx, i, j, k)) {
      continue;
    }
    atomic_min_float(&udf[flatten(i, j, k, size)], distance);
  }
}

__global__ void propagate_face_samples_kernel(const float3* sample_origins,
                                              const float3* sample_normals,
                                              int num_samples,
                                              float* udf,
                                              int size,
                                              float center_origin,
                                              float dx,
                                              float step_size,
                                              float truncation,
                                              int num_steps) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_samples) {
    return;
  }

  const float3 origin = sample_origins[tid];
  const float3 normal = sample_normals[tid];

  int i = -1;
  int j = -1;
  int k = -1;
  if (world_to_grid_index(origin, size, center_origin, dx, i, j, k)) {
    atomic_min_float(&udf[flatten(i, j, k, size)], 0.0f);
  }

  for (int sign_id = 0; sign_id < 2; ++sign_id) {
    const float sign = sign_id == 0 ? -1.0f : 1.0f;
    const float3 direction = sign * normal;
    for (int step = 1; step <= num_steps; ++step) {
      const float distance = fminf(static_cast<float>(step) * step_size, truncation);
      const float3 point = origin + distance * direction;
      if (!world_to_grid_index(point, size, center_origin, dx, i, j, k)) {
        continue;
      }
      atomic_min_float(&udf[flatten(i, j, k, size)], distance);
    }
  }
}

__global__ void propagate_edge_ring_kernel(const float3* sample_origins,
                                           const float3* basis_u,
                                           const float3* basis_v,
                                           int num_samples,
                                           int direction_count,
                                           float* udf,
                                           int size,
                                           float center_origin,
                                           float dx,
                                           float step_size,
                                           float truncation,
                                           int num_steps) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_samples) {
    return;
  }

  const float3 origin = sample_origins[tid];
  const float3 u = basis_u[tid];
  const float3 v = basis_v[tid];

  int i = -1;
  int j = -1;
  int k = -1;
  if (world_to_grid_index(origin, size, center_origin, dx, i, j, k)) {
    atomic_min_float(&udf[flatten(i, j, k, size)], 0.0f);
  }

  const float phase = 2.0f * kPiF * hash_unit_float(static_cast<unsigned int>(tid));
  for (int dir_id = 0; dir_id < direction_count; ++dir_id) {
    const float theta = phase + (2.0f * kPiF * static_cast<float>(dir_id)) /
                                    static_cast<float>(direction_count);
    float sine = 0.0f;
    float cosine = 0.0f;
    sincosf(theta, &sine, &cosine);
    const float3 direction = cosine * u + sine * v;
    for (int step = 1; step <= num_steps; ++step) {
      const float distance = fminf(static_cast<float>(step) * step_size, truncation);
      const float3 point = origin + distance * direction;
      if (!world_to_grid_index(point, size, center_origin, dx, i, j, k)) {
        continue;
      }
      atomic_min_float(&udf[flatten(i, j, k, size)], distance);
    }
  }
}

__global__ void propagate_vertex_sphere_kernel(const float3* sample_origins,
                                               int num_samples,
                                               int direction_count,
                                               float* udf,
                                               int size,
                                               float center_origin,
                                               float dx,
                                               float step_size,
                                               float truncation,
                                               int num_steps) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= num_samples) {
    return;
  }

  const float3 origin = sample_origins[tid];

  int i = -1;
  int j = -1;
  int k = -1;
  if (world_to_grid_index(origin, size, center_origin, dx, i, j, k)) {
    atomic_min_float(&udf[flatten(i, j, k, size)], 0.0f);
  }

  for (int dir_id = 0; dir_id < direction_count; ++dir_id) {
    const float3 direction = fibonacci_direction(tid, dir_id, direction_count);
    for (int step = 1; step <= num_steps; ++step) {
      const float distance = fminf(static_cast<float>(step) * step_size, truncation);
      const float3 point = origin + distance * direction;
      if (!world_to_grid_index(point, size, center_origin, dx, i, j, k)) {
        continue;
      }
      atomic_min_float(&udf[flatten(i, j, k, size)], distance);
    }
  }
}

__device__ inline int clamp_bound_index(int idx, int size) {
  return max(0, min(size, idx));
}

__device__ inline int lower_bound_center_axis(float value,
                                              float center_origin,
                                              float dx,
                                              int size) {
  return clamp_bound_index(static_cast<int>(ceilf((value - center_origin) / dx)), size);
}

__device__ inline int upper_bound_center_axis(float value,
                                              float center_origin,
                                              float dx,
                                              int size) {
  return clamp_bound_index(static_cast<int>(floorf((value - center_origin) / dx)) + 1, size);
}

__device__ inline int orientation(float x1, float y1, float x2, float y2, float& area) {
  area = y1 * x2 - x1 * y2;
  if (area > 0.0f) return 1;
  if (area < 0.0f) return -1;
  if (y2 > y1) return 1;
  if (y2 < y1) return -1;
  if (x1 > x2) return 1;
  if (x1 < x2) return -1;
  return 0;
}

__device__ inline bool point_in_triangle_2d(float x0,
                                            float y0,
                                            float x1,
                                            float y1,
                                            float x2,
                                            float y2,
                                            float x3,
                                            float y3,
                                            float& a,
                                            float& b,
                                            float& c) {
  x1 -= x0;
  x2 -= x0;
  x3 -= x0;
  y1 -= y0;
  y2 -= y0;
  y3 -= y0;

  const int sign_a = orientation(x2, y2, x3, y3, a);
  if (sign_a == 0) return false;
  const int sign_b = orientation(x3, y3, x1, y1, b);
  if (sign_b != sign_a) return false;
  const int sign_c = orientation(x1, y1, x2, y2, c);
  if (sign_c != sign_a) return false;

  const float sum = a + b + c;
  if (fabsf(sum) < kEpsF) return false;
  a /= sum;
  b /= sum;
  c /= sum;
  return true;
}

__global__ void accumulate_intersections_kernel(const float3* tri_p,
                                                const float3* tri_q,
                                                const float3* tri_r,
                                                int num_faces,
                                                int* intersection_count,
                                                int size,
                                                float center_origin,
                                                float dx) {
  const int face_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (face_id >= num_faces) {
    return;
  }

  const float3 p = tri_p[face_id];
  const float3 q = tri_q[face_id];
  const float3 r = tri_r[face_id];

  const int j0 = lower_bound_center_axis(fminf(p.y, fminf(q.y, r.y)), center_origin, dx, size);
  const int j1 = upper_bound_center_axis(fmaxf(p.y, fmaxf(q.y, r.y)), center_origin, dx, size);
  const int k0 = lower_bound_center_axis(fminf(p.z, fminf(q.z, r.z)), center_origin, dx, size);
  const int k1 = upper_bound_center_axis(fmaxf(p.z, fmaxf(q.z, r.z)), center_origin, dx, size);
  if (j0 >= j1 || k0 >= k1) {
    return;
  }

  for (int j = j0; j < j1; ++j) {
    const float y = center_origin + static_cast<float>(j) * dx;
    for (int k = k0; k < k1; ++k) {
      const float z = center_origin + static_cast<float>(k) * dx;
      float a = 0.0f;
      float b = 0.0f;
      float c = 0.0f;
      if (!point_in_triangle_2d(y, z, p.y, p.z, q.y, q.z, r.y, r.z, a, b, c)) {
        continue;
      }

      const float x_hit = a * p.x + b * q.x + c * r.x;
      const int hit_i = upper_bound_center_axis(x_hit, center_origin, dx, size);
      if (hit_i < size) {
        atomicAdd(&intersection_count[flatten(hit_i, j, k, size)], 1);
      }
    }
  }
}

__global__ void prefix_parity_kernel(const int* intersection_count,
                                     float* sign_mask,
                                     int size) {
  const int yz = blockIdx.x * blockDim.x + threadIdx.x;
  if (yz >= size * size) {
    return;
  }

  const int j = yz % size;
  const int k = yz / size;
  int total_count = 0;
  for (int i = 0; i < size; ++i) {
    total_count += intersection_count[flatten(i, j, k, size)];
    sign_mask[flatten(i, j, k, size)] = (total_count % 2 == 1) ? -1.0f : 1.0f;
  }
}

struct ExactCudaVec3 {
  double x;
  double y;
  double z;
};

__host__ __device__ inline ExactCudaVec3 make_exact_vec3(double x, double y, double z) {
  return ExactCudaVec3{x, y, z};
}

__host__ __device__ inline ExactCudaVec3 operator+(const ExactCudaVec3& a,
                                                   const ExactCudaVec3& b) {
  return make_exact_vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__host__ __device__ inline ExactCudaVec3 operator-(const ExactCudaVec3& a,
                                                   const ExactCudaVec3& b) {
  return make_exact_vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__host__ __device__ inline ExactCudaVec3 operator*(double s, const ExactCudaVec3& v) {
  return make_exact_vec3(s * v.x, s * v.y, s * v.z);
}

__host__ __device__ inline double dot_exact(const ExactCudaVec3& a, const ExactCudaVec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__host__ __device__ inline double length2_exact(const ExactCudaVec3& v) {
  return dot_exact(v, v);
}

__host__ __device__ inline double length_exact(const ExactCudaVec3& v) {
  return sqrt(length2_exact(v));
}

__host__ __device__ inline double point_segment_distance_exact(const ExactCudaVec3& x0,
                                                               const ExactCudaVec3& x1,
                                                               const ExactCudaVec3& x2) {
  const ExactCudaVec3 dx = x2 - x1;
  const double m2 = length2_exact(dx);
  if (m2 < kEps) {
    return length_exact(x0 - x1);
  }
  const double s12 = dot_exact(x2 - x0, dx) / m2;
  if (s12 < 0.0) {
    return length_exact(x0 - x2);
  }
  if (s12 > 1.0) {
    return length_exact(x0 - x1);
  }
  return length_exact(x0 - (s12 * x1 + (1.0 - s12) * x2));
}

__host__ __device__ inline double point_triangle_distance_exact(const ExactCudaVec3& x0,
                                                                const ExactCudaVec3& x1,
                                                                const ExactCudaVec3& x2,
                                                                const ExactCudaVec3& x3) {
  const ExactCudaVec3 x13 = x1 - x3;
  const ExactCudaVec3 x23 = x2 - x3;
  const ExactCudaVec3 x03 = x0 - x3;

  const double m13 = length2_exact(x13);
  const double m23 = length2_exact(x23);
  const double d = dot_exact(x13, x23);
  const double invdet = 1.0 / fmax(m13 * m23 - d * d, kEps);
  const double a = dot_exact(x13, x03);
  const double b = dot_exact(x23, x03);

  const double w23 = invdet * (m23 * a - d * b);
  const double w31 = invdet * (m13 * b - d * a);
  const double w12 = 1.0 - w23 - w31;

  if (w23 >= 0.0 && w31 >= 0.0 && w12 >= 0.0) {
    return length_exact(w23 * x1 + w31 * x2 + w12 * x3 - x0);
  }

  double distance = point_segment_distance_exact(x0, x1, x2);
  distance = fmin(distance, point_segment_distance_exact(x0, x2, x3));
  distance = fmin(distance, point_segment_distance_exact(x0, x3, x1));
  return distance;
}

__global__ void exact_udf_kernel(const ExactCudaVec3* tri_p,
                                 const ExactCudaVec3* tri_q,
                                 const ExactCudaVec3* tri_r,
                                 int num_faces,
                                 float* udf,
                                 int size,
                                 double center_origin,
                                 double dx) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_voxels = size * size * size;
  if (tid >= total_voxels) {
    return;
  }

  const int i = tid % size;
  const int j = (tid / size) % size;
  const int k = tid / (size * size);
  const ExactCudaVec3 point = make_exact_vec3(center_origin + static_cast<double>(i) * dx,
                                              center_origin + static_cast<double>(j) * dx,
                                              center_origin + static_cast<double>(k) * dx);

  double min_distance = 1e30;
  for (int face_id = 0; face_id < num_faces; ++face_id) {
    min_distance = fmin(min_distance,
                        point_triangle_distance_exact(point,
                                                      tri_p[face_id],
                                                      tri_q[face_id],
                                                      tri_r[face_id]));
  }
  udf[tid] = static_cast<float>(min_distance);
}

}  // namespace

std::vector<float> compute_udf_cuda(const std::vector<Vec3d>& vertices,
                                    const std::vector<Vec3i>& faces,
                                    double truncation,
                                    int size,
                                    const TsdfTuningParams& params) {
  const bool report_enabled = cuda_report_enabled();
  const bool fast_mode = cuda_fast_mode_enabled();
  const auto total_start = std::chrono::steady_clock::now();
  validate_mesh(vertices, faces, size, truncation);
  validate_tuning_params(params);
  const GridSpec grid(size, truncation, params);
  const std::size_t grid_elements = static_cast<std::size_t>(size) * size * size;
  const auto preprocess_start = std::chrono::steady_clock::now();
  const auto face_normals_start = std::chrono::steady_clock::now();

  std::vector<Vec3d> face_normals;
  face_normals.reserve(faces.size());
  for (const Vec3i& face : faces) {
    face_normals.push_back(
        safe_normalized(cross(vertices[face[1]] - vertices[face[0]],
                              vertices[face[2]] - vertices[face[0]])));
  }
  const auto face_normals_end = std::chrono::steady_clock::now();

  if (fast_mode) {
    StructuredSampleBuildReport sample_report;
    const StructuredSampleBuffer samples =
        build_structured_samples(vertices, faces, face_normals, grid, params, &sample_report);
    const auto preprocess_end = std::chrono::steady_clock::now();

    const int num_steps = static_cast<int>(std::ceil(grid.truncation / grid.step_size));
    const int face_sample_count = static_cast<int>(samples.face_origins.size());
    const int edge_sample_count = static_cast<int>(samples.edge_origins.size());
    const int vertex_sample_count = static_cast<int>(samples.vertex_origins.size());
    if (face_sample_count == 0 && edge_sample_count == 0 && vertex_sample_count == 0) {
      return std::vector<float>(grid_elements, static_cast<float>(truncation));
    }

    const std::size_t face_origins_bytes = samples.face_origins.size() * sizeof(float3);
    const std::size_t face_normals_offset = align_up(face_origins_bytes, 16);
    const std::size_t face_normals_bytes = samples.face_normals.size() * sizeof(float3);
    const std::size_t edge_origins_offset = align_up(face_normals_offset + face_normals_bytes, 16);
    const std::size_t edge_origins_bytes = samples.edge_origins.size() * sizeof(float3);
    const std::size_t edge_basis_u_offset = align_up(edge_origins_offset + edge_origins_bytes, 16);
    const std::size_t edge_basis_u_bytes = samples.edge_basis_u.size() * sizeof(float3);
    const std::size_t edge_basis_v_offset = align_up(edge_basis_u_offset + edge_basis_u_bytes, 16);
    const std::size_t edge_basis_v_bytes = samples.edge_basis_v.size() * sizeof(float3);
    const std::size_t vertex_origins_offset = align_up(edge_basis_v_offset + edge_basis_v_bytes, 16);
    const std::size_t vertex_origins_bytes = samples.vertex_origins.size() * sizeof(float3);
    const std::size_t udf_offset = align_up(vertex_origins_offset + vertex_origins_bytes, 16);
    const std::size_t udf_bytes = grid_elements * sizeof(float);
    const std::size_t total_bytes = udf_offset + udf_bytes;
    const MemorySnapshot mem_before = report_enabled ? query_device_memory() : MemorySnapshot{};

    DeviceAllocation storage;
    const auto alloc_start = std::chrono::steady_clock::now();
    check_cuda(cudaMalloc(&storage.ptr, total_bytes), "cudaMalloc udf structured storage");
    const auto alloc_end = std::chrono::steady_clock::now();

    float3* d_face_origins = storage.as<float3>(0);
    float3* d_face_normals = storage.as<float3>(face_normals_offset);
    float3* d_edge_origins = storage.as<float3>(edge_origins_offset);
    float3* d_edge_basis_u = storage.as<float3>(edge_basis_u_offset);
    float3* d_edge_basis_v = storage.as<float3>(edge_basis_v_offset);
    float3* d_vertex_origins = storage.as<float3>(vertex_origins_offset);
    float* d_udf = storage.as<float>(udf_offset);

    const auto h2d_start = std::chrono::steady_clock::now();
    if (face_origins_bytes > 0) {
      check_cuda(cudaMemcpy(d_face_origins,
                            samples.face_origins.data(),
                            face_origins_bytes,
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy face_origins");
      check_cuda(cudaMemcpy(d_face_normals,
                            samples.face_normals.data(),
                            face_normals_bytes,
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy face_normals");
    }
    if (edge_origins_bytes > 0) {
      check_cuda(cudaMemcpy(d_edge_origins,
                            samples.edge_origins.data(),
                            edge_origins_bytes,
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy edge_origins");
      check_cuda(cudaMemcpy(d_edge_basis_u,
                            samples.edge_basis_u.data(),
                            edge_basis_u_bytes,
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy edge_basis_u");
      check_cuda(cudaMemcpy(d_edge_basis_v,
                            samples.edge_basis_v.data(),
                            edge_basis_v_bytes,
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy edge_basis_v");
    }
    if (vertex_origins_bytes > 0) {
      check_cuda(cudaMemcpy(d_vertex_origins,
                            samples.vertex_origins.data(),
                            vertex_origins_bytes,
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy vertex_origins");
    }
    const auto h2d_end = std::chrono::steady_clock::now();

    const int total_voxels = static_cast<int>(grid_elements);
    const int fill_blocks = (total_voxels + kThreadsPerBlock - 1) / kThreadsPerBlock;
    DeviceEventTimer fill_timer(report_enabled);
    fill_timer.record_start();
    fill_float_kernel<<<fill_blocks, kThreadsPerBlock>>>(
        d_udf, total_voxels, static_cast<float>(grid.truncation));
    fill_timer.record_stop();
    check_cuda(cudaGetLastError(), "fill_float_kernel launch");

    DeviceEventTimer face_timer(report_enabled);
    if (face_sample_count > 0) {
      const int face_blocks = (face_sample_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
      face_timer.record_start();
      propagate_face_samples_kernel<<<face_blocks, kThreadsPerBlock>>>(
          d_face_origins,
          d_face_normals,
          face_sample_count,
          d_udf,
          grid.size,
          static_cast<float>(grid.center_origin),
          static_cast<float>(grid.dx),
          static_cast<float>(grid.step_size),
          static_cast<float>(grid.truncation),
          num_steps);
      face_timer.record_stop();
      check_cuda(cudaGetLastError(), "propagate_face_samples_kernel launch");
    }

    DeviceEventTimer edge_timer(report_enabled);
    if (edge_sample_count > 0 && sample_report.edge_direction_count > 0) {
      const int edge_blocks = (edge_sample_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
      edge_timer.record_start();
      propagate_edge_ring_kernel<<<edge_blocks, kThreadsPerBlock>>>(
          d_edge_origins,
          d_edge_basis_u,
          d_edge_basis_v,
          edge_sample_count,
          sample_report.edge_direction_count,
          d_udf,
          grid.size,
          static_cast<float>(grid.center_origin),
          static_cast<float>(grid.dx),
          static_cast<float>(grid.step_size),
          static_cast<float>(grid.truncation),
          num_steps);
      edge_timer.record_stop();
      check_cuda(cudaGetLastError(), "propagate_edge_ring_kernel launch");
    }

    DeviceEventTimer vertex_timer(report_enabled);
    if (vertex_sample_count > 0 && sample_report.vertex_direction_count > 0) {
      const int vertex_blocks = (vertex_sample_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
      vertex_timer.record_start();
      propagate_vertex_sphere_kernel<<<vertex_blocks, kThreadsPerBlock>>>(
          d_vertex_origins,
          vertex_sample_count,
          sample_report.vertex_direction_count,
          d_udf,
          grid.size,
          static_cast<float>(grid.center_origin),
          static_cast<float>(grid.dx),
          static_cast<float>(grid.step_size),
          static_cast<float>(grid.truncation),
          num_steps);
      vertex_timer.record_stop();
      check_cuda(cudaGetLastError(), "propagate_vertex_sphere_kernel launch");
    }

    std::vector<float> udf(grid_elements, static_cast<float>(truncation));
    const auto d2h_start = std::chrono::steady_clock::now();
    check_cuda(cudaMemcpy(udf.data(), d_udf, udf_bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy udf back");
    const auto d2h_end = std::chrono::steady_clock::now();

    if (report_enabled) {
      const auto total_end = std::chrono::steady_clock::now();
      const double total_ms = elapsed_ms(total_start, total_end);
      const double host_setup_ms = elapsed_ms(total_start, preprocess_start);
      const double host_preprocess_ms = elapsed_ms(preprocess_start, preprocess_end);
      const double host_face_normals_ms = elapsed_ms(face_normals_start, face_normals_end);
      const double host_preprocess_accounted_ms =
          host_face_normals_ms + sample_report.edge_unique_ms + sample_report.reserve_ms +
          sample_report.face_emit_ms + sample_report.edge_emit_ms + sample_report.vertex_emit_ms;
      const double host_preprocess_other_ms =
          std::max(0.0, host_preprocess_ms - host_preprocess_accounted_ms);
      const double cuda_malloc_ms = elapsed_ms(alloc_start, alloc_end);
      const double h2d_copy_ms = elapsed_ms(h2d_start, h2d_end);
      const double fill_kernel_ms = fill_timer.elapsed_milliseconds();
      const double face_kernel_ms = face_timer.elapsed_milliseconds();
      const double edge_kernel_ms = edge_timer.elapsed_milliseconds();
      const double vertex_kernel_ms = vertex_timer.elapsed_milliseconds();
      const double d2h_copy_ms = elapsed_ms(d2h_start, d2h_end);
      const double accounted_total_ms = host_setup_ms + host_preprocess_ms + cuda_malloc_ms +
                                        h2d_copy_ms + fill_kernel_ms + face_kernel_ms +
                                        edge_kernel_ms + vertex_kernel_ms + d2h_copy_ms;
      const double total_other_ms = std::max(0.0, total_ms - accounted_total_ms);
      const std::size_t sample_bytes =
          face_origins_bytes + face_normals_bytes + edge_origins_bytes + edge_basis_u_bytes +
          edge_basis_v_bytes + vertex_origins_bytes;

      std::ostringstream report;
      report << std::fixed << std::setprecision(3);
      report << "[mesh2tsdf][cuda][udf_fast]\n";
      report << "  face_samples=" << face_sample_count
             << "  edge_samples=" << edge_sample_count
             << "  vertex_samples=" << vertex_sample_count
             << "  effective_rays=" << sample_report.effective_rays
             << "  steps_per_direction=" << num_steps
             << "  voxels=" << grid_elements << "\n";
      report << "  edge_direction_count=" << sample_report.edge_direction_count
             << "  vertex_direction_count=" << sample_report.vertex_direction_count
             << "  skip_edge_vertex=" << (sample_report.skipped_edge_vertex ? 1 : 0) << "\n";
      report << "  host_setup_ms=" << host_setup_ms << "\n";
      report << "  host_preprocess_ms=" << host_preprocess_ms << "\n";
      report << "  host_face_normals_ms=" << host_face_normals_ms << "\n";
      report << "  host_edge_unique_ms=" << sample_report.edge_unique_ms << "\n";
      report << "  host_reserve_ms=" << sample_report.reserve_ms << "\n";
      report << "  host_face_emit_ms=" << sample_report.face_emit_ms << "\n";
      report << "  host_edge_emit_ms=" << sample_report.edge_emit_ms << "\n";
      report << "  host_vertex_emit_ms=" << sample_report.vertex_emit_ms << "\n";
      report << "  host_preprocess_other_ms=" << host_preprocess_other_ms << "\n";
      report << "  cuda_malloc_ms=" << cuda_malloc_ms << "\n";
      report << "  h2d_copy_ms=" << h2d_copy_ms << "\n";
      report << "  fill_kernel_ms=" << fill_kernel_ms << "\n";
      report << "  face_kernel_ms=" << face_kernel_ms << "\n";
      report << "  edge_kernel_ms=" << edge_kernel_ms << "\n";
      report << "  vertex_kernel_ms=" << vertex_kernel_ms << "\n";
      report << "  d2h_copy_ms=" << d2h_copy_ms << "\n";
      report << "  total_ms=" << total_ms << "\n";
      report << "  total_other_ms=" << total_other_ms << "\n";
      report << "  host_sample_bytes_mib=" << bytes_to_mib(sample_bytes) << "\n";
      report << "  device_alloc_bytes_mib=" << bytes_to_mib(total_bytes) << "\n";
      report << "  mem_free_before_mib=" << bytes_to_mib(mem_before.free_bytes)
             << "  mem_total_mib=" << bytes_to_mib(mem_before.total_bytes) << "\n";
      std::cerr << report.str();
    }
    return udf;
  }

  FlatRayBuildReport ray_build_report;
  const FlatRayBuffer rays =
      build_flat_rays(vertices, faces, face_normals, grid, params, &ray_build_report);
  const auto preprocess_end = std::chrono::steady_clock::now();
  if (rays.origins.empty()) {
    return std::vector<float>(grid_elements, static_cast<float>(truncation));
  }
  if (rays.origins.size() != rays.directions.size()) {
    throw std::runtime_error("internal CUDA ray generation mismatch");
  }

  const std::size_t origins_bytes = rays.origins.size() * sizeof(float3);
  const std::size_t directions_offset = align_up(origins_bytes, 16);
  const std::size_t directions_bytes = rays.directions.size() * sizeof(float3);
  const std::size_t udf_offset = align_up(directions_offset + directions_bytes, 16);
  const std::size_t udf_bytes = grid_elements * sizeof(float);
  const std::size_t total_bytes = udf_offset + udf_bytes;
  const MemorySnapshot mem_before = report_enabled ? query_device_memory() : MemorySnapshot{};

  DeviceAllocation storage;
  const auto alloc_start = std::chrono::steady_clock::now();
  check_cuda(cudaMalloc(&storage.ptr, total_bytes), "cudaMalloc udf storage");
  const auto alloc_end = std::chrono::steady_clock::now();

  float3* d_ray_origins = storage.as<float3>(0);
  float3* d_ray_directions = storage.as<float3>(directions_offset);
  float* d_udf = storage.as<float>(udf_offset);

  const auto h2d_start = std::chrono::steady_clock::now();
  check_cuda(cudaMemcpy(d_ray_origins,
                        rays.origins.data(),
                        origins_bytes,
                        cudaMemcpyHostToDevice),
             "cudaMemcpy ray_origins");
  check_cuda(cudaMemcpy(d_ray_directions,
                        rays.directions.data(),
                        directions_bytes,
                        cudaMemcpyHostToDevice),
             "cudaMemcpy ray_directions");
  const auto h2d_end = std::chrono::steady_clock::now();

  const int total_voxels = static_cast<int>(grid_elements);
  const int fill_blocks = (total_voxels + kThreadsPerBlock - 1) / kThreadsPerBlock;
  DeviceEventTimer fill_timer(report_enabled);
  fill_timer.record_start();
  fill_float_kernel<<<fill_blocks, kThreadsPerBlock>>>(
      d_udf, total_voxels, static_cast<float>(grid.truncation));
  fill_timer.record_stop();
  check_cuda(cudaGetLastError(), "fill_float_kernel launch");

  const int num_steps = static_cast<int>(std::ceil(grid.truncation / grid.step_size));
  const int num_rays = static_cast<int>(rays.origins.size());
  const int ray_blocks = (num_rays + kThreadsPerBlock - 1) / kThreadsPerBlock;
  DeviceEventTimer propagate_timer(report_enabled);
  propagate_timer.record_start();
  propagate_rays_kernel<<<ray_blocks, kThreadsPerBlock>>>(
      d_ray_origins,
      d_ray_directions,
      num_rays,
      d_udf,
      grid.size,
      static_cast<float>(grid.center_origin),
      static_cast<float>(grid.dx),
      static_cast<float>(grid.step_size),
      static_cast<float>(grid.truncation),
      num_steps);
  propagate_timer.record_stop();
  check_cuda(cudaGetLastError(), "propagate_rays_kernel launch");

  std::vector<float> udf(grid_elements, static_cast<float>(truncation));
  const auto d2h_start = std::chrono::steady_clock::now();
  check_cuda(cudaMemcpy(udf.data(), d_udf, udf_bytes, cudaMemcpyDeviceToHost),
             "cudaMemcpy udf back");
  const auto d2h_end = std::chrono::steady_clock::now();
  if (report_enabled) {
    const auto total_end = std::chrono::steady_clock::now();
    const double total_ms = elapsed_ms(total_start, total_end);
    const double host_setup_ms = elapsed_ms(total_start, preprocess_start);
    const double host_preprocess_ms = elapsed_ms(preprocess_start, preprocess_end);
    const double host_face_normals_ms = elapsed_ms(face_normals_start, face_normals_end);
    const double host_preprocess_accounted_ms =
        host_face_normals_ms + ray_build_report.adjacency_ms + ray_build_report.reserve_ms +
        ray_build_report.face_emit_ms + ray_build_report.edge_emit_ms +
        ray_build_report.vertex_emit_ms;
    const double host_preprocess_other_ms =
        std::max(0.0, host_preprocess_ms - host_preprocess_accounted_ms);
    const double cuda_malloc_ms = elapsed_ms(alloc_start, alloc_end);
    const double h2d_copy_ms = elapsed_ms(h2d_start, h2d_end);
    const double fill_kernel_ms = fill_timer.elapsed_milliseconds();
    const double propagate_kernel_ms = propagate_timer.elapsed_milliseconds();
    const double d2h_copy_ms = elapsed_ms(d2h_start, d2h_end);
    const double accounted_total_ms = host_setup_ms + host_preprocess_ms + cuda_malloc_ms +
                                      h2d_copy_ms + fill_kernel_ms + propagate_kernel_ms +
                                      d2h_copy_ms;
    const double total_other_ms = std::max(0.0, total_ms - accounted_total_ms);

    std::ostringstream report;
    report << std::fixed << std::setprecision(3);
    report << "[mesh2tsdf][cuda][udf]\n";
    report << "  rays=" << num_rays
           << "  steps_per_ray=" << num_steps
           << "  voxels=" << grid_elements << "\n";
    report << "  host_setup_ms=" << host_setup_ms << "\n";
    report << "  host_preprocess_ms=" << host_preprocess_ms << "\n";
    report << "  host_face_normals_ms=" << host_face_normals_ms << "\n";
    report << "  host_adjacency_ms=" << ray_build_report.adjacency_ms << "\n";
    report << "  host_reserve_ms=" << ray_build_report.reserve_ms << "\n";
    report << "  host_face_emit_ms=" << ray_build_report.face_emit_ms << "\n";
    report << "  host_edge_emit_ms=" << ray_build_report.edge_emit_ms << "\n";
    report << "  host_vertex_emit_ms=" << ray_build_report.vertex_emit_ms << "\n";
    report << "  host_preprocess_other_ms=" << host_preprocess_other_ms << "\n";
    report << "  reserved_rays=" << ray_build_report.reserved_rays
           << "  face_rays=" << ray_build_report.face_rays
           << "  edge_rays=" << ray_build_report.edge_rays
           << "  vertex_rays=" << ray_build_report.vertex_rays
           << "  skip_edge_vertex=" << (ray_build_report.skipped_edge_vertex ? 1 : 0) << "\n";
    report << "  cuda_malloc_ms=" << cuda_malloc_ms << "\n";
    report << "  h2d_copy_ms=" << h2d_copy_ms << "\n";
    report << "  fill_kernel_ms=" << fill_kernel_ms << "\n";
    report << "  propagate_kernel_ms=" << propagate_kernel_ms << "\n";
    report << "  d2h_copy_ms=" << d2h_copy_ms << "\n";
    report << "  total_ms=" << total_ms << "\n";
    report << "  total_other_ms=" << total_other_ms << "\n";
    report << "  host_ray_bytes_mib=" << bytes_to_mib(origins_bytes + directions_bytes) << "\n";
    report << "  device_alloc_bytes_mib=" << bytes_to_mib(total_bytes) << "\n";
    report << "  mem_free_before_mib=" << bytes_to_mib(mem_before.free_bytes)
           << "  mem_total_mib=" << bytes_to_mib(mem_before.total_bytes) << "\n";
    std::cerr << report.str();
  }
  return udf;
}

std::vector<float> compute_sign_mask_cuda(const std::vector<Vec3d>& vertices,
                                          const std::vector<Vec3i>& faces,
                                          int size) {
  const bool report_enabled = cuda_report_enabled();
  const auto total_start = std::chrono::steady_clock::now();
  // Sign mask via classic ray-parity: count intersections, then prefix-scan parity along x.
  validate_mesh(vertices, faces, size, 1.0);
  const GridSpec grid(size, 1.0, TsdfTuningParams());
  const std::size_t grid_elements = static_cast<std::size_t>(size) * size * size;
  const auto preprocess_start = std::chrono::steady_clock::now();

  if (faces.empty()) {
    return std::vector<float>(grid_elements, 1.0f);
  }

  const auto triangle_pack_start = std::chrono::steady_clock::now();
  std::vector<float3> tri_p;
  std::vector<float3> tri_q;
  std::vector<float3> tri_r;
  tri_p.reserve(faces.size());
  tri_q.reserve(faces.size());
  tri_r.reserve(faces.size());
  for (const Vec3i& face : faces) {
    tri_p.push_back(to_float3(vertices[face[0]]));
    tri_q.push_back(to_float3(vertices[face[1]]));
    tri_r.push_back(to_float3(vertices[face[2]]));
  }
  const auto triangle_pack_end = std::chrono::steady_clock::now();
  const auto preprocess_end = triangle_pack_end;

  const std::size_t tri_bytes = tri_p.size() * sizeof(float3);
  const std::size_t tri_q_offset = align_up(tri_bytes, 16);
  const std::size_t tri_r_offset = align_up(tri_q_offset + tri_bytes, 16);
  const std::size_t intersection_offset = align_up(tri_r_offset + tri_bytes, 16);
  const std::size_t intersection_bytes = grid_elements * sizeof(int);
  const std::size_t sign_offset = align_up(intersection_offset + intersection_bytes, 16);
  const std::size_t sign_bytes = grid_elements * sizeof(float);
  const std::size_t total_bytes = sign_offset + sign_bytes;

  const MemorySnapshot mem_before = report_enabled ? query_device_memory() : MemorySnapshot{};
  DeviceAllocation storage;
  const auto alloc_start = std::chrono::steady_clock::now();
  check_cuda(cudaMalloc(&storage.ptr, total_bytes), "cudaMalloc sign storage");
  const auto alloc_end = std::chrono::steady_clock::now();

  float3* d_tri_p = storage.as<float3>(0);
  float3* d_tri_q = storage.as<float3>(tri_q_offset);
  float3* d_tri_r = storage.as<float3>(tri_r_offset);
  int* d_intersection_count = storage.as<int>(intersection_offset);
  float* d_sign_mask = storage.as<float>(sign_offset);

  const auto h2d_start = std::chrono::steady_clock::now();
  check_cuda(cudaMemcpy(d_tri_p, tri_p.data(), tri_bytes, cudaMemcpyHostToDevice),
             "cudaMemcpy tri_p");
  check_cuda(cudaMemcpy(d_tri_q, tri_q.data(), tri_bytes, cudaMemcpyHostToDevice),
             "cudaMemcpy tri_q");
  check_cuda(cudaMemcpy(d_tri_r, tri_r.data(), tri_bytes, cudaMemcpyHostToDevice),
             "cudaMemcpy tri_r");
  check_cuda(cudaMemset(d_intersection_count, 0, intersection_bytes),
             "cudaMemset intersection_count");
  const auto h2d_end = std::chrono::steady_clock::now();

  const int face_blocks =
      (static_cast<int>(faces.size()) + kThreadsPerBlock - 1) / kThreadsPerBlock;
  DeviceEventTimer accumulate_timer(report_enabled);
  accumulate_timer.record_start();
  accumulate_intersections_kernel<<<face_blocks, kThreadsPerBlock>>>(
      d_tri_p,
      d_tri_q,
      d_tri_r,
      static_cast<int>(faces.size()),
      d_intersection_count,
      grid.size,
      static_cast<float>(grid.center_origin),
      static_cast<float>(grid.dx));
  accumulate_timer.record_stop();
  check_cuda(cudaGetLastError(), "accumulate_intersections_kernel launch");

  const int yz_count = size * size;
  const int yz_blocks = (yz_count + kThreadsPerBlock - 1) / kThreadsPerBlock;
  DeviceEventTimer prefix_timer(report_enabled);
  prefix_timer.record_start();
  prefix_parity_kernel<<<yz_blocks, kThreadsPerBlock>>>(
      d_intersection_count, d_sign_mask, grid.size);
  prefix_timer.record_stop();
  check_cuda(cudaGetLastError(), "prefix_parity_kernel launch");

  std::vector<float> sign_mask(grid_elements, 1.0f);
  const auto d2h_start = std::chrono::steady_clock::now();
  check_cuda(cudaMemcpy(sign_mask.data(), d_sign_mask, sign_bytes, cudaMemcpyDeviceToHost),
             "cudaMemcpy sign_mask back");
  const auto d2h_end = std::chrono::steady_clock::now();
  if (report_enabled) {
    const auto total_end = std::chrono::steady_clock::now();
    const double total_ms = elapsed_ms(total_start, total_end);
    const double host_setup_ms = elapsed_ms(total_start, preprocess_start);
    const double host_preprocess_ms = elapsed_ms(preprocess_start, preprocess_end);
    const double host_triangle_pack_ms = elapsed_ms(triangle_pack_start, triangle_pack_end);
    const double host_preprocess_other_ms =
        std::max(0.0, host_preprocess_ms - host_triangle_pack_ms);
    const double cuda_malloc_ms = elapsed_ms(alloc_start, alloc_end);
    const double h2d_copy_ms = elapsed_ms(h2d_start, h2d_end);
    const double accumulate_kernel_ms = accumulate_timer.elapsed_milliseconds();
    const double prefix_kernel_ms = prefix_timer.elapsed_milliseconds();
    const double d2h_copy_ms = elapsed_ms(d2h_start, d2h_end);
    const double accounted_total_ms = host_setup_ms + host_preprocess_ms + cuda_malloc_ms +
                                      h2d_copy_ms + accumulate_kernel_ms + prefix_kernel_ms +
                                      d2h_copy_ms;
    const double total_other_ms = std::max(0.0, total_ms - accounted_total_ms);
    std::ostringstream report;
    report << std::fixed << std::setprecision(3);
    report << "[mesh2tsdf][cuda][sign]\n";
    report << "  faces=" << faces.size()
           << "  voxels=" << grid_elements
           << "  yz_rays=" << static_cast<std::size_t>(size) * size << "\n";
    report << "  host_setup_ms=" << host_setup_ms << "\n";
    report << "  host_preprocess_ms=" << host_preprocess_ms << "\n";
    report << "  host_triangle_pack_ms=" << host_triangle_pack_ms << "\n";
    report << "  host_preprocess_other_ms=" << host_preprocess_other_ms << "\n";
    report << "  cuda_malloc_ms=" << cuda_malloc_ms << "\n";
    report << "  h2d_copy_ms=" << h2d_copy_ms << "\n";
    report << "  accumulate_kernel_ms=" << accumulate_kernel_ms << "\n";
    report << "  prefix_kernel_ms=" << prefix_kernel_ms << "\n";
    report << "  d2h_copy_ms=" << d2h_copy_ms << "\n";
    report << "  total_ms=" << total_ms << "\n";
    report << "  total_other_ms=" << total_other_ms << "\n";
    report << "  device_alloc_bytes_mib=" << bytes_to_mib(total_bytes) << "\n";
    report << "  mem_free_before_mib=" << bytes_to_mib(mem_before.free_bytes)
           << "  mem_total_mib=" << bytes_to_mib(mem_before.total_bytes) << "\n";
    std::cerr << report.str();
  }
  return sign_mask;
}

std::vector<float> compute_exact_udf_cuda(const std::vector<Vec3d>& vertices,
                                          const std::vector<Vec3i>& faces,
                                          int size) {
  const bool report_enabled = cuda_report_enabled();
  const auto total_start = std::chrono::steady_clock::now();
  // Exact GT: brute-force (one thread per voxel, all triangles), double precision.
  // Prioritizes correctness for reference, not speed.
  validate_mesh(vertices, faces, size, 1.0);
  const GridSpec grid(size, 1.0, TsdfTuningParams());
  const std::size_t grid_elements = static_cast<std::size_t>(size) * size * size;

  if (faces.empty()) {
    return std::vector<float>(grid_elements, 1e30f);
  }

  const auto preprocess_start = std::chrono::steady_clock::now();
  const auto triangle_pack_start = std::chrono::steady_clock::now();
  std::vector<ExactCudaVec3> tri_p;
  std::vector<ExactCudaVec3> tri_q;
  std::vector<ExactCudaVec3> tri_r;
  tri_p.reserve(faces.size());
  tri_q.reserve(faces.size());
  tri_r.reserve(faces.size());
  for (const Vec3i& face : faces) {
    tri_p.push_back(
        make_exact_vec3(vertices[face[0]][0], vertices[face[0]][1], vertices[face[0]][2]));
    tri_q.push_back(
        make_exact_vec3(vertices[face[1]][0], vertices[face[1]][1], vertices[face[1]][2]));
    tri_r.push_back(
        make_exact_vec3(vertices[face[2]][0], vertices[face[2]][1], vertices[face[2]][2]));
  }
  const auto triangle_pack_end = std::chrono::steady_clock::now();
  const auto preprocess_end = triangle_pack_end;

  const MemorySnapshot mem_before = report_enabled ? query_device_memory() : MemorySnapshot{};
  DeviceAllocation tri_p_alloc;
  DeviceAllocation tri_q_alloc;
  DeviceAllocation tri_r_alloc;
  DeviceAllocation udf_alloc;
  const std::size_t tri_bytes = tri_p.size() * sizeof(ExactCudaVec3);
  const std::size_t udf_bytes = grid_elements * sizeof(float);

  const auto alloc_start = std::chrono::steady_clock::now();
  check_cuda(cudaMalloc(&tri_p_alloc.ptr, tri_bytes), "cudaMalloc gt tri_p");
  check_cuda(cudaMalloc(&tri_q_alloc.ptr, tri_bytes), "cudaMalloc gt tri_q");
  check_cuda(cudaMalloc(&tri_r_alloc.ptr, tri_bytes), "cudaMalloc gt tri_r");
  check_cuda(cudaMalloc(&udf_alloc.ptr, udf_bytes), "cudaMalloc gt udf");
  const auto alloc_end = std::chrono::steady_clock::now();

  ExactCudaVec3* d_tri_p = tri_p_alloc.as<ExactCudaVec3>();
  ExactCudaVec3* d_tri_q = tri_q_alloc.as<ExactCudaVec3>();
  ExactCudaVec3* d_tri_r = tri_r_alloc.as<ExactCudaVec3>();
  float* d_udf = udf_alloc.as<float>();

  const auto h2d_start = std::chrono::steady_clock::now();
  check_cuda(cudaMemcpy(d_tri_p, tri_p.data(), tri_bytes, cudaMemcpyHostToDevice),
             "cudaMemcpy gt tri_p");
  check_cuda(cudaMemcpy(d_tri_q, tri_q.data(), tri_bytes, cudaMemcpyHostToDevice),
             "cudaMemcpy gt tri_q");
  check_cuda(cudaMemcpy(d_tri_r, tri_r.data(), tri_bytes, cudaMemcpyHostToDevice),
             "cudaMemcpy gt tri_r");
  const auto h2d_end = std::chrono::steady_clock::now();

  const int total_voxels = static_cast<int>(grid_elements);
  const int blocks = (total_voxels + kThreadsPerBlock - 1) / kThreadsPerBlock;
  DeviceEventTimer exact_timer(report_enabled);
  exact_timer.record_start();
  exact_udf_kernel<<<blocks, kThreadsPerBlock>>>(d_tri_p,
                                                 d_tri_q,
                                                 d_tri_r,
                                                 static_cast<int>(faces.size()),
                                                 d_udf,
                                                 grid.size,
                                                 grid.center_origin,
                                                 grid.dx);
  exact_timer.record_stop();
  check_cuda(cudaGetLastError(), "exact_udf_kernel launch");

  std::vector<float> udf(grid_elements, 0.0f);
  const auto d2h_start = std::chrono::steady_clock::now();
  check_cuda(cudaMemcpy(udf.data(), d_udf, udf_bytes, cudaMemcpyDeviceToHost),
             "cudaMemcpy gt udf back");
  const auto d2h_end = std::chrono::steady_clock::now();
  if (report_enabled) {
    const auto total_end = std::chrono::steady_clock::now();
    const double total_ms = elapsed_ms(total_start, total_end);
    const double host_setup_ms = elapsed_ms(total_start, preprocess_start);
    const double host_preprocess_ms = elapsed_ms(preprocess_start, preprocess_end);
    const double host_triangle_pack_ms = elapsed_ms(triangle_pack_start, triangle_pack_end);
    const double host_preprocess_other_ms =
        std::max(0.0, host_preprocess_ms - host_triangle_pack_ms);
    const double cuda_malloc_ms = elapsed_ms(alloc_start, alloc_end);
    const double h2d_copy_ms = elapsed_ms(h2d_start, h2d_end);
    const double exact_kernel_ms = exact_timer.elapsed_milliseconds();
    const double d2h_copy_ms = elapsed_ms(d2h_start, d2h_end);
    const double accounted_total_ms = host_setup_ms + host_preprocess_ms + cuda_malloc_ms +
                                      h2d_copy_ms + exact_kernel_ms + d2h_copy_ms;
    const double total_other_ms = std::max(0.0, total_ms - accounted_total_ms);
    std::ostringstream report;
    report << std::fixed << std::setprecision(3);
    report << "[mesh2tsdf][cuda][exact_udf]\n";
    report << "  faces=" << faces.size()
           << "  voxels=" << grid_elements << "\n";
    report << "  host_setup_ms=" << host_setup_ms << "\n";
    report << "  host_preprocess_ms=" << host_preprocess_ms << "\n";
    report << "  host_triangle_pack_ms=" << host_triangle_pack_ms << "\n";
    report << "  host_preprocess_other_ms=" << host_preprocess_other_ms << "\n";
    report << "  cuda_malloc_ms=" << cuda_malloc_ms << "\n";
    report << "  h2d_copy_ms=" << h2d_copy_ms << "\n";
    report << "  exact_kernel_ms=" << exact_kernel_ms << "\n";
    report << "  d2h_copy_ms=" << d2h_copy_ms << "\n";
    report << "  total_ms=" << total_ms << "\n";
    report << "  total_other_ms=" << total_other_ms << "\n";
    report << "  device_alloc_bytes_mib=" << bytes_to_mib(3 * tri_bytes + udf_bytes) << "\n";
    report << "  mem_free_before_mib=" << bytes_to_mib(mem_before.free_bytes)
           << "  mem_total_mib=" << bytes_to_mib(mem_before.total_bytes) << "\n";
    std::cerr << report.str();
  }
  return udf;
}

}  // namespace mesh2tsdf
