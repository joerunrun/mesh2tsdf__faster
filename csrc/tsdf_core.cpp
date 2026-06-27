#include "tsdf_core.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "util.h"

namespace mesh2tsdf {

namespace {

constexpr double kWorldMin = -1.0;
constexpr double kWorldMax = 1.0;
constexpr double kWorldExtent = kWorldMax - kWorldMin;
constexpr double kEps = 1e-8;
constexpr double kCosineThreshold = 0.98;

struct GridSpec {
  int size;
  double truncation;
  double dx;
  double sample_spacing;
  double step_size;
  double center_origin;
  std::vector<double> center_axis;

  GridSpec(int size_in, double truncation_in, const TsdfTuningParams& params)
      : size(size_in),
        truncation(truncation_in),
        dx(kWorldExtent / static_cast<double>(size_in)),
        sample_spacing(std::max(params.sample_spacing_factor * dx, kEps)),
        step_size(std::max(params.step_size_factor * dx, kEps)),
        center_origin(kWorldMin + 0.5 * dx),
        center_axis(size_in) {
    for (int i = 0; i < size; ++i) {
      center_axis[i] = center_origin + static_cast<double>(i) * dx;
    }
  }

  inline int flatten(int i, int j, int k) const {
    return i + size * (j + size * k);
  }
};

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

inline int world_to_grid_index_1d(double coordinate, const GridSpec& grid) {
  const double grid_coord = std::round((coordinate - grid.center_origin) / grid.dx);
  const int index = static_cast<int>(grid_coord);
  if (index < 0 || index >= grid.size) {
    return -1;
  }
  return index;
}

inline bool world_to_grid_index(const Vec3d& point,
                                const GridSpec& grid,
                                int& i,
                                int& j,
                                int& k) {
  i = world_to_grid_index_1d(point[0], grid);
  j = world_to_grid_index_1d(point[1], grid);
  k = world_to_grid_index_1d(point[2], grid);
  return i >= 0 && j >= 0 && k >= 0;
}

inline void update_udf_voxel(std::vector<float>& udf,
                             const Vec3d& point,
                             double distance,
                             const GridSpec& grid) {
  int i = -1;
  int j = -1;
  int k = -1;
  if (!world_to_grid_index(point, grid, i, j, k)) {
    return;
  }
  const int index = grid.flatten(i, j, k);
  const float value = static_cast<float>(clamp(distance, 0.0, grid.truncation));
  if (value < udf[index] || udf[index] >= static_cast<float>(grid.truncation - kEps)) {
    udf[index] = value;
  }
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

inline void trim_direction_budget(std::vector<Vec3d>& directions, int budget) {
  deduplicate_directions(directions);
  if (budget > 0 && static_cast<int>(directions.size()) > budget) {
    directions.resize(static_cast<std::size_t>(budget));
  }
}

std::vector<Vec3d> sample_triangle_face(const Vec3d& v0,
                                        const Vec3d& v1,
                                        const Vec3d& v2,
                                        double spacing) {
  const double max_edge = std::max(
      dist(v0, v1),
      std::max(dist(v1, v2), dist(v2, v0)));
  const int subdivisions = std::max(
      1, static_cast<int>(std::ceil(max_edge / std::max(spacing, kEps))));

  std::vector<Vec3d> samples;
  for (int i = 1; i < subdivisions; ++i) {
    for (int j = 1; j < subdivisions - i; ++j) {
      const int k = subdivisions - i - j;
      const double inv = 1.0 / static_cast<double>(subdivisions);
      samples.push_back(inv * (static_cast<double>(i) * v0 +
                               static_cast<double>(j) * v1 +
                               static_cast<double>(k) * v2));
    }
  }

  if (samples.empty()) {
    samples.push_back((v0 + v1 + v2) / 3.0);
  }
  return samples;
}

std::vector<Vec3d> sample_edge(const Vec3d& v0,
                               const Vec3d& v1,
                               double spacing) {
  const double length = dist(v0, v1);
  if (length < kEps) {
    return {v0};
  }

  const int subdivisions = std::max(
      1, static_cast<int>(std::ceil(length / std::max(spacing, kEps))));
  std::vector<Vec3d> samples;
  for (int i = 1; i < subdivisions; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(subdivisions);
    samples.push_back((1.0 - t) * v0 + t * v1);
  }

  if (samples.empty()) {
    samples.push_back((v0 + v1) / 2.0);
  }
  return samples;
}

void propagate_udf_from_sample(std::vector<float>& udf,
                               const Vec3d& sample_point,
                               std::vector<Vec3d> directions,
                               const GridSpec& grid) {
  update_udf_voxel(udf, sample_point, 0.0, grid);

  deduplicate_directions(directions);
  const int num_steps = static_cast<int>(std::ceil(grid.truncation / grid.step_size));
  for (const Vec3d& direction : directions) {
    for (double sign : {-1.0, 1.0}) {
      const Vec3d ray_direction = sign * direction;
      for (int step = 1; step <= num_steps; ++step) {
        const double distance = std::min(step * grid.step_size, grid.truncation);
        update_udf_voxel(udf, sample_point + distance * ray_direction, distance, grid);
      }
    }
  }
}

std::map<std::pair<int, int>, std::vector<int>> build_edge_to_faces(const std::vector<Vec3i>& faces) {
  std::map<std::pair<int, int>, std::vector<int>> edge_to_faces;
  for (int face_id = 0; face_id < static_cast<int>(faces.size()); ++face_id) {
    const Vec3i& face = faces[face_id];
    for (int local_id = 0; local_id < 3; ++local_id) {
      const int a = face[local_id];
      const int b = face[(local_id + 1) % 3];
      const std::pair<int, int> edge = std::minmax(a, b);
      edge_to_faces[edge].push_back(face_id);
    }
  }
  return edge_to_faces;
}

std::vector<std::vector<int>> build_vertex_to_faces(std::size_t num_vertices,
                                                    const std::vector<Vec3i>& faces) {
  std::vector<std::vector<int>> vertex_to_faces(num_vertices);
  for (int face_id = 0; face_id < static_cast<int>(faces.size()); ++face_id) {
    const Vec3i& face = faces[face_id];
    vertex_to_faces[face[0]].push_back(face_id);
    vertex_to_faces[face[1]].push_back(face_id);
    vertex_to_faces[face[2]].push_back(face_id);
  }
  return vertex_to_faces;
}

std::vector<Vec3d> edge_directions(const std::pair<int, int>& edge,
                                   const std::vector<int>& face_ids,
                                   const std::vector<Vec3d>& vertices,
                                   const std::vector<Vec3d>& face_normals,
                                   const GridSpec& grid,
                                   const TsdfTuningParams& params) {
  std::vector<Vec3d> normals;
  normals.reserve(face_ids.size());
  for (int face_id : face_ids) {
    normals.push_back(face_normals[face_id]);
  }

  std::vector<Vec3d> directions;
  if (!normals.empty()) {
    Vec3d normal_sum(0.0, 0.0, 0.0);
    for (const Vec3d& normal : normals) {
      normal_sum += normal;
    }
    Vec3d bisector = safe_normalized(normal_sum);
    if (!is_nonzero(bisector)) {
      bisector = normals[0];
    }
    directions.push_back(bisector);
  }

  const int budget = direction_budget(grid.truncation, grid.dx, params);
  if (budget > 1) {
    for (int i = 0; i < std::min(budget - 1, static_cast<int>(normals.size())); ++i) {
      directions.push_back(normals[i]);
    }
  }

  if (params.edge_interp_count > 0 && normals.size() >= 2) {
    const Vec3d n0 = normals[0];
    const Vec3d n1 = normals[1];
    for (int interp_id = 1; interp_id <= params.edge_interp_count; ++interp_id) {
      const double t = static_cast<double>(interp_id) /
                       static_cast<double>(params.edge_interp_count + 1);
      directions.push_back(safe_normalized((1.0 - t) * n0 + t * n1));
    }
  }

  if (budget > 3 && !normals.empty()) {
    const Vec3d tangent = safe_normalized(vertices[edge.second] - vertices[edge.first]);
    for (int i = 0; i < std::min(2, static_cast<int>(normals.size())); ++i) {
      directions.push_back(safe_normalized(cross(tangent, normals[i])));
    }
  }

  trim_direction_budget(directions, budget);
  return directions;
}

std::vector<Vec3d> vertex_directions(const std::vector<int>& face_ids,
                                     const std::vector<Vec3d>& face_normals,
                                     const GridSpec& grid,
                                     const TsdfTuningParams& params) {
  if (face_ids.empty()) {
    return {};
  }

  Vec3d normal_sum(0.0, 0.0, 0.0);
  std::vector<Vec3d> directions;
  for (int face_id : face_ids) {
    normal_sum += face_normals[face_id];
  }
  directions.push_back(safe_normalized(normal_sum));

  const int budget = direction_budget(grid.truncation, grid.dx, params);
  if (budget > 1) {
    const int limit = std::min(static_cast<int>(face_ids.size()), budget - 1);
    for (int i = 0; i < limit; ++i) {
      directions.push_back(face_normals[face_ids[i]]);
    }
  }

  if (params.vertex_pair_interp_count > 0 && face_ids.size() >= 2) {
    const int pair_limit = std::min(static_cast<int>(face_ids.size()) - 1, params.vertex_pair_interp_count);
    for (int i = 0; i < pair_limit; ++i) {
      directions.push_back(safe_normalized(
          face_normals[face_ids[i]] + face_normals[face_ids[i + 1]]));
    }
  }

  trim_direction_budget(directions, budget);
  return directions;
}

int orientation(double x1, double y1, double x2, double y2, double& twice_signed_area) {
  twice_signed_area = y1 * x2 - x1 * y2;
  if (twice_signed_area > 0) {
    return 1;
  }
  if (twice_signed_area < 0) {
    return -1;
  }
  if (y2 > y1) {
    return 1;
  }
  if (y2 < y1) {
    return -1;
  }
  if (x1 > x2) {
    return 1;
  }
  if (x1 < x2) {
    return -1;
  }
  return 0;
}

bool point_in_triangle_2d(double x0,
                          double y0,
                          double x1,
                          double y1,
                          double x2,
                          double y2,
                          double x3,
                          double y3,
                          double& a,
                          double& b,
                          double& c) {
  x1 -= x0;
  x2 -= x0;
  x3 -= x0;
  y1 -= y0;
  y2 -= y0;
  y3 -= y0;

  const int sign_a = orientation(x2, y2, x3, y3, a);
  if (sign_a == 0) {
    return false;
  }
  const int sign_b = orientation(x3, y3, x1, y1, b);
  if (sign_b != sign_a) {
    return false;
  }
  const int sign_c = orientation(x1, y1, x2, y2, c);
  if (sign_c != sign_a) {
    return false;
  }

  const double sum = a + b + c;
  assert(sum != 0.0);
  a /= sum;
  b /= sum;
  c /= sum;
  return true;
}

}  // namespace

std::vector<float> compute_udf(const std::vector<Vec3d>& vertices,
                               const std::vector<Vec3i>& faces,
                               double truncation,
                               int size,
                               const TsdfTuningParams& params) {
  validate_mesh(vertices, faces, size, truncation);
  validate_tuning_params(params);
  const GridSpec grid(size, truncation, params);
  std::vector<float> udf(static_cast<std::size_t>(size) * size * size,
                         static_cast<float>(truncation));

  std::vector<Vec3d> face_normals;
  face_normals.reserve(faces.size());
  for (const Vec3i& face : faces) {
    const Vec3d& v0 = vertices[face[0]];
    const Vec3d& v1 = vertices[face[1]];
    const Vec3d& v2 = vertices[face[2]];
    face_normals.push_back(safe_normalized(cross(v1 - v0, v2 - v0)));
  }

  const auto edge_to_faces = build_edge_to_faces(faces);
  const auto vertex_to_faces = build_vertex_to_faces(vertices.size(), faces);

  for (int face_id = 0; face_id < static_cast<int>(faces.size()); ++face_id) {
    const Vec3i& face = faces[face_id];
    const Vec3d& v0 = vertices[face[0]];
    const Vec3d& v1 = vertices[face[1]];
    const Vec3d& v2 = vertices[face[2]];
    const Vec3d normal = face_normals[face_id];
    if (!is_nonzero(normal)) {
      continue;
    }

    const std::vector<Vec3d> samples = sample_triangle_face(v0, v1, v2, grid.sample_spacing);
    for (const Vec3d& sample : samples) {
      propagate_udf_from_sample(udf, sample, {normal}, grid);
    }
  }

  for (const auto& entry : edge_to_faces) {
    const std::vector<Vec3d> directions = edge_directions(
        entry.first, entry.second, vertices, face_normals, grid, params);
    if (directions.empty()) {
      continue;
    }

    const Vec3d& v0 = vertices[entry.first.first];
    const Vec3d& v1 = vertices[entry.first.second];
    const std::vector<Vec3d> samples = sample_edge(v0, v1, grid.sample_spacing);
    for (const Vec3d& sample : samples) {
      propagate_udf_from_sample(udf, sample, directions, grid);
    }
  }

  for (int vertex_id = 0; vertex_id < static_cast<int>(vertex_to_faces.size()); ++vertex_id) {
    const std::vector<Vec3d> directions = vertex_directions(
        vertex_to_faces[vertex_id], face_normals, grid, params);
    if (directions.empty()) {
      continue;
    }
    propagate_udf_from_sample(udf, vertices[vertex_id], directions, grid);
  }

  return udf;
}

std::vector<float> compute_sign_mask(const std::vector<Vec3d>& vertices,
                                     const std::vector<Vec3i>& faces,
                                     int size) {
  validate_mesh(vertices, faces, size, 1.0);
  const GridSpec grid(size, 1.0, TsdfTuningParams());
  std::vector<int> intersection_count(static_cast<std::size_t>(size) * size * size, 0);
  std::vector<float> sign_mask(static_cast<std::size_t>(size) * size * size, 1.0f);

  for (const Vec3i& face : faces) {
    const Vec3d& p = vertices[face[0]];
    const Vec3d& q = vertices[face[1]];
    const Vec3d& r = vertices[face[2]];

    const double min_y = min(p[1], q[1], r[1]);
    const double max_y = max(p[1], q[1], r[1]);
    const double min_z = min(p[2], q[2], r[2]);
    const double max_z = max(p[2], q[2], r[2]);

    const int j0 = static_cast<int>(
        std::lower_bound(grid.center_axis.begin(), grid.center_axis.end(), min_y) -
        grid.center_axis.begin());
    const int j1 = static_cast<int>(
        std::upper_bound(grid.center_axis.begin(), grid.center_axis.end(), max_y) -
        grid.center_axis.begin());
    const int k0 = static_cast<int>(
        std::lower_bound(grid.center_axis.begin(), grid.center_axis.end(), min_z) -
        grid.center_axis.begin());
    const int k1 = static_cast<int>(
        std::upper_bound(grid.center_axis.begin(), grid.center_axis.end(), max_z) -
        grid.center_axis.begin());

    if (j0 >= j1 || k0 >= k1) {
      continue;
    }

    for (int j = j0; j < j1; ++j) {
      for (int k = k0; k < k1; ++k) {
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        if (!point_in_triangle_2d(grid.center_axis[j], grid.center_axis[k],
                                  p[1], p[2], q[1], q[2], r[1], r[2],
                                  a, b, c)) {
          continue;
        }

        const double x_hit = a * p[0] + b * q[0] + c * r[0];
        const int hit_i = static_cast<int>(
            std::upper_bound(grid.center_axis.begin(), grid.center_axis.end(), x_hit) -
            grid.center_axis.begin());
        if (hit_i < grid.size) {
          ++intersection_count[grid.flatten(hit_i, j, k)];
        }
      }
    }
  }

  for (int k = 0; k < grid.size; ++k) {
    for (int j = 0; j < grid.size; ++j) {
      int total_count = 0;
      for (int i = 0; i < grid.size; ++i) {
        total_count += intersection_count[grid.flatten(i, j, k)];
        sign_mask[grid.flatten(i, j, k)] = (total_count % 2 == 1) ? -1.0f : 1.0f;
      }
    }
  }

  return sign_mask;
}

}  // namespace mesh2tsdf
