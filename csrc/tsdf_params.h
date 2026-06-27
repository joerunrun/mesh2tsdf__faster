#ifndef MESH2TSDF_TSDF_PARAMS_H
#define MESH2TSDF_TSDF_PARAMS_H

namespace mesh2tsdf {

// Parameters controlling the accuracy/speed tradeoff of TSDF/UDF propagation.
//
// - sample_spacing_factor: face/edge sampling interval relative to voxel_size.
//   Smaller values produce denser samples (higher accuracy, slower).
// - step_size_factor: propagation step size relative to voxel_size.
//   Smaller values give finer propagation (smoother results, more steps).
// - direction_ratio_* + direction_budget_*:
//   The ratio truncation/voxel_size determines which budget tier applies.
// - edge_interp_count:
//   Number of interpolated directions between adjacent face normals at edges.
// - vertex_pair_interp_count:
//   Number of averaged normal-pair directions added at vertices.
struct TsdfTuningParams {
  double sample_spacing_factor = 1.0;
  double step_size_factor = 1.0;

  double direction_ratio_small = 2.0;
  double direction_ratio_medium = 4.0;

  int direction_budget_small = 1;
  int direction_budget_medium = 3;
  int direction_budget_large = 5;

  int edge_interp_count = 0;
  int vertex_pair_interp_count = 0;
};

}  // namespace mesh2tsdf

#endif
