#ifndef MESH2TSDF_TSDF_CORE_H
#define MESH2TSDF_TSDF_CORE_H

#include <vector>

#include "tsdf_params.h"
#include "vec.h"

namespace mesh2tsdf {

std::vector<float> compute_udf(const std::vector<Vec3d>& vertices,
                               const std::vector<Vec3i>& faces,
                               double truncation,
                               int size,
                               const TsdfTuningParams& params = TsdfTuningParams());

std::vector<float> compute_sign_mask(const std::vector<Vec3d>& vertices,
                                     const std::vector<Vec3i>& faces,
                                     int size);

}  // namespace mesh2tsdf

#endif
