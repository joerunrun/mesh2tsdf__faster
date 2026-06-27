#ifndef MESH2TSDF_TSDF_CUDA_H
#define MESH2TSDF_TSDF_CUDA_H

#include <vector>

#include "tsdf_params.h"
#include "vec.h"

namespace mesh2tsdf {

// CUDA backend interface mirrors the CPU version intentionally,
// so the Python wrapper can switch backends transparently.
std::vector<float> compute_udf_cuda(const std::vector<Vec3d>& vertices,
                                    const std::vector<Vec3i>& faces,
                                    double truncation,
                                    int size,
                                    const TsdfTuningParams& params = TsdfTuningParams());

std::vector<float> compute_sign_mask_cuda(const std::vector<Vec3d>& vertices,
                                          const std::vector<Vec3i>& faces,
                                          int size);

// Exact ground-truth UDF: brute-force point-to-triangle distance on GPU.
std::vector<float> compute_exact_udf_cuda(const std::vector<Vec3d>& vertices,
                                          const std::vector<Vec3i>& faces,
                                          int size);

}  // namespace mesh2tsdf

#endif
