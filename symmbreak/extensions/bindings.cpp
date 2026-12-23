// Grid centroids follow PARENet's min-corner grid and unordered_map traversal.
// FPS follows Vision3D's swap-and-pop traversal. See THIRD_PARTY.md.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

using Point = std::array<float, 3>;
using torch::Tensor;

extern "C" void knnquery_heap_cuda_launcher(int, int, int, int, const float*,
                                            const float*, int*, float*,
                                            cudaStream_t);

static void check_points(const Tensor& pts, bool cuda) {
  TORCH_CHECK(pts.dim() == 2 && pts.size(1) == 3 && pts.size(0) > 0,
              "Expected a non-empty point cloud of shape (N, 3)");
  TORCH_CHECK(pts.is_contiguous() && pts.scalar_type() == at::kFloat,
              "Expected contiguous float32 coordinates");
  TORCH_CHECK(pts.is_cuda() == cuda, "Incorrect device for point cloud");
}

Tensor knn_indices(const Tensor& query, const Tensor& support, int k) {
  check_points(query, true);
  check_points(support, true);
  TORCH_CHECK(query.device() == support.device(), "Device mismatch");
  TORCH_CHECK(k >= 1 && k <= 100, "Heap size must be in [1, 100]");
  const c10::cuda::CUDAGuard guard(query.device());
  auto idx = torch::empty({query.size(0), k}, query.options().dtype(at::kInt));
  auto dist = torch::empty({query.size(0), k}, query.options());
  knnquery_heap_cuda_launcher(
      1, support.size(0), query.size(0), k, support.data_ptr<float>(),
      query.data_ptr<float>(), idx.data_ptr<int>(), dist.data_ptr<float>(),
      at::cuda::getCurrentCUDAStream());
  return idx.to(at::kLong);
}

struct Centroid {
  Point sum{};
  size_t count = 0;
};

Tensor grid_subsample(const Tensor& points, float voxel) {
  check_points(points, false);
  TORCH_CHECK(voxel > 0, "Voxel size must be positive");
  auto p = points.accessor<float, 2>();
  Point lo{}, hi{};
  for (int j = 0; j < 3; ++j) {
    lo[j] = hi[j] = p[0][j];
    for (int64_t i = 1; i < points.size(0); ++i) {
      lo[j] = std::min(lo[j], p[i][j]);
      hi[j] = std::max(hi[j], p[i][j]);
    }
  }
  size_t nx = std::floor((hi[0] - lo[0]) / voxel) + 1;
  size_t ny = std::floor((hi[1] - lo[1]) / voxel) + 1;
  std::unordered_map<size_t, Centroid> cells;
  for (int64_t i = 0; i < points.size(0); ++i) {
    const size_t x = std::floor((p[i][0] - lo[0]) / voxel);
    const size_t y = std::floor((p[i][1] - lo[1]) / voxel);
    const size_t z = std::floor((p[i][2] - lo[2]) / voxel);
    auto& cell = cells[x + nx * (y + ny * z)];
    for (int j = 0; j < 3; ++j) cell.sum[j] += p[i][j];
    ++cell.count;
  }
  auto result =
      torch::empty({static_cast<int64_t>(cells.size()), 3}, points.options());
  auto out = result.accessor<float, 2>();
  size_t i = 0;
  for (const auto& pair : cells) {
    const float scale = 1.0 / pair.second.count;
    for (int j = 0; j < 3; ++j) out[i][j] = pair.second.sum[j] * scale;
    ++i;
  }
  return result;
}

Tensor sample_nodes(const Tensor& points, float spacing) {
  check_points(points, false);
  TORCH_CHECK(spacing > 0, "Node spacing must be positive");
  auto p = points.accessor<float, 2>();
  std::vector<int64_t> candidates(points.size(0)), nodes;
  std::iota(candidates.begin(), candidates.end(), 0);
  std::vector<float> nearest(points.size(0),
                             std::numeric_limits<float>::infinity());
  size_t best = 0;
  while (!candidates.empty()) {
    const auto node = candidates[best];
    nodes.push_back(node);
    candidates[best] = candidates.back();
    candidates.pop_back();
    float farthest = 0;
    for (size_t i = 0; i < candidates.size();) {
      const auto v = candidates[i];
      float d2 = 0;
      for (int j = 0; j < 3; ++j) {
        float d = p[node][j] - p[v][j];
        d2 += d * d;
      }
      nearest[v] = std::min(nearest[v], std::sqrt(d2));
      if (nearest[v] < spacing) {
        candidates[i] = candidates.back();
        candidates.pop_back();
      } else {
        if (nearest[v] > farthest) {
          farthest = nearest[v];
          best = i;
        }
        ++i;
      }
    }
  }
  return torch::tensor(nodes, torch::kLong);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("knn_indices", &knn_indices);
  m.def("grid_subsample", &grid_subsample);
  m.def("sample_nodes", &sample_nodes);
}
