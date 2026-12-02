#pragma once
// The adaptive grid on the GPU: the same stack of uniform per-level grids as
// AdaptiveGrid, with every level's nodes in one buffer. Passed to kernels by value.
#include "gpu_types.cuh"

class AdaptiveGrid;

namespace gpu {

struct DeviceGrid {
  static constexpr int kMaxLevels = 8;
  int baseRes = 0, numLevels = 0, finestLeafLevel = 0;
  int offset[kMaxLevels + 1] = {};  // first node of each level in nodes/kinds; [numLevels] = total
  Node* nodes = nullptr;
  unsigned char* kinds = nullptr;      // NodeKind per node
  unsigned char* leafLevel = nullptr;  // leaf level of each finest cell

  HD int finestLevel() const { return numLevels - 1; }
  HD int res(int l) const { return baseRes << l; }
  HD real dx(int l) const { return real(1) / res(l); }
  HD int nodeCount() const { return offset[numLevels]; }
  HD int index(int l, int i, int j) const { return offset[l] + j * (res(l) + 1) + i; }

  __device__ Node& node(int l, int i, int j) const { return nodes[index(l, i, j)]; }
  __device__ NodeKind kind(int l, int i, int j) const { return NodeKind(kinds[index(l, i, j)]); }

  // Leaf containing x (AdaptiveGrid::leafLevelAt).
  __device__ int leafLevelAt(const Vec2& x) const {
    const int R = res(finestLevel());
    const int I = min(max(int(x.x * R), 0), R - 1), J = min(max(int(x.y * R), 0), R - 1);
    return leafLevel[J * R + I];
  }

  // Finest leaf touching the box [lo, hi] (AdaptiveGrid::finestLeafLevelIn).
  __device__ int finestLeafLevelIn(const Vec2& lo, const Vec2& hi) const {
    const int R = res(finestLevel());
    const int I0 = min(max(int(floor(lo.x * R)), 0), R - 1);
    const int I1 = min(max(int(floor(hi.x * R)), 0), R - 1);
    const int J0 = min(max(int(floor(lo.y * R)), 0), R - 1);
    const int J1 = min(max(int(floor(hi.y * R)), 0), R - 1);
    int level = 0;
    for (int J = J0; J <= J1; J++)
      for (int I = I0; I <= I1; I++) level = max(level, int(leafLevel[J * R + I]));
    return level;
  }
};

// Copies the grid structure (levels, node kinds, leaf levels) to the GPU.
DeviceGrid uploadGrid(const AdaptiveGrid& grid);
void freeGrid(DeviceGrid& grid);

}  // namespace gpu
