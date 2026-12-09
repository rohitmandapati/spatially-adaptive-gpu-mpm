#pragma once
// The adaptive grid on the GPU: the same stack of uniform per-level grids as
// AdaptiveGrid, with every level's nodes in one buffer. Passed to kernels by value.
//
// Node storage is chosen at compile time (MPM_GRID_LAYOUT, see kernel_options.cmake):
//   AOS (reference): one gpu::Node record per node, `nodes[n]`.
//   SOA:             one contiguous array per scalar field (m, mv.x, mv.y, f.x, f.y,
//                    v.x, v.y, vNew.x, vNew.y), all in one allocation so a single memset
//                    clears the grid. Field k starts at fields + k * stride.
// Either way a node is addressed by the same flat index n = index(l, i, j), and kernels
// touch only the fields of the phase they implement, through the accessors below.
#include "gpu_types.cuh"

#ifndef MPM_GRID_SOA
#define MPM_GRID_SOA 1
#endif
static_assert(MPM_GRID_SOA == 0 || MPM_GRID_SOA == 1, "MPM_GRID_SOA must be 0 or 1");

class AdaptiveGrid;

namespace gpu {

constexpr bool kGridSoA = MPM_GRID_SOA;
inline const char* gridLayoutName() { return kGridSoA ? "SoA" : "AoS"; }

// SoA field order; also the order of the host conversion in water_sim.cu.
enum NodeField : int { kFieldM, kFieldMvX, kFieldMvY, kFieldFX, kFieldFY, kFieldVX, kFieldVY,
                       kFieldVNewX, kFieldVNewY, kNumNodeFields };

struct DeviceGrid {
  static constexpr int kMaxLevels = 8;
  int baseRes = 0, numLevels = 0, finestLeafLevel = 0;
  int offset[kMaxLevels + 1] = {};  // first node of each level in nodes/kinds; [numLevels] = total
#if MPM_GRID_SOA
  real* fields = nullptr;  // kNumNodeFields arrays of `stride` entries each, one allocation
  int stride = 0;          // nodeCount() rounded up to a multiple of 32 (256-byte aligned)
#else
  Node* nodes = nullptr;
#endif
  unsigned char* kinds = nullptr;      // NodeKind per node
  unsigned char* leafLevel = nullptr;  // leaf level of each finest cell

  HD int finestLevel() const { return numLevels - 1; }
  HD int res(int l) const { return baseRes << l; }
  HD real dx(int l) const { return real(1) / res(l); }
  HD int nodeCount() const { return offset[numLevels]; }
  HD int index(int l, int i, int j) const { return offset[l] + j * (res(l) + 1) + i; }

  // Node storage as one block, for clearing and freeing.
#if MPM_GRID_SOA
  void* storage() const { return fields; }
  size_t storageBytes() const { return size_t(kNumNodeFields) * stride * sizeof(real); }
#else
  void* storage() const { return nodes; }
  size_t storageBytes() const { return size_t(nodeCount()) * sizeof(Node); }
#endif

  // --- Field accessors (flat node index n). Reads and writes are per phase:
  // P2G/restriction add m, mv, f; the grid update reads m, mv, f and writes v, vNew;
  // prolongation and G2P read v, vNew.
#if MPM_GRID_SOA
  __device__ real* field(int k) const { return fields + size_t(k) * stride; }
  __device__ real mass(int n) const { return field(kFieldM)[n]; }
  __device__ Vec2 momentum(int n) const { return {field(kFieldMvX)[n], field(kFieldMvY)[n]}; }
  __device__ Vec2 force(int n) const { return {field(kFieldFX)[n], field(kFieldFY)[n]}; }
  __device__ Vec2 velocity(int n) const { return {field(kFieldVX)[n], field(kFieldVY)[n]}; }
  __device__ Vec2 newVelocity(int n) const { return {field(kFieldVNewX)[n], field(kFieldVNewY)[n]}; }
  __device__ void setVelocities(int n, const Vec2& v, const Vec2& vNew) const {
    field(kFieldVX)[n] = v.x;
    field(kFieldVY)[n] = v.y;
    field(kFieldVNewX)[n] = vNew.x;
    field(kFieldVNewY)[n] = vNew.y;
  }
  // Atomically adds a transfer contribution, in the order m, mv.x, mv.y, f.x, f.y.
  __device__ void addTransfer(int n, real m, const Vec2& mv, const Vec2& f) const {
    atomicAdd(field(kFieldM) + n, m);
    atomicAdd(field(kFieldMvX) + n, mv.x);
    atomicAdd(field(kFieldMvY) + n, mv.y);
    atomicAdd(field(kFieldFX) + n, f.x);
    atomicAdd(field(kFieldFY) + n, f.y);
  }
#else
  __device__ real mass(int n) const { return nodes[n].m; }
  __device__ Vec2 momentum(int n) const { return nodes[n].mv; }
  __device__ Vec2 force(int n) const { return nodes[n].f; }
  __device__ Vec2 velocity(int n) const { return nodes[n].v; }
  __device__ Vec2 newVelocity(int n) const { return nodes[n].vNew; }
  __device__ void setVelocities(int n, const Vec2& v, const Vec2& vNew) const {
    nodes[n].v = v;
    nodes[n].vNew = vNew;
  }
  __device__ void addTransfer(int n, real m, const Vec2& mv, const Vec2& f) const {
    Node& node = nodes[n];
    atomicAdd(&node.m, m);
    atomicAdd(&node.mv.x, mv.x);
    atomicAdd(&node.mv.y, mv.y);
    atomicAdd(&node.f.x, f.x);
    atomicAdd(&node.f.y, f.y);
  }
#endif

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

// Copies the grid structure (levels, node kinds, leaf levels) to the GPU and allocates
// the node storage.
DeviceGrid uploadGrid(const AdaptiveGrid& grid);
void freeGrid(DeviceGrid& grid);

}  // namespace gpu
