#include "water_sim.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstring>
#include "gimp.cuh"

// Defaults for direct nvcc builds.
#ifndef MPM_COMPACT_G2P
#define MPM_COMPACT_G2P 1
#endif
#ifndef MPM_P2G_THREADS
#define MPM_P2G_THREADS 128
#endif
static_assert(MPM_COMPACT_G2P == 0 || MPM_COMPACT_G2P == 1,
              "MPM_COMPACT_G2P must be 0 or 1");
static_assert(MPM_P2G_THREADS == 128 || MPM_P2G_THREADS == 256,
              "MPM_P2G_THREADS must be 128 or 256");

using gpu::check;

static_assert(sizeof(gpu::Node) == sizeof(GridNode), "gpu::Node must match GridNode");

namespace {

constexpr int kThreads = 256;
constexpr int kG2PThreads = 64;
constexpr int kP2GThreads = MPM_P2G_THREADS;
constexpr int kMergeInterval = 20;  // steps between merge passes, as on the CPU

int blocks(int n) { return (n + kThreads - 1) / kThreads; }
int p2gBlocks(int n) { return (n + kP2GThreads - 1) / kP2GThreads; }

void checkLaunch() { check(cudaGetLastError()); }

using gpu::DeviceGrid;
using gpu::Mat2;
using gpu::Node;
using gpu::Params;
using gpu::Stencil1D;
using gpu::Vec2;
using gpu::real;

// Device helpers

__device__ real boxSize(const DeviceGrid& g, const gpu::Particle& p) { return 0.5 * g.dx(p.type); }

struct ParticleStencil { int level; Stencil1D sx, sy; };

// Transfers happen on the uniform grid of the finest leaf level touching the particle
// box; coarser regions under the box are represented there by ghost nodes.
// (WaterSim::stencilFor)
__device__ ParticleStencil stencilFor(const DeviceGrid& g, const gpu::Particle& p) {
  const real L = boxSize(g, p);
  const Vec2 half(0.5 * L, 0.5 * L);
  const int level = g.finestLeafLevelIn(p.x - half, p.x + half);
  const real dx = g.dx(level);
  return {level, gpu::gimpStencil1D(p.x.x, L, dx), gpu::gimpStencil1D(p.x.y, L, dx)};
}

// Tait-like equation of state on the density rho0 / J; no tension. (WaterSim::pressure)
__device__ real pressure(const Params& P, real J) {
  return fmax(0.0, P.bulkModulus * (pow(J, -P.gamma) - 1));
}

// Level-(l-1) nodes embedding a level-l node along one axis, with bilinear weights.
// (parents1D in adaptive_grid.cpp)
__device__ int parents1D(int i, int idx[2], real w[2]) {
  idx[0] = i / 2;
  if (i % 2 == 0) { w[0] = 1; return 1; }
  idx[1] = i / 2 + 1;
  w[0] = w[1] = 0.5;
  return 2;
}

__global__ void speedsKernel(gpu::ParticleSoA particles, int count, real* speeds) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  speeds[k] = hypot(particles.vx[k], particles.vy[k]);
}

// One thread per particle; scatter m, mv, f with atomicAdd. (WaterSim::particlesToGrid)
__global__ void particlesToGridKernel(DeviceGrid g, Params P, gpu::ParticleSoA particles,
                                      int count, unsigned long long* maxSpeedBits, const int* liveCount = nullptr) {
  if (liveCount) count = *liveCount;
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k == 0) *maxSpeedBits = 0;
  if (k >= count) return;
  const gpu::Particle p = particles.load(k);
  const ParticleStencil s = stencilFor(g, p);
  const Mat2 stress = Mat2::identity(-pressure(P, p.J)) + P.viscosity * (p.C + p.C.transpose());
  const Mat2 volStress = (p.vol0 * p.J) * stress;

  for (int b = 0; b < s.sy.count; b++)
    for (int a = 0; a < s.sx.count; a++) {
      const real w = s.sx.w[a] * s.sy.w[b];
      const Vec2 grad(s.sx.dw[a] * s.sy.w[b], s.sx.w[a] * s.sy.dw[b]);
      g.addTransfer(g.index(s.level, s.sx.first + a, s.sy.first + b), w * p.mass,
                    (w * p.mass) * p.v, (volStress * grad) * -1.0);
    }
}

// Peers share a global stencil origin and dimensions, so every member reaches
// each shuffle for the same node. Cache physical lanes for the stencil traversal.
struct WarpPeers {
  unsigned int mask, rank, size;
  int p1, p2, p4, p8, p16;
  __device__ int source(unsigned int delta) const {
    return delta == 1 ? p1 : delta == 2 ? p2 : delta == 4 ? p4 : delta == 8 ? p8 : p16;
  }
};

__device__ int physicalPeer(unsigned int mask, unsigned int rank, unsigned int size,
                            int lane, bool contiguous, unsigned int delta) {
  if (rank + delta >= size) return lane;
  return contiguous ? lane + int(delta) : int(__fns(mask, 0, rank + delta + 1));
}

__device__ WarpPeers makeWarpPeers(unsigned long long key) {
  const unsigned int active = __activemask();
  const unsigned int mask = __match_any_sync(active, key);
  const int lane = threadIdx.x & 31;
  const unsigned int size = __popc(mask);
  const unsigned int rank = __popc(mask & ((1u << lane) - 1));
  const unsigned int shifted = mask >> (__ffs(mask) - 1);
  const bool contiguous = (shifted & (shifted + 1u)) == 0;
  return {mask, rank, size,
          physicalPeer(mask, rank, size, lane, contiguous, 1),
          physicalPeer(mask, rank, size, lane, contiguous, 2),
          physicalPeer(mask, rank, size, lane, contiguous, 4),
          physicalPeer(mask, rank, size, lane, contiguous, 8),
          physicalPeer(mask, rank, size, lane, contiguous, 16)};
}

__device__ void warpAccumulate(const WarpPeers& peers,
                               const DeviceGrid& grid, int nodeIndex, real mass,
                               Vec2 momentum, Vec2 force) {
  const unsigned int rank = peers.rank, size = peers.size;
  // Every peer executes each shuffle; absent partners use the calling lane.
  for (unsigned int delta = 1; delta < size; delta <<= 1) {
    const bool hasPartner = rank + delta < size;
    const int source = peers.source(delta);
    const real m = __shfl_sync(peers.mask, mass, source);
    const Vec2 mv(__shfl_sync(peers.mask, momentum.x, source), __shfl_sync(peers.mask, momentum.y, source));
    const Vec2 f(__shfl_sync(peers.mask, force.x, source), __shfl_sync(peers.mask, force.y, source));
    if (hasPartner && (rank & (2 * delta - 1)) == 0) {
      mass += m;
      momentum += mv;
      force += f;
    }
  }
  if (rank == 0) grid.addTransfer(nodeIndex, mass, momentum, force);
}

struct CompactStencil {
  int level, ix, iy, nx, ny;
  real L, dx;
};

__device__ CompactStencil compactStencilFor(const DeviceGrid& g, const gpu::Particle& p) {
  const real L = boxSize(g, p);
  const Vec2 half(0.5 * L, 0.5 * L);
  const int level = g.finestLeafLevelIn(p.x - half, p.x + half);
  const real dx = g.dx(level);
  const int ix = int(floor((p.x.x - half.x) / dx));
  const int iy = int(floor((p.x.y - half.y) / dx));
  const int nx = min(int(ceil((p.x.x + half.x) / dx)) - ix + 1, Stencil1D::kMax);
  const int ny = min(int(ceil((p.x.y + half.y) / dx)) - iy + 1, Stencil1D::kMax);
  return {level, ix, iy, nx, ny, L, dx};
}

struct WeightPair { real w, dw; };

__device__ __forceinline__ WeightPair scalarGimpWeight(real c, real L, real dx, int node) {
  // Same FP64 formula as gimpStencil1D.
  const real a = c - 0.5 * L, b = c + 0.5 * L;
  const real xi = node * dx;
  const real ta = (a - xi) / dx, tb = (b - xi) / dx;
  return {dx / L * (gpu::hatIntegral(tb) - gpu::hatIntegral(ta)),
          (gpu::hat(tb) - gpu::hat(ta)) / L};
}

__global__ void warpParticlesToGridKernel(DeviceGrid g, Params P,
                                          gpu::ParticleSoA particles, int count, unsigned long long* maxSpeedBits, const int* liveCount = nullptr) {
  if (liveCount) count = *liveCount;
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k == 0) *maxSpeedBits = 0;
  if (k >= count) return;
  const gpu::Particle p = particles.load(k);
  const CompactStencil s = compactStencilFor(g, p);
  static_assert(Stencil1D::kMax < 16, "stencil dimensions must fit the peer key");
  const unsigned long long key =
      (static_cast<unsigned long long>(g.index(s.level, s.ix, s.iy)) << 8) |
      (static_cast<unsigned long long>(s.nx) << 4) | static_cast<unsigned int>(s.ny);
  const WarpPeers peers = makeWarpPeers(key);
  const Mat2 stress = Mat2::identity(-pressure(P, p.J)) + P.viscosity * (p.C + p.C.transpose());
  const Mat2 volStress = (p.vol0 * p.J) * stress;
  if (s.nx > 3 || s.ny > 3) {
    // Preserve full support and y-then-x accumulation for wide stencils.
    for (int b = 0; b < s.ny; ++b) {
      const WeightPair wy = scalarGimpWeight(p.x.y, s.L, s.dx, s.iy + b);
      for (int a = 0; a < s.nx; ++a) {
        const WeightPair wx = scalarGimpWeight(p.x.x, s.L, s.dx, s.ix + a);
        const real w = wx.w * wy.w;
        const Vec2 grad(wx.dw * wy.w, wx.w * wy.dw);
        warpAccumulate(peers, g, g.index(s.level, s.ix + a, s.iy + b),
                       w * p.mass, (w * p.mass) * p.v, (volStress * grad) * -1.0);
      }
    }
    return;
  }
  const WeightPair x0 = scalarGimpWeight(p.x.x, s.L, s.dx, s.ix);
  const WeightPair x1 = scalarGimpWeight(p.x.x, s.L, s.dx, s.ix + 1);
  const WeightPair x2 = scalarGimpWeight(p.x.x, s.L, s.dx, s.ix + 2);
  const WeightPair y0 = scalarGimpWeight(p.x.y, s.L, s.dx, s.iy);
  const WeightPair y1 = scalarGimpWeight(p.x.y, s.L, s.dx, s.iy + 1);
  const WeightPair y2 = scalarGimpWeight(p.x.y, s.L, s.dx, s.iy + 2);
#pragma unroll
  for (int b = 0; b < 3; ++b) {
    if (b >= s.ny) continue;
    const WeightPair wy = b == 0 ? y0 : (b == 1 ? y1 : y2);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      if (a >= s.nx) continue;
      const WeightPair wx = a == 0 ? x0 : (a == 1 ? x1 : x2);
      const real w = wx.w * wy.w;
      const Vec2 grad(wx.dw * wy.w, wx.w * wy.dw);
      warpAccumulate(peers, g, g.index(s.level, s.ix + a, s.iy + b),
                     w * p.mass, (w * p.mass) * p.v, (volStress * grad) * -1.0);
    }
  }
}

// One thread per node of level l (l > 0); ghosts push m, mv, f to level l-1 with atomicAdd.
// (AdaptiveGrid::restrictToReal)
__global__ void restrictKernel(DeviceGrid g, int l) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = g.res(l) + 1;
  if (n >= r * r) return;
  const int i = n % r, j = n / r;
  if (g.kind(l, i, j) != gpu::Ghost) return;
  const int c = g.index(l, i, j);
  const real m = g.mass(c);
  if (m == 0) return;
  const Vec2 mv = g.momentum(c), f = g.force(c);
  int pi[2], pj[2];
  real wi[2], wj[2];
  const int ni = parents1D(i, pi, wi), nj = parents1D(j, pj, wj);
  for (int b = 0; b < nj; b++)
    for (int a = 0; a < ni; a++) {
      const real w = wi[a] * wj[b];
      g.addTransfer(g.index(l - 1, pi[a], pj[b]), w * m, w * mv, w * f);
    }
}

// One thread per node of all levels; real nodes only. (WaterSim::updateGrid)
__global__ void updateGridKernel(DeviceGrid g, Params P, real dt, const real* dtDevice) {
  if (dtDevice) dt = *dtDevice;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= g.nodeCount()) return;
  if (g.kinds[n] != gpu::Real) return;
  const real m = g.mass(n);
  if (m <= 0) return;

  int l = 0;
  while (n >= g.offset[l + 1]) l++;
  const int r = g.res(l) + 1, local = n - g.offset[l];
  const int i = local % r, j = local / r;

  const Vec2 vOld = g.momentum(n) / m;
  Vec2 v = vOld + dt * (g.force(n) / m + P.gravity);

  const Vec2 x = Vec2(i, j) * g.dx(l);
  if (scene::isSolid(x.x, x.y)) v = Vec2();             // sticky obstacle
  if (x.x < P.wall || x.x > 1 - P.wall) v.x = 0;        // slip tank walls
  if (x.y < P.wall || x.y > 1 - P.wall) v.y = 0;
  g.setVelocities(n, vOld, v);
}

// One thread per node of level l (l > 0); ghosts interpolate v, vNew from level l-1.
// (AdaptiveGrid::prolongToGhosts)
__global__ void prolongKernel(DeviceGrid g, int l) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = g.res(l) + 1;
  if (n >= r * r) return;
  const int i = n % r, j = n / r;
  if (g.kind(l, i, j) != gpu::Ghost) return;
  int pi[2], pj[2];
  real wi[2], wj[2];
  const int ni = parents1D(i, pi, wi), nj = parents1D(j, pj, wj);
  Vec2 v, vNew;
  for (int b = 0; b < nj; b++)
    for (int a = 0; a < ni; a++) {
      const int p = g.index(l - 1, pi[a], pj[b]);
      const real w = wi[a] * wj[b];
      v += w * g.velocity(p);
      vNew += w * g.newVelocity(p);
    }
  g.setVelocities(g.index(l, i, j), v, vNew);
}

#if MPM_COMPACT_G2P
// Accumulate in the original y-then-x order.
__device__ __forceinline__ void gatherG2PNode(const DeviceGrid& g, int level, int i, int j,
                                             WeightPair wx, WeightPair wy,
                                             Vec2& vPic, Vec2& dv, Mat2& gradV) {
  const real w = wx.w * wy.w;
  const Vec2 grad(wx.dw * wy.w, wx.w * wy.dw);
  const int n = g.index(level, i, j);
  const Vec2 vNew = g.newVelocity(n), v = g.velocity(n);
  vPic += w * vNew;
  dv += w * (vNew - v);
  gradV += Mat2::outer(vNew, grad);
}
#endif

// Grid-stride G2P: each lane keeps its maximum speed across all visited particles.
__global__ void gridToParticlesKernel(DeviceGrid g, Params P, gpu::ParticleSoA particles,
                                      int count, real dt, unsigned long long* maxSpeedBits, bool fusedDt,
                                      const int* liveCount = nullptr, const real* liveDt = nullptr) {
  if (liveCount) count = *liveCount;
  if (liveDt) dt = *liveDt;
  real speed = 0;
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
  gpu::Particle p = particles.load(k);
#if MPM_COMPACT_G2P
  const CompactStencil s = compactStencilFor(g, p);
#else
  const ParticleStencil s = stencilFor(g, p);
#endif
  Vec2 vPic, dv;
  Mat2 gradV;
#if MPM_COMPACT_G2P
  if (s.nx <= 3 && s.ny <= 3) {
    const WeightPair x0 = scalarGimpWeight(p.x.x, s.L, s.dx, s.ix);
    const WeightPair x1 = scalarGimpWeight(p.x.x, s.L, s.dx, s.ix + 1);
    const WeightPair x2 = scalarGimpWeight(p.x.x, s.L, s.dx, s.ix + 2);
    const WeightPair y0 = scalarGimpWeight(p.x.y, s.L, s.dx, s.iy);
    const WeightPair y1 = scalarGimpWeight(p.x.y, s.L, s.dx, s.iy + 1);
    const WeightPair y2 = scalarGimpWeight(p.x.y, s.L, s.dx, s.iy + 2);
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      if (b >= s.ny) continue;
      const WeightPair wy = b == 0 ? y0 : (b == 1 ? y1 : y2);
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        if (a >= s.nx) continue;
        const WeightPair wx = a == 0 ? x0 : (a == 1 ? x1 : x2);
        gatherG2PNode(g, s.level, s.ix + a, s.iy + b, wx, wy, vPic, dv, gradV);
      }
    }
  } else {
    // Preserve the full support, up to kMax nodes per axis.
    for (int b = 0; b < s.ny; ++b) {
      const WeightPair wy = scalarGimpWeight(p.x.y, s.L, s.dx, s.iy + b);
      for (int a = 0; a < s.nx; ++a) {
        const WeightPair wx = scalarGimpWeight(p.x.x, s.L, s.dx, s.ix + a);
        gatherG2PNode(g, s.level, s.ix + a, s.iy + b, wx, wy, vPic, dv, gradV);
      }
    }
  }
#else
  for (int b = 0; b < s.sy.count; b++)
    for (int a = 0; a < s.sx.count; a++) {
      const real w = s.sx.w[a] * s.sy.w[b];
      const Vec2 grad(s.sx.dw[a] * s.sy.w[b], s.sx.w[a] * s.sy.dw[b]);
      const int n = g.index(s.level, s.sx.first + a, s.sy.first + b);
      const Vec2 vNew = g.newVelocity(n), v = g.velocity(n);
      vPic += w * vNew;
      dv += w * (vNew - v);
      gradV += Mat2::outer(vNew, grad);
    }

#endif

  const real alpha = P.flipRatio, margin = 0.5 * P.wall;
  p.v = alpha * (p.v + dv) + (1 - alpha) * vPic;
  p.x += dt * vPic;
  p.J *= (Mat2::identity() + dt * gradV).det();
  p.C = gradV;
  p.x.x = fmin(fmax(p.x.x, margin), 1 - margin);
  p.x.y = fmin(fmax(p.x.y, margin), 1 - margin);
  particles.storeDynamic(k, p);
  if (fusedDt) speed = fmax(speed, hypot(p.v.x, p.v.y));
  }
  // Inactive tail lanes participate with zero, so the whole warp can reduce.
  if (fusedDt) {
    for (int offset = 16; offset > 0; offset >>= 1)
      speed = fmax(speed, __shfl_down_sync(0xffffffffu, speed, offset));
    if ((threadIdx.x & 31) == 0)
      atomicMax(maxSpeedBits, (unsigned long long)__double_as_longlong(speed));
  }
}

// Split into 2x2 children: reuse slot k for child 0 and append the other three.
// Further refinement happens on the next pass.
__device__ void splitOne(DeviceGrid g, gpu::ParticleSoA particles, int k,
                         int* deviceCount, int capacity) {
  const gpu::Particle p = particles.load(k);
  if (p.type >= g.leafLevelAt(p.x)) return;

  const int slot = atomicAdd(deviceCount, 3);
  if (slot + 3 > capacity) return;  // host sees the overflow and throws

  gpu::Particle child = p;
  child.type++;
  child.mass *= 0.25;
  child.vol0 *= 0.25;
  const real q = 0.25 * boxSize(g, p);
  const Vec2 offsets[4] = {{-q, -q}, {q, -q}, {-q, q}, {q, q}};
  for (int c = 0; c < 4; c++) {
    child.x = p.x + offsets[c];
    particles.store(c == 0 ? k : slot + c - 1, child);
  }
}

// All threads must participate, including lanes with no particle.
// Publish their writes before the last block updates the next pass count.
__device__ bool lastBlockDone(unsigned int* completed) {
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(completed, 1u) == gridDim.x - 1;
  __syncthreads();
  return last;
}

__global__ void splitKernel(DeviceGrid g, gpu::ParticleSoA particles, int count, int* deviceCount,
    int capacity, int* passCount = nullptr, unsigned int* completed = nullptr) {
  if (passCount) count = min(*passCount, capacity);
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) splitOne(g, particles, k, deviceCount, capacity);
  if (completed && lastBlockDone(completed) && threadIdx.x == 0) {
    *completed = 0;
    if (*deviceCount > capacity) { deviceCount[1] = 1; *deviceCount = count; }
    *passCount = *deviceCount;
  }
}

// Spreads the low 16 bits of v to the even bit positions.
__device__ unsigned int spreadBits(unsigned int v) {
  v &= 0xFFFF;
  v = (v | (v << 8)) & 0x00FF00FF;
  v = (v | (v << 4)) & 0x0F0F0F0F;
  v = (v | (v << 2)) & 0x33333333;
  v = (v | (v << 1)) & 0x55555555;
  return v;
}

// Sort by size class, then Morton cell order, to keep warp stencil accesses local.
__global__ void sortKeysKernel(DeviceGrid g, gpu::ParticleSoA particles, int count,
                               unsigned long long* keys, int* ids, const int* liveCount = nullptr) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  if (liveCount && k >= *liveCount) { keys[k] = ~0ull; ids[k] = k; return; }
  const int R = g.res(g.finestLevel());
  const int I = min(max(int(particles.x[k] * R), 0), R - 1);
  const int J = min(max(int(particles.y[k] * R), 0), R - 1);
  const unsigned int morton = spreadBits(I) | (spreadBits(J) << 1);
  keys[k] = ((unsigned long long)particles.type[k] << 32) | morton;
  ids[k] = k;
}

// Source and destination must be distinct buffers; the offset appends merged particles.
__global__ void gatherParticlesKernel(gpu::ParticleSoA src, const int* sortedIds,
                                      int count, gpu::ParticleSoA dst, int destinationOffset) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) dst.store(destinationOffset + k, src.load(sortedIds[k]));
}

// Merge key: the particle's level-`type` cell, or noMerge if it is not finer than its
// leaf. Same key as WaterSim::mergeParticles. Also seeds the ids and keep flags.
__global__ void mergeKeysKernel(DeviceGrid g, gpu::ParticleSoA particles, int count,
                                unsigned long long* keys, int* ids, unsigned char* keep, int coordBits,
                                unsigned long long noMerge, const int* liveCount = nullptr) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  if (liveCount && k >= *liveCount) { keys[k] = noMerge; ids[k] = k; keep[k] = 0; return; }
  const int type = particles.type[k];
  const Vec2 x(particles.x[k], particles.y[k]);
  ids[k] = k;
  keep[k] = 1;
  if (type == 0 || type <= g.leafLevelAt(x)) {
    keys[k] = noMerge;
    return;
  }
  const real dx = g.dx(type);
  keys[k] = ((unsigned long long)type << (2 * coordBits)) | ((unsigned long long)(x.x / dx) << coordBits) |
            (unsigned long long)(x.y / dx);
}

// One thread per run of equal keys: merges its particles four at a time, in index order
// (the sort is stable), into one particle of the next coarser type. The merged particle
// goes to merged[sorted position of its first member], keeping the CPU's key order.
__global__ void mergeRunsKernel(gpu::ParticleSoA particles, const unsigned long long* runKeys,
                                const int* runCounts, const int* runOffsets, const int* numRuns,
                                const int* sortedIds, gpu::ParticleSoA merged,
                                unsigned char* mergedFlag, unsigned char* keep, unsigned long long noMerge) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= *numRuns || runKeys[r] == noMerge) return;
  const int first = runOffsets[r];
  for (int s = first; s + 4 <= first + runCounts[r]; s += 4) {
    gpu::Particle m;
    m.type = particles.type[sortedIds[s]] - 1;
    m.J = 0;
    for (int k = s; k < s + 4; k++) {
      const gpu::Particle p = particles.load(sortedIds[k]);
      m.mass += p.mass;
      m.vol0 += p.vol0;
      m.x += p.mass * p.x;
      m.v += p.mass * p.v;
      m.C += p.mass * p.C;
      m.J += p.vol0 * p.J;  // conserve current volume
      keep[sortedIds[k]] = 0;
    }
    m.x = m.x / m.mass;
    m.v = m.v / m.mass;
    m.C = (1 / m.mass) * m.C;
    m.J /= m.vol0;
    merged.store(s, m);
    mergedFlag[s] = 1;
  }
}

__global__ void gatherLiveKernel(gpu::ParticleSoA src, const int* ids, const int* count,
                                 gpu::ParticleSoA dst, const int* offset, int capacity) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < min(*count, capacity)) dst.store((offset ? *offset : 0) + k, src.load(ids[k]));
}

__global__ void finishMergeKernel(int* count, const int* kept, const int* added) {
  *count = *kept + *added;
}

__global__ void copyLiveKernel(gpu::ParticleSoA src, gpu::ParticleSoA dst,
                               const int* count, int capacity) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < min(*count, capacity)) dst.store(k, src.load(k));
}

__global__ void liveSpeedsKernel(gpu::ParticleSoA particles, const int* count,
                                 real* speeds, int capacity) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < capacity) speeds[k] = k < *count ? hypot(particles.vx[k], particles.vy[k]) : 0;
}

__global__ void phaseBeginKernel(unsigned long long* starts, int phase) {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  starts[phase] = now;
}

__global__ void phaseEndKernel(const unsigned long long* starts, real* times, int phase) {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  times[phase] += (now - starts[phase]) * 1e-6;
}

#if CUDART_VERSION >= 12080
__global__ void chooseFrameStepKernel(cudaGraphConditionalHandle choice, cudaGraphConditionalHandle loop,
    gpu::FrameState* frame, const int* overflow, bool finish,
    real* dt, unsigned long long* speedBits, const real* checkedSpeed, bool fused, bool verify,
    real soundSpeed, real cflDx, real viscDt) {
  if (finish) { frame->t += *dt; ++frame->steps; }
  const bool active = frame->t < frame->duration && !frame->error && !*overflow;
  cudaGraphSetConditional(loop, active);
  if (!active) return;
  if (!fused) *speedBits = __double_as_longlong(*checkedSpeed);
  const real speed = __longlong_as_double(*speedBits);
  if (verify && speed != *checkedSpeed) frame->error = 1;
  *dt = fmin(fmin(cflDx / (soundSpeed + speed), viscDt), frame->duration - frame->t);
  if (!isfinite(*dt) || *dt <= 0) frame->error = 2;
  const bool merge = (frame->steps + 1) % kMergeInterval == 0;
  const bool sort = frame->sortInterval > 0 && (frame->steps + 1) % frame->sortInterval == 0;
  cudaGraphSetConditional(choice, int(merge) * 2 + int(sort));
}

cudaGraph_t conditionalBody(cudaGraphNode_t* node, cudaGraph_t graph,
    const cudaGraphNode_t* deps, size_t n, cudaGraphConditionalHandle handle,
    cudaGraphConditionalNodeType type, unsigned size = 1, cudaGraph_t* bodies = nullptr) {
  cudaGraphNodeParams p{};
  p.type = cudaGraphNodeTypeConditional;
  p.conditional.handle = handle; p.conditional.type = type; p.conditional.size = size;
#if CUDART_VERSION >= 13000
  check(cudaGraphAddNode(node, graph, deps, nullptr, n, &p));
#else
  check(cudaGraphAddNode(node, graph, deps, n, &p));
#endif
  if (bodies) std::copy(p.conditional.phGraph_out, p.conditional.phGraph_out + size, bodies);
  return p.conditional.phGraph_out[0];
}
#endif

// Field order must match the host transpose buffers.
constexpr size_t kParticleScalars = 11;
std::array<real*, kParticleScalars> particleFields(const gpu::ParticleSoA& p) {
  return {p.x, p.y, p.vx, p.vy, p.Cxx, p.Cxy, p.Cyx, p.Cyy, p.J, p.mass, p.vol0};
}

void freeParticles(gpu::ParticleSoA& p) noexcept {
  for (real* field : particleFields(p)) cudaFree(field);
  cudaFree(p.type);
  p = {};
}

gpu::ParticleSoA allocateParticles(size_t capacity) {
  gpu::ParticleSoA p;
  try {
    for (real** field : {&p.x, &p.y, &p.vx, &p.vy, &p.Cxx, &p.Cxy, &p.Cyx, &p.Cyy,
                         &p.J, &p.mass, &p.vol0})
      check(cudaMalloc(field, capacity * sizeof(real)));
    check(cudaMalloc(&p.type, capacity * sizeof(int)));
  } catch (...) {
    freeParticles(p);
    throw;
  }
  return p;
}

void uploadParticles(const gpu::ParticleSoA& device, const std::vector<::Particle>& host) {
  const size_t n = host.size();
  if (n == 0) return;
  std::vector<real> scalars(kParticleScalars * n);
  std::vector<int> types(n);
  for (size_t i = 0; i < n; ++i) {
    const ::Particle& p = host[i];
    scalars[0 * n + i] = p.x.x; scalars[1 * n + i] = p.x.y;
    scalars[2 * n + i] = p.v.x; scalars[3 * n + i] = p.v.y;
    scalars[4 * n + i] = p.C.xx; scalars[5 * n + i] = p.C.xy;
    scalars[6 * n + i] = p.C.yx; scalars[7 * n + i] = p.C.yy;
    scalars[8 * n + i] = p.J; scalars[9 * n + i] = p.mass;
    scalars[10 * n + i] = p.vol0; types[i] = p.type;
  }
  const auto fields = particleFields(device);
  for (size_t f = 0; f < fields.size(); ++f)
    check(cudaMemcpy(fields[f], scalars.data() + f * n, n * sizeof(real), cudaMemcpyHostToDevice));
  check(cudaMemcpy(device.type, types.data(), n * sizeof(int), cudaMemcpyHostToDevice));
}

void downloadParticles(const gpu::ParticleSoA& device, std::vector<::Particle>& host) {
  const size_t n = host.size();
  if (n == 0) return;
  std::vector<real> scalars(kParticleScalars * n);
  std::vector<int> types(n);
  const auto fields = particleFields(device);
  for (size_t f = 0; f < fields.size(); ++f)
    check(cudaMemcpy(scalars.data() + f * n, fields[f], n * sizeof(real), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(types.data(), device.type, n * sizeof(int), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) {
    ::Particle& p = host[i];
    p.x = {scalars[0 * n + i], scalars[1 * n + i]};
    p.v = {scalars[2 * n + i], scalars[3 * n + i]};
    p.C = {scalars[4 * n + i], scalars[5 * n + i], scalars[6 * n + i], scalars[7 * n + i]};
    p.J = scalars[8 * n + i]; p.mass = scalars[9 * n + i];
    p.vol0 = scalars[10 * n + i]; p.type = types[i];
  }
}

}  // namespace

// Grid upload

namespace gpu {

DeviceGrid uploadGrid(const AdaptiveGrid& grid) {
  DeviceGrid g;
  g.baseRes = grid.res(0);
  g.numLevels = grid.numLevels();
  g.finestLeafLevel = grid.finestLeafLevel();
  if (g.numLevels > DeviceGrid::kMaxLevels) throw std::runtime_error("Too many grid levels");

  std::vector<unsigned char> kinds;
  for (int l = 0; l < g.numLevels; l++) {
    g.offset[l] = int(kinds.size());
    for (int j = 0; j <= grid.res(l); j++)
      for (int i = 0; i <= grid.res(l); i++) kinds.push_back((unsigned char)grid.kind(l, i, j));
  }
  g.offset[g.numLevels] = int(kinds.size());

  const int R = grid.res(grid.finestLevel());
  std::vector<unsigned char> leaf(size_t(R) * R);
  for (int J = 0; J < R; J++)
    for (int I = 0; I < R; I++)
      leaf[size_t(J) * R + I] = (unsigned char)grid.leafLevelAt(::Vec2((I + 0.5) / R, (J + 0.5) / R));

  try {
    #if MPM_GRID_SOA
    g.stride = (g.nodeCount() + 31) / 32 * 32;
    check(cudaMalloc(&g.fields, g.storageBytes()));
#else
    check(cudaMalloc(&g.nodes, g.storageBytes()));
#endif
    check(cudaMalloc(&g.kinds, kinds.size()));
    check(cudaMalloc(&g.leafLevel, leaf.size()));
    check(cudaMemcpy(g.kinds, kinds.data(), kinds.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(g.leafLevel, leaf.data(), leaf.size(), cudaMemcpyHostToDevice));
  } catch (...) {
    freeGrid(g);
    throw;
  }
  return g;
}

void freeGrid(DeviceGrid& g) {
  cudaFree(g.storage());
  cudaFree(g.kinds);
  cudaFree(g.leafLevel);
  g = DeviceGrid{};
}

}  // namespace gpu

// GpuWaterSim

GpuWaterSim::GpuWaterSim(const AdaptiveGrid& grid, const WaterParams& params, real wallWidth,
                         const std::vector<Particle>& particles)
    : grid_(gpu::uploadGrid(grid)) {
  try {
    params_ = {params.density, params.bulkModulus, params.gamma, params.viscosity,
               {params.gravity.x, params.gravity.y}, params.flipRatio, params.cfl, wallWidth};

    // Each split turns one particle into four, once per level below the coarsest.
    const size_t multiplier = size_t(1) << (2 * (grid_.numLevels - 1));
    if (particles.size() > size_t(std::numeric_limits<int>::max()) / multiplier)
      throw std::runtime_error("Particle capacity exceeds the supported index range");
    count_ = int(particles.size());
    capacity_ = std::max(1, int(particles.size() * multiplier));
    auto bitWidth = [](unsigned v) {
      int bits = 0;
      do { ++bits; v >>= 1; } while (v);
      return bits;
    };
    // Reserve an all-ones key above every valid (type, x, y) tuple.
    mergeCoordBits_ = bitWidth(unsigned(grid_.res(grid_.finestLevel())));
    mergeKeyBits_ = 2 * mergeCoordBits_ + bitWidth(unsigned(grid_.numLevels));
    if (mergeKeyBits_ >= 64) throw std::runtime_error("Merge key exceeds supported bit width");
    noMerge_ = (1ull << mergeKeyBits_) - 1;
    int device = 0, sms = 0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    particleBlocks_ = std::max(1, 2 * sms);
    particles_ = allocateParticles(capacity_);
    check(cudaMalloc(&deviceCount_, sizeof(DeviceScalars)));
    check(cudaMemset(deviceCount_, 0, sizeof(DeviceScalars)));
    maxSpeedBits_ = &reinterpret_cast<DeviceScalars*>(deviceCount_)->maxSpeedBits;
    check(cudaMalloc(&speeds_, size_t(capacity_) * sizeof(real)));
    check(cudaMalloc(&maxSpeed_, sizeof(real)));
    check(cudaMalloc(&dtDevice_, sizeof(real)));
    check(cudaMalloc(&passCount_, sizeof(int)));
    check(cudaMalloc(&blocksDone_, sizeof(unsigned int)));
    check(cudaMemset(blocksDone_, 0, sizeof(unsigned int)));
    check(cudaMalloc(&keptCount_, sizeof(int)));
    check(cudaMallocHost(&scalarsHost_, sizeof(DeviceScalars)));
    check(cudaMallocHost(&dtHost_, sizeof(real)));
    check(cudaStreamCreate(&graphStream_));
    check(cudaMalloc(&frameState_, sizeof(gpu::FrameState)));
    check(cudaMallocHost(&frameHost_, sizeof(gpu::FrameState)));
    check(cudaMalloc(&phaseStarts_, kNumPhases * sizeof(unsigned long long)));
    check(cudaMalloc(&phaseMs_, kNumPhases * sizeof(real)));

    const size_t n = capacity_;
    spare_ = allocateParticles(n);
    merged_ = allocateParticles(n);
    for (unsigned long long** p : {&keys_, &sortedKeys_, &runKeys_})
      check(cudaMalloc(p, n * sizeof(unsigned long long)));
    for (int** p : {&ids_, &sortedIds_, &runCounts_, &runOffsets_})
      check(cudaMalloc(p, n * sizeof(int)));
    check(cudaMalloc(&keep_, n));
    check(cudaMalloc(&mergedFlag_, n));
    check(cudaMalloc(&numRuns_, sizeof(int)));
    check(cudaMalloc(&numSelected_, sizeof(int)));

    // One scratch buffer, sized for the largest CUB call at full capacity.
    size_t bytes = 0;
    auto grow = [&](cudaError_t error) { check(error); scratchBytes_ = std::max(scratchBytes_, bytes); };
    grow(cub::DeviceReduce::Max(nullptr, bytes, speeds_, maxSpeed_, capacity_));
    grow(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys_, sortedKeys_, ids_, sortedIds_,
                                         capacity_));
    grow(cub::DeviceRunLengthEncode::Encode(nullptr, bytes, sortedKeys_, runKeys_, runCounts_,
                                            numRuns_, capacity_));
    grow(cub::DeviceScan::ExclusiveSum(nullptr, bytes, runCounts_, runOffsets_, capacity_));
    grow(cub::DeviceSelect::Flagged(nullptr, bytes, ids_, keep_, sortedIds_, numSelected_,
                                    capacity_));
    check(cudaMalloc(&scratch_, scratchBytes_));

    uploadParticles(particles_, particles);
    check(cudaMemcpy(deviceCount_, &count_, sizeof(int), cudaMemcpyHostToDevice));
  } catch (...) {
    releaseResources();
    throw;
  }
}

GpuWaterSim::~GpuWaterSim() { releaseResources(); }

void GpuWaterSim::releaseResources() noexcept {
  clearGraphs();
  cudaFree(passCount_);
  cudaFree(keptCount_);
  cudaFreeHost(scalarsHost_);
  cudaFree(blocksDone_);
  cudaFree(frameState_); cudaFreeHost(frameHost_);
  cudaFree(phaseStarts_); cudaFree(phaseMs_);
  if (graphStream_) cudaStreamDestroy(graphStream_);
  cudaFreeHost(dtHost_);
  cudaFree(dtDevice_);
  for (PhaseEvents& e : events_) { cudaEventDestroy(e.begin); cudaEventDestroy(e.end); }
  freeParticles(spare_);
  freeParticles(merged_);
  for (void* p : {(void*)keys_, (void*)sortedKeys_,
                  (void*)runKeys_, (void*)ids_, (void*)sortedIds_, (void*)runCounts_,
                  (void*)runOffsets_, (void*)keep_, (void*)mergedFlag_, (void*)numRuns_,
                  (void*)numSelected_})
    cudaFree(p);
  cudaFree(scratch_);
  cudaFree(maxSpeed_);
  cudaFree(speeds_);
  cudaFree(deviceCount_);
  freeParticles(particles_);
  gpu::freeGrid(grid_);
}

void GpuWaterSim::download(std::vector<Particle>& out) const {
  out.resize(count_);
  downloadParticles(particles_, out);
}

// Same formula as WaterSim::stableDt, with the max speed reduced on the GPU.
const char* GpuWaterSim::phaseName(int p) {
  static const char* names[] = {"stable_dt", "clear_grid", "p2g",   "restrict", "update_grid",
                                "prolong",   "g2p",        "split", "merge",    "sort", "grid_graph"};
  return names[p];
}

template <class F>
void GpuWaterSim::timed(Phase phase, F&& f) {
  if (!profile_) { f(); return; }
  if (usedEvents_ == events_.size()) {
    PhaseEvents e{phase, nullptr, nullptr};
    check(cudaEventCreate(&e.begin));
    check(cudaEventCreate(&e.end));
    events_.push_back(e);
  }
  PhaseEvents& e = events_[usedEvents_++];
  e.phase = phase;
  check(cudaEventRecord(e.begin));
  f();
  check(cudaEventRecord(e.end));
}

std::array<double, GpuWaterSim::kNumPhases> GpuWaterSim::takeProfile() {
  auto ms = graphProfileMs_;
  graphProfileMs_.fill(0);
  if (usedEvents_ > 0) check(cudaEventSynchronize(events_[usedEvents_ - 1].end));
  for (size_t i = 0; i < usedEvents_; i++) {
    float t = 0;
    check(cudaEventElapsedTime(&t, events_[i].begin, events_[i].end));
    ms[events_[i].phase] += t;
  }
  usedEvents_ = 0;
  return ms;
}

real GpuWaterSim::maxSpeedSlow() {
  real vmax = 0;
  if (count_ > 0) {
    speedsKernel<<<blocks(count_), kThreads>>>(particles_, count_, speeds_);
    checkLaunch();
    check(cub::DeviceReduce::Max(scratch_, scratchBytes_, speeds_, maxSpeed_, count_));
    check(cudaMemcpy(&vmax, maxSpeed_, sizeof(real), cudaMemcpyDeviceToHost));
  }
  return vmax;
}

real GpuWaterSim::stableDt() {
  const real vmax = fusedDt_ && vmaxValid_ ? vmaxCache_ : maxSpeedSlow();
  if (checkFusedDt_ && fusedDt_ && vmaxValid_ && maxSpeedSlow() != vmax)
    throw std::runtime_error("Fused max speed does not match the independent reduction");
  const real c = std::sqrt(params_.bulkModulus * params_.gamma / params_.density);
  const real dx = grid_.dx(grid_.finestLeafLevel);
  const real dtWave = params_.cfl * dx / (c + vmax);
  const real dtVisc = 0.25 * params_.density * dx * dx / std::max<real>(params_.viscosity, 1e-12);
  return std::min(dtWave, dtVisc);
}

void GpuWaterSim::advance(real frameDt) {
#if CUDART_VERSION >= 12080
  if (useGraph_ && useFrameGraph_ && frameDt > 0) { advanceFrameGraph(frameDt); return; }
#endif
  for (real t = 0; t < frameDt;) {
    real dtStable = 0;
    timed(kStableDt, [&] { dtStable = stableDt(); });
    const real dt = std::min(dtStable, frameDt - t);
    step(dt);
    t += dt;
  }
}

// Same order as WaterSim::step.
void GpuWaterSim::step(real dt) {
  if (useGraph_) { stepGraph(dt); return; }
  clearGraphs();
  timed(kClearGrid, [&] { check(cudaMemset(grid_.storage(), 0, grid_.storageBytes())); });
  timed(kP2G, [&] { particlesToGrid(); });
  {
    timed(kRestrict, [&] { restrictToReal(); });
    timed(kUpdateGrid, [&] { updateGrid(dt); });
    timed(kProlong, [&] { prolongToGhosts(); });
  }
  timed(kG2P, [&] { gridToParticles(dt); });

  timed(kSplit, [&] { splitParticles(); });
  if (++steps_ % kMergeInterval == 0) {
    timed(kMerge, [&] { mergeParticles(); });
    vmaxValid_ = false;  // Merging averages velocities and can change the maximum.
  }
  if (sortInterval_ > 0 && steps_ % sortInterval_ == 0) timed(kSort, [&] { sortParticles(); });
}

void GpuWaterSim::particlesToGrid() {
  if (count_ == 0) return;
  if (tiling_)
    warpParticlesToGridKernel<<<p2gBlocks(count_), kP2GThreads>>>(grid_, params_, particles_, count_, maxSpeedBits_);
  else
    particlesToGridKernel<<<p2gBlocks(count_), kP2GThreads>>>(grid_, params_, particles_, count_, maxSpeedBits_);
  checkLaunch();
}

// Finest to coarsest, so ghosts receiving data from finer ghosts pass it on too.
void GpuWaterSim::restrictToReal(cudaStream_t stream) {
  for (int l = grid_.finestLevel(); l > 0; l--) {
    const int r = grid_.res(l) + 1;
    restrictKernel<<<blocks(r * r), kThreads, 0, stream>>>(grid_, l);
    checkLaunch();
  }
}

void GpuWaterSim::updateGrid(real dt, cudaStream_t stream) {
  updateGridKernel<<<blocks(grid_.nodeCount()), kThreads, 0, stream>>>(
      grid_, params_, dt, stream ? dtDevice_ : nullptr);
  checkLaunch();
}

// Coarsest to finest, so every ghost's parents are already known.
void GpuWaterSim::prolongToGhosts(cudaStream_t stream) {
  for (int l = 1; l <= grid_.finestLevel(); l++) {
    const int r = grid_.res(l) + 1;
    prolongKernel<<<blocks(r * r), kThreads, 0, stream>>>(grid_, l);
    checkLaunch();
  }
}

void GpuWaterSim::clearGraphs() noexcept {
  if (frameExec_) cudaGraphExecDestroy(frameExec_);
  frameExec_ = nullptr;
  for (auto& graph : stepGraphs_) {
    if (graph.exec) cudaGraphExecDestroy(graph.exec);
    for (auto& e : graph.events) { cudaEventDestroy(e.begin); cudaEventDestroy(e.end); }
    graph = {};
  }
}

void GpuWaterSim::refreshGraphs() {
  if (graphTiling_ != tiling_ || graphFused_ != fusedDt_ || graphProfile_ != profile_ ||
      graphCheckFused_ != checkFusedDt_) {
    clearGraphs();
    graphTiling_ = tiling_; graphFused_ = fusedDt_; graphProfile_ = profile_;
    graphCheckFused_ = checkFusedDt_;
  }
}

cudaGraph_t GpuWaterSim::captureStepGraph(bool merge, bool sort, bool frame, StepGraph& cached) {
    // Counts remain on the device. Padded CUB entries sort last and never survive selection.
    auto phase = [&](Phase p, auto work) {
      if (!profile_) { work(); return; }
      if (frame) {
        phaseBeginKernel<<<1, 1, 0, graphStream_>>>(phaseStarts_, p);
        work();
        phaseEndKernel<<<1, 1, 0, graphStream_>>>(phaseStarts_, phaseMs_, p);
        return;
      }
      PhaseEvents e{p, nullptr, nullptr};
      check(cudaEventCreate(&e.begin)); check(cudaEventCreate(&e.end));
      cached.events.push_back(e);
      check(cudaEventRecordWithFlags(e.begin, graphStream_, cudaEventRecordExternal)); work();
      check(cudaEventRecordWithFlags(e.end, graphStream_, cudaEventRecordExternal));
    };
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(graphStream_, cudaStreamCaptureModeGlobal));
    if (!frame) check(cudaMemcpyAsync(dtDevice_, dtHost_, sizeof(real), cudaMemcpyHostToDevice, graphStream_));
    phase(kClearGrid, [&] {
      check(cudaMemsetAsync(grid_.storage(), 0, grid_.storageBytes(), graphStream_));
    });
    phase(kP2G, [&] {
      if (tiling_)
        warpParticlesToGridKernel<<<p2gBlocks(capacity_), kP2GThreads, 0, graphStream_>>>(
          grid_, params_, particles_, capacity_, maxSpeedBits_, deviceCount_);
      else
        particlesToGridKernel<<<p2gBlocks(capacity_), kP2GThreads, 0, graphStream_>>>(
          grid_, params_, particles_, capacity_, maxSpeedBits_, deviceCount_);
    });
    phase(kRestrict, [&] { restrictToReal(graphStream_); });
    phase(kUpdateGrid, [&] { updateGrid(0, graphStream_); });
    phase(kProlong, [&] { prolongToGhosts(graphStream_); });
    phase(kG2P, [&] {
      gridToParticlesKernel<<<particleBlocks_, kG2PThreads, 0, graphStream_>>>(grid_, params_,
        particles_, capacity_, 0, maxSpeedBits_, fusedDt_, deviceCount_, dtDevice_);
    });
    phase(kSplit, [&] {
      if (grid_.numLevels > 1)
        check(cudaMemcpyAsync(passCount_, deviceCount_, sizeof(int), cudaMemcpyDeviceToDevice, graphStream_));
      for (int pass = 0; pass < grid_.numLevels - 1; ++pass) {
        splitKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(
          grid_, particles_, capacity_, deviceCount_, capacity_, passCount_, blocksDone_);
      }
    });
    if (merge) phase(kMerge, [&] {
      mergeKeysKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(
        grid_, particles_, capacity_, keys_, ids_, keep_, mergeCoordBits_, noMerge_, deviceCount_);
      check(cub::DeviceRadixSort::SortPairs(scratch_, scratchBytes_, keys_, sortedKeys_, ids_,
        sortedIds_, capacity_, 0, mergeKeyBits_, graphStream_));
      check(cudaMemsetAsync(runCounts_, 0, capacity_ * sizeof(int), graphStream_));
      check(cub::DeviceRunLengthEncode::Encode(scratch_, scratchBytes_, sortedKeys_, runKeys_,
        runCounts_, numRuns_, capacity_, graphStream_));
      check(cub::DeviceScan::ExclusiveSum(scratch_, scratchBytes_, runCounts_, runOffsets_, capacity_, graphStream_));
      check(cudaMemsetAsync(mergedFlag_, 0, capacity_, graphStream_));
      mergeRunsKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(particles_, runKeys_,
        runCounts_, runOffsets_, numRuns_, sortedIds_, merged_, mergedFlag_, keep_, noMerge_);
      check(cub::DeviceSelect::Flagged(scratch_, scratchBytes_, ids_, keep_, sortedIds_,
        keptCount_, capacity_, graphStream_));
      gatherLiveKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(particles_, sortedIds_,
        keptCount_, spare_, nullptr, capacity_);
      check(cub::DeviceSelect::Flagged(scratch_, scratchBytes_, ids_, mergedFlag_, sortedIds_,
        numSelected_, capacity_, graphStream_));
      gatherLiveKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(merged_, sortedIds_,
        numSelected_, spare_, keptCount_, capacity_);
      finishMergeKernel<<<1, 1, 0, graphStream_>>>(deviceCount_, keptCount_, numSelected_);
      copyLiveKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(spare_, particles_, deviceCount_, capacity_);
      if (fusedDt_) {
        liveSpeedsKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(particles_, deviceCount_, speeds_, capacity_);
        check(cub::DeviceReduce::Max(scratch_, scratchBytes_, speeds_,
          reinterpret_cast<real*>(maxSpeedBits_), capacity_, graphStream_));
      }
    });
    if (sort) phase(kSort, [&] {
      sortKeysKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(
        grid_, particles_, capacity_, keys_, ids_, deviceCount_);
      check(cub::DeviceRadixSort::SortPairs(scratch_, scratchBytes_, keys_, sortedKeys_, ids_,
        sortedIds_, capacity_, 0, 40, graphStream_));
      gatherLiveKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(particles_, sortedIds_,
        deviceCount_, spare_, nullptr, capacity_);
      copyLiveKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(spare_, particles_, deviceCount_, capacity_);
    });
    if (!frame) check(cudaMemcpyAsync(scalarsHost_, deviceCount_, sizeof(DeviceScalars), cudaMemcpyDeviceToHost, graphStream_));
    check(cudaStreamEndCapture(graphStream_, &graph));
    return graph;
}

void GpuWaterSim::stepGraph(real dt) {
  refreshGraphs();
  const bool merge = (steps_ + 1) % kMergeInterval == 0;
  const bool sort = sortInterval_ > 0 && (steps_ + 1) % sortInterval_ == 0;
  auto& cached = stepGraphs_[int(merge) * 2 + int(sort)];
  *dtHost_ = dt;
  if (!cached.exec) {
    cudaGraph_t graph = captureStepGraph(merge, sort, false, cached);
    const auto result = cudaGraphInstantiate(&cached.exec, graph, 0);
    cudaGraphDestroy(graph); check(result);
  }
  check(cudaGraphLaunch(cached.exec, graphStream_));
  check(cudaStreamSynchronize(graphStream_));
  count_ = scalarsHost_->count;
  if (scalarsHost_->overflow || count_ > capacity_) throw std::runtime_error("Particle capacity exceeded in split");
  std::memcpy(&vmaxCache_, &scalarsHost_->maxSpeedBits, sizeof(real));
  vmaxValid_ = fusedDt_;
  ++steps_;
  for (const auto& e : cached.events) {
    float ms; check(cudaEventElapsedTime(&ms, e.begin, e.end)); graphProfileMs_[e.phase] += ms;
  }
}

void GpuWaterSim::buildFrameGraph() {
#if CUDART_VERSION >= 12080
  cudaGraph_t graph;
  check(cudaGraphCreate(&graph, 0));
  cudaGraphConditionalHandle loop, choice;
  check(cudaGraphConditionalHandleCreate(&loop, graph, 1, cudaGraphCondAssignDefault));
  check(cudaGraphConditionalHandleCreate(&choice, graph));
  cudaGraphNode_t loopNode;
  cudaGraph_t body = conditionalBody(&loopNode, graph, nullptr, 0, loop, cudaGraphCondTypeWhile);

  cudaGraph_t prep;
  check(cudaStreamBeginCapture(graphStream_, cudaStreamCaptureModeGlobal));
  if (profile_) phaseBeginKernel<<<1, 1, 0, graphStream_>>>(phaseStarts_, kStableDt);
  if (!fusedDt_ || checkFusedDt_) {
    liveSpeedsKernel<<<blocks(capacity_), kThreads, 0, graphStream_>>>(particles_, deviceCount_, speeds_, capacity_);
    check(cub::DeviceReduce::Max(scratch_, scratchBytes_, speeds_, maxSpeed_, capacity_, graphStream_));
  }
  check(cudaStreamEndCapture(graphStream_, &prep));
  cudaGraphNode_t prepNode;
  check(cudaGraphAddChildGraphNode(&prepNode, graph, nullptr, 0, prep));

  real sound = std::sqrt(params_.bulkModulus * params_.gamma / params_.density);
  real dx = grid_.dx(grid_.finestLeafLevel), cflDx = params_.cfl * dx;
  real visc = .25 * params_.density * dx * dx / std::max<real>(params_.viscosity, 1e-12);
  // Prepare the first step outside the loop; each tail prepares the next step.
  bool finishStep = false;
  int* overflow = deviceCount_ + 1;
  void* args[] = {&choice, &loop, &frameState_, &overflow, &finishStep, &dtDevice_, &maxSpeedBits_, &maxSpeed_,
                  &fusedDt_, &checkFusedDt_, &sound, &cflDx, &visc};
  cudaKernelNodeParams kp{};
  kp.func = (void*)chooseFrameStepKernel; kp.gridDim = dim3(1); kp.blockDim = dim3(1);
  kp.kernelParams = args;
  cudaGraphNode_t chooseNode;
  check(cudaGraphAddKernelNode(&chooseNode, graph, &prepNode, 1, &kp));
#if CUDART_VERSION >= 13000
  check(cudaGraphAddDependencies(graph, &chooseNode, &loopNode, nullptr, 1));
#else
  check(cudaGraphAddDependencies(graph, &chooseNode, &loopNode, 1));
#endif
  cudaGraphNode_t selected;
  cudaGraph_t branches[4];
  conditionalBody(&selected, body, nullptr, 0, choice, cudaGraphCondTypeSwitch, 4, branches);
  for (int i = 0; i < 4; ++i) {
    StepGraph unused;
    cudaGraph_t child = captureStepGraph(i / 2, i % 2, true, unused);
    cudaGraphNode_t first = nullptr;
    if (profile_) {
      int phase = kStableDt;
      void* timingArgs[] = {&phaseStarts_, &phaseMs_, &phase};
      cudaKernelNodeParams timing{};
      timing.func = (void*)phaseEndKernel; timing.gridDim = dim3(1); timing.blockDim = dim3(1);
      timing.kernelParams = timingArgs;
      check(cudaGraphAddKernelNode(&first, branches[i], nullptr, 0, &timing));
    }
    cudaGraphNode_t childNode;
    check(cudaGraphAddChildGraphNode(&childNode, branches[i], first ? &first : nullptr, first ? 1 : 0, child));
    cudaGraphDestroy(child);
  }
  cudaGraphNode_t nextPrep, finish;
  check(cudaGraphAddChildGraphNode(&nextPrep, body, &selected, 1, prep));
  cudaGraphDestroy(prep);
  finishStep = true;
  check(cudaGraphAddKernelNode(&finish, body, &nextPrep, 1, &kp));
  const auto result = cudaGraphInstantiate(&frameExec_, graph, 0);
  cudaGraphDestroy(graph); check(result);
#endif
}

void GpuWaterSim::advanceFrameGraph(real frameDt) {
  refreshGraphs();
  if (!vmaxValid_) {
    const real speed = maxSpeedSlow();
    check(cudaMemcpy(maxSpeedBits_, &speed, sizeof(real), cudaMemcpyHostToDevice));
  }
  *frameHost_ = {0, frameDt, steps_, sortInterval_, 0};
  check(cudaMemcpyAsync(frameState_, frameHost_, sizeof(gpu::FrameState), cudaMemcpyHostToDevice, graphStream_));
  if (profile_) check(cudaMemsetAsync(phaseMs_, 0, kNumPhases * sizeof(real), graphStream_));
  if (!frameExec_) buildFrameGraph();
  check(cudaGraphLaunch(frameExec_, graphStream_));
  check(cudaMemcpyAsync(frameHost_, frameState_, sizeof(gpu::FrameState), cudaMemcpyDeviceToHost, graphStream_));
  check(cudaMemcpyAsync(scalarsHost_, deviceCount_, sizeof(DeviceScalars), cudaMemcpyDeviceToHost, graphStream_));
  check(cudaStreamSynchronize(graphStream_));
  if (scalarsHost_->overflow) throw std::runtime_error("Particle capacity exceeded in split");
  if (frameHost_->error) throw std::runtime_error("Frame graph time-step/reduction validation failed");
  steps_ = frameHost_->steps; count_ = scalarsHost_->count;
  std::memcpy(&vmaxCache_, &scalarsHost_->maxSpeedBits, sizeof(real));
  vmaxValid_ = fusedDt_;
  if (profile_) {
    std::array<real, kNumPhases> times;
    check(cudaMemcpy(times.data(), phaseMs_, sizeof(times), cudaMemcpyDeviceToHost));
    for (int p = 0; p < kNumPhases; ++p) graphProfileMs_[p] += times[p];
  }
}

void GpuWaterSim::gridToParticles(real dt) {
  if (count_ == 0) return;
  gridToParticlesKernel<<<std::min((count_ + kG2PThreads - 1) / kG2PThreads, particleBlocks_), kG2PThreads>>>(grid_, params_, particles_, count_, dt, maxSpeedBits_, fusedDt_);
  checkLaunch();
}

void GpuWaterSim::fetchScalars() {
  if (!fusedDt_) {
    check(cudaMemcpy(&count_, deviceCount_, sizeof(int), cudaMemcpyDeviceToHost));
    return;
  }
  DeviceScalars s;
  check(cudaMemcpy(&s, deviceCount_, sizeof(s), cudaMemcpyDeviceToHost));
  count_ = s.count;
  std::memcpy(&vmaxCache_, &s.maxSpeedBits, sizeof(vmaxCache_));
  vmaxValid_ = true;  // Splitting copies velocities; it does not change their maximum.
}

// Repeat until no particle needs refinement (at most numLevels - 1 passes).
void GpuWaterSim::splitParticles() {
  if (count_ == 0) return;
  if (grid_.numLevels <= 1 && fusedDt_) fetchScalars();
  for (int pass = 0; pass < grid_.numLevels - 1; pass++) {
    const int before = count_;
    splitKernel<<<blocks(count_), kThreads>>>(grid_, particles_, count_, deviceCount_, capacity_);
    checkLaunch();
    fetchScalars();
    if (count_ > capacity_) throw std::runtime_error("Particle capacity exceeded in split");
    if (count_ == before) break;
  }
}

// Merge groups of four using a stable cell-key sort. Append in key order to
// preserve the CPU particle ordering.
void GpuWaterSim::mergeParticles() {
  if (count_ == 0) return;
  const int n = count_;
  mergeKeysKernel<<<blocks(n), kThreads>>>(grid_, particles_, n, keys_, ids_, keep_, mergeCoordBits_, noMerge_);
  checkLaunch();
  check(cub::DeviceRadixSort::SortPairs(scratch_, scratchBytes_, keys_, sortedKeys_, ids_,
                                        sortedIds_, n, 0, mergeKeyBits_));
  check(cub::DeviceRunLengthEncode::Encode(scratch_, scratchBytes_, sortedKeys_, runKeys_,
                                           runCounts_, numRuns_, n));
  check(cub::DeviceScan::ExclusiveSum(scratch_, scratchBytes_, runCounts_, runOffsets_, n));

  check(cudaMemset(mergedFlag_, 0, n));
  mergeRunsKernel<<<blocks(n), kThreads>>>(particles_, runKeys_, runCounts_, runOffsets_,
                                           numRuns_, sortedIds_, merged_, mergedFlag_, keep_, noMerge_);
  checkLaunch();

  // Reuse sortedIds_ after mergeRunsKernel; ids_ remains the original 0..n-1.
  // Gather survivors before reusing sortedIds_ for merged particles.
  int kept = 0, added = 0;
  check(cub::DeviceSelect::Flagged(scratch_, scratchBytes_, ids_, keep_, sortedIds_,
                                   numSelected_, n));
  check(cudaMemcpy(&kept, numSelected_, sizeof(int), cudaMemcpyDeviceToHost));
  if (kept > 0) {
    gatherParticlesKernel<<<blocks(kept), kThreads>>>(particles_, sortedIds_, kept, spare_, 0);
    checkLaunch();
  }
  check(cub::DeviceSelect::Flagged(scratch_, scratchBytes_, ids_, mergedFlag_, sortedIds_,
                                   numSelected_, n));
  check(cudaMemcpy(&added, numSelected_, sizeof(int), cudaMemcpyDeviceToHost));
  if (added > 0) {
    gatherParticlesKernel<<<blocks(added), kThreads>>>(merged_, sortedIds_, added, spare_, kept);
    checkLaunch();
  }

  std::swap(particles_, spare_);
  count_ = kept + added;
  check(cudaMemcpy(deviceCount_, &count_, sizeof(int), cudaMemcpyHostToDevice));
}

// Reorders the particle array by (size class, Z-order of cell) so P2G/G2P read and
// scatter coherently. Physics does not depend on particle order.
void GpuWaterSim::sortParticles() {
  if (count_ == 0) return;
  const int n = count_;
  sortKeysKernel<<<blocks(n), kThreads>>>(grid_, particles_, n, keys_, ids_);
  checkLaunch();
  const int keyBits = 32 + 8;  // 32 Morton bits plus the size class
  check(cub::DeviceRadixSort::SortPairs(scratch_, scratchBytes_, keys_, sortedKeys_, ids_,
                                        sortedIds_, n, 0, keyBits));
  gatherParticlesKernel<<<blocks(n), kThreads>>>(particles_, sortedIds_, n, spare_, 0);
  checkLaunch();
  std::swap(particles_, spare_);
}
