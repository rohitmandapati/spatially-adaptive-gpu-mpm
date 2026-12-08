#include "water_sim.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include "gimp.cuh"

using gpu::check;

static_assert(sizeof(gpu::Particle) == sizeof(Particle) &&
                  offsetof(gpu::Particle, type) == offsetof(Particle, type),
              "gpu::Particle must match the CPU Particle layout");
static_assert(sizeof(gpu::Node) == sizeof(GridNode), "gpu::Node must match GridNode");

namespace {

constexpr int kThreads = 256;
constexpr int kMergeInterval = 20;  // steps between merge passes, as on the CPU

int blocks(int n) { return (n + kThreads - 1) / kThreads; }

void checkLaunch() { check(cudaGetLastError()); }

using gpu::DeviceGrid;
using gpu::Mat2;
using gpu::Node;
using gpu::Params;
using gpu::Stencil1D;
using gpu::Vec2;
using gpu::real;

// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Kernels, one per CPU loop; each names the CPU function it ports.

__device__ void atomicAddVec(Vec2* a, const Vec2& b) {
  atomicAdd(&a->x, b.x);
  atomicAdd(&a->y, b.y);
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

__global__ void speedsKernel(const gpu::Particle* particles, int count, real* speeds) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  speeds[k] = hypot(particles[k].v.x, particles[k].v.y);
}

// One thread per particle; scatter m, mv, f with atomicAdd. (WaterSim::particlesToGrid)
__global__ void particlesToGridKernel(DeviceGrid g, Params P, const gpu::Particle* particles,
                                      int count, unsigned long long* maxSpeedBits) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k == 0) *maxSpeedBits = 0;  // reset for this step's G2P (stream order: P2G runs first)
  if (k >= count) return;
  const gpu::Particle p = particles[k];
  const ParticleStencil s = stencilFor(g, p);
  const Mat2 stress = Mat2::identity(-pressure(P, p.J)) + P.viscosity * (p.C + p.C.transpose());
  const Mat2 volStress = (p.vol0 * p.J) * stress;

  for (int b = 0; b < s.sy.count; b++)
    for (int a = 0; a < s.sx.count; a++) {
      const real w = s.sx.w[a] * s.sy.w[b];
      const Vec2 grad(s.sx.dw[a] * s.sy.w[b], s.sx.w[a] * s.sy.dw[b]);
      Node& n = g.node(s.level, s.sx.first + a, s.sy.first + b);
      atomicAdd(&n.m, w * p.mass);
      atomicAddVec(&n.mv, (w * p.mass) * p.v);
      atomicAddVec(&n.f, (volStress * grad) * -1.0);
    }
}

// Trace only: print the first few real nodes whose new velocity is implausibly large.
__device__ int traceBudget = 20;
__global__ void traceNodesKernel(DeviceGrid g, real dt, int step) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= g.nodeCount() || g.kinds[n] != gpu::Real) return;
  const Node& node = g.nodes[n];
  if (node.m <= 0) return;
  const real speed = sqrt(node.vNew.x * node.vNew.x + node.vNew.y * node.vNew.y);
  if (speed < 5000 || atomicSub(&traceBudget, 1) <= 0) return;
  int l = 0;
  while (n >= g.offset[l + 1]) l++;
  const int r = g.res(l) + 1, local = n - g.offset[l];
  printf("node step %d level %d i %d j %d m %.3e |mv| %.3e |f| %.3e |f/m| %.3e |vNew| %.3e dt %.3e\n",
         step, l, local % r, local / r, node.m, sqrt(node.mv.x * node.mv.x + node.mv.y * node.mv.y),
         sqrt(node.f.x * node.f.x + node.f.y * node.f.y),
         sqrt(node.f.x * node.f.x + node.f.y * node.f.y) / node.m, speed, dt);
}

// One thread per node of level l (l > 0); ghosts push m, mv, f to level l-1 with atomicAdd.
// (AdaptiveGrid::restrictToReal)
__global__ void restrictKernel(DeviceGrid g, int l) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = g.res(l) + 1;
  if (n >= r * r) return;
  const int i = n % r, j = n / r;
  if (g.kind(l, i, j) != gpu::Ghost) return;
  const Node c = g.node(l, i, j);
  if (c.m == 0) return;
  int pi[2], pj[2];
  real wi[2], wj[2];
  const int ni = parents1D(i, pi, wi), nj = parents1D(j, pj, wj);
  for (int b = 0; b < nj; b++)
    for (int a = 0; a < ni; a++) {
      Node& p = g.node(l - 1, pi[a], pj[b]);
      const real w = wi[a] * wj[b];
      atomicAdd(&p.m, w * c.m);
      atomicAddVec(&p.mv, w * c.mv);
      atomicAddVec(&p.f, w * c.f);
    }
}

// One thread per node of all levels; real nodes only. (WaterSim::updateGrid)
__global__ void updateGridKernel(DeviceGrid g, Params P, const real* dtDevice) {
  const real dt = *dtDevice;  // set by a copy before the step (it varies from step to step)
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= g.nodeCount()) return;
  if (g.kinds[n] != gpu::Real) return;
  Node& node = g.nodes[n];
  if (node.m <= P.massCutoff) return;  // massCutoff is 0 unless --mass-cutoff (CPU: m <= 0)

  int l = 0;
  while (n >= g.offset[l + 1]) l++;
  const int r = g.res(l) + 1, local = n - g.offset[l];
  const int i = local % r, j = local / r;

  node.v = node.mv / node.m;
  Vec2 v = node.v + dt * (node.f / node.m + P.gravity);

  const Vec2 x = Vec2(i, j) * g.dx(l);
  if (scene::isSolid(x.x, x.y)) v = Vec2();             // sticky obstacle
  if (x.x < P.wall || x.x > 1 - P.wall) v.x = 0;        // slip tank walls
  if (x.y < P.wall || x.y > 1 - P.wall) v.y = 0;
  node.vNew = v;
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
      const Node& p = g.node(l - 1, pi[a], pj[b]);
      const real w = wi[a] * wj[b];
      v += w * p.v;
      vNew += w * p.vNew;
    }
  Node& c = g.node(l, i, j);
  c.v = v;
  c.vNew = vNew;
}

// One thread per particle; gathers from the grid, no atomics. (WaterSim::gridToParticles)
// Also reduces the max particle speed |v| (non-negative doubles order like their bit
// patterns, so atomicMax on the bits is an exact max) for the next step's dt.
__global__ void gridToParticlesKernel(DeviceGrid g, Params P, gpu::Particle* particles,
                                      int count, real dt, unsigned long long* maxSpeedBits) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  real speed = 0;
  if (k < count) {
  gpu::Particle p = particles[k];
  const ParticleStencil s = stencilFor(g, p);
  Vec2 vPic, dv;
  Mat2 gradV;
  for (int b = 0; b < s.sy.count; b++)
    for (int a = 0; a < s.sx.count; a++) {
      const real w = s.sx.w[a] * s.sy.w[b];
      const Vec2 grad(s.sx.dw[a] * s.sy.w[b], s.sx.w[a] * s.sy.dw[b]);
      const Node& n = g.node(s.level, s.sx.first + a, s.sy.first + b);
      vPic += w * n.vNew;
      dv += w * (n.vNew - n.v);
      gradV += Mat2::outer(n.vNew, grad);
    }

  const real alpha = P.flipRatio, margin = 0.5 * P.wall;
  p.v = alpha * (p.v + dv) + (1 - alpha) * vPic;
  p.x += dt * vPic;
  p.J *= (Mat2::identity() + dt * gradV).det();
  p.C = gradV;
  p.x.x = fmin(fmax(p.x.x, margin), 1 - margin);
  p.x.y = fmin(fmax(p.x.y, margin), 1 - margin);
  particles[k] = p;
  speed = hypot(p.v.x, p.v.y);
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    speed = fmax(speed, __shfl_down_sync(0xffffffffu, speed, offset));
  if ((threadIdx.x & 31) == 0)
    atomicMax(maxSpeedBits, (unsigned long long)__double_as_longlong(speed));
}

// One thread per particle; a particle coarser than its leaf becomes 2x2 children tiling
// its box. Child 0 takes slot k, the rest are appended with atomicAdd(count, 3). Children
// still too coarse are split by the next pass. (WaterSim::splitParticles)
__global__ void splitKernel(DeviceGrid g, gpu::Particle* particles, int count, int* deviceCount,
                            int capacity) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const gpu::Particle p = particles[k];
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
    particles[c == 0 ? k : slot + c - 1] = child;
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

// Sort key: size class in the high bits, Z-order of the particle's finest-level cell
// below. Particles of one class are contiguous, and within a class neighbours in memory
// are neighbours in space, so a warp touches few grid nodes and one stencil level.
__global__ void sortKeysKernel(DeviceGrid g, const gpu::Particle* particles, int count,
                               unsigned long long* keys, int* ids) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const gpu::Particle& p = particles[k];
  const int R = g.res(g.finestLevel());
  const int I = min(max(int(p.x.x * R), 0), R - 1);
  const int J = min(max(int(p.x.y * R), 0), R - 1);
  const unsigned int morton = spreadBits(I) | (spreadBits(J) << 1);
  keys[k] = ((unsigned long long)p.type << 32) | morton;
  ids[k] = k;
}

__global__ void gatherParticlesKernel(const gpu::Particle* src, const int* sortedIds, int count,
                                      gpu::Particle* dst) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) dst[k] = src[sortedIds[k]];
}

constexpr unsigned long long kNoMerge = ~0ull;

// Merge key: the particle's level-`type` cell, or kNoMerge if it is not finer than its
// leaf. Same key as WaterSim::mergeParticles. Also seeds the ids and keep flags.
__global__ void mergeKeysKernel(DeviceGrid g, const gpu::Particle* particles, int count,
                                unsigned long long* keys, int* ids, unsigned char* keep) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const gpu::Particle& p = particles[k];
  ids[k] = k;
  keep[k] = 1;
  if (p.type == 0 || p.type <= g.leafLevelAt(p.x)) {
    keys[k] = kNoMerge;
    return;
  }
  const real dx = g.dx(p.type);
  keys[k] = ((unsigned long long)p.type << 48) | ((unsigned long long)(p.x.x / dx) << 24) |
            (unsigned long long)(p.x.y / dx);
}

// One thread per run of equal keys: merges its particles four at a time, in index order
// (the sort is stable), into one particle of the next coarser type. The merged particle
// goes to merged[sorted position of its first member], keeping the CPU's key order.
__global__ void mergeRunsKernel(const gpu::Particle* particles, const unsigned long long* runKeys,
                                const int* runCounts, const int* runOffsets, const int* numRuns,
                                const int* sortedIds, gpu::Particle* merged,
                                unsigned char* mergedFlag, unsigned char* keep) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= *numRuns || runKeys[r] == kNoMerge) return;
  const int first = runOffsets[r];
  for (int s = first; s + 4 <= first + runCounts[r]; s += 4) {
    gpu::Particle m;
    m.type = particles[sortedIds[s]].type - 1;
    m.J = 0;
    for (int k = s; k < s + 4; k++) {
      const gpu::Particle& p = particles[sortedIds[k]];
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
    merged[s] = m;
    mergedFlag[s] = 1;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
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

  check(cudaMalloc(&g.nodes, kinds.size() * sizeof(Node)));
  check(cudaMalloc(&g.kinds, kinds.size()));
  check(cudaMalloc(&g.leafLevel, leaf.size()));
  check(cudaMemcpy(g.kinds, kinds.data(), kinds.size(), cudaMemcpyHostToDevice));
  check(cudaMemcpy(g.leafLevel, leaf.data(), leaf.size(), cudaMemcpyHostToDevice));
  return g;
}

void freeGrid(DeviceGrid& g) {
  cudaFree(g.nodes);
  cudaFree(g.kinds);
  cudaFree(g.leafLevel);
  g = DeviceGrid{};
}

}  // namespace gpu

// ---------------------------------------------------------------------------
// GpuWaterSim

GpuWaterSim::GpuWaterSim(const AdaptiveGrid& grid, const WaterParams& params, real wallWidth,
                         const std::vector<Particle>& particles)
    : grid_(gpu::uploadGrid(grid)) {
  params_ = {params.density, params.bulkModulus, params.gamma, params.viscosity,
             {params.gravity.x, params.gravity.y}, params.flipRatio, params.cfl, wallWidth};

  count_ = int(particles.size());
  // Each split turns one particle into four, once per level below the coarsest.
  capacity_ = std::max(1, count_ << (2 * (grid_.numLevels - 1)));
  check(cudaMalloc(&particles_, size_t(capacity_) * sizeof(gpu::Particle)));
  check(cudaMalloc(&deviceCount_, sizeof(DeviceScalars)));
  maxSpeedBits_ = &reinterpret_cast<DeviceScalars*>(deviceCount_)->maxSpeedBits;
  check(cudaMalloc(&speeds_, size_t(capacity_) * sizeof(real)));
  check(cudaMalloc(&maxSpeed_, sizeof(real)));
  check(cudaMalloc(&dtDevice_, sizeof(real)));
  check(cudaMallocHost(&dtHost_, sizeof(real)));
  check(cudaStreamCreate(&stream_));

  const size_t n = capacity_;
  check(cudaMalloc(&spare_, n * sizeof(gpu::Particle)));
  check(cudaMalloc(&merged_, n * sizeof(gpu::Particle)));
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
  grow(cub::DeviceSelect::Flagged(nullptr, bytes, particles_, keep_, spare_, numSelected_,
                                  capacity_));
  check(cudaMalloc(&scratch_, scratchBytes_));

  check(cudaMemcpy(particles_, particles.data(), count_ * sizeof(gpu::Particle),
                   cudaMemcpyHostToDevice));
  check(cudaMemcpy(deviceCount_, &count_, sizeof(int), cudaMemcpyHostToDevice));
}

GpuWaterSim::~GpuWaterSim() {
  for (PhaseEvents& e : events_) { cudaEventDestroy(e.begin); cudaEventDestroy(e.end); }
  for (void* p : {(void*)spare_, (void*)merged_, (void*)keys_, (void*)sortedKeys_,
                  (void*)runKeys_, (void*)ids_, (void*)sortedIds_, (void*)runCounts_,
                  (void*)runOffsets_, (void*)keep_, (void*)mergedFlag_, (void*)numRuns_,
                  (void*)numSelected_})
    cudaFree(p);
  cudaFree(scratch_);
  if (graphExec_) cudaGraphExecDestroy(graphExec_);
  cudaStreamDestroy(stream_);
  cudaFreeHost(dtHost_);
  cudaFree(dtDevice_);
  cudaFree(maxSpeed_);
  cudaFree(speeds_);
  cudaFree(deviceCount_);
  cudaFree(particles_);
  gpu::freeGrid(grid_);
}

void GpuWaterSim::download(std::vector<Particle>& out) const {
  out.resize(count_);
  check(cudaMemcpy(out.data(), particles_, count_ * sizeof(gpu::Particle),
                   cudaMemcpyDeviceToHost));
}

// Same formula as WaterSim::stableDt, with the max speed reduced on the GPU.
const char* GpuWaterSim::phaseName(int p) {
  static const char* names[] = {"stable_dt", "clear_grid", "p2g",   "restrict", "update_grid",
                                "prolong",   "g2p",        "split", "merge",    "sort"};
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
  std::array<double, kNumPhases> ms{};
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
  real vmax = 0;
  if (fusedDt_ && vmaxValid_) {
    vmax = vmaxCache_;
    if (trace_) {  // exactness check against the separate reduction
      const real slow = maxSpeedSlow();
      if (slow != vmax)
        std::fprintf(stderr, "VMAX MISMATCH step %d fused %.17g slow %.17g\n", steps_, double(vmax),
                     double(slow));
    }
  } else if (count_ > 0) {
    vmax = maxSpeedSlow();
  }
  const real c = std::sqrt(params_.bulkModulus * params_.gamma / params_.density);
  const real dx = grid_.dx(grid_.finestLeafLevel);
  const real dtWave = params_.cfl * dx / (c + vmax);
  const real dtVisc = 0.25 * params_.density * dx * dx / std::max<real>(params_.viscosity, 1e-12);
  if (trace_)
    std::fprintf(stderr, "dt step %d vmax %.6g dtWave %.6g dtVisc %.6g count %d\n", steps_, double(vmax),
                 double(dtWave), double(dtVisc), count_);
  return std::min(dtWave, dtVisc);
}

void GpuWaterSim::advance(real frameDt) {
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
  timed(kClearGrid, [&] { check(cudaMemset(grid_.nodes, 0, grid_.nodeCount() * sizeof(Node))); });
  timed(kP2G, [&] { particlesToGrid(); });
  uploadDt(dt);
  if (useGraph_ && !profile_ && !trace_) {
    gridSegmentGraph();  // stream_ is a blocking stream, so it orders with the default stream
  } else {
    timed(kRestrict, [&] { restrictToReal(0); });
    timed(kUpdateGrid, [&] { updateGrid(dt, 0); });
    timed(kProlong, [&] { prolongToGhosts(0); });
  }
  timed(kG2P, [&] { gridToParticles(dt); });

  timed(kSplit, [&] { splitParticles(); });
  if (trace_) std::fprintf(stderr, "split-done step %d count %d\n", steps_, count_);
  if (++steps_ % kMergeInterval == 0) {
    timed(kMerge, [&] { mergeParticles(); });
    vmaxValid_ = false;  // merging averages velocities, so the max can change
  }
  if (sortInterval_ > 0 && steps_ % sortInterval_ == 0) timed(kSort, [&] { sortParticles(); });
}

void GpuWaterSim::particlesToGrid() {
  particlesToGridKernel<<<blocks(count_), kThreads>>>(grid_, params_, particles_, count_,
                                                        maxSpeedBits_);
  checkLaunch();
}

// Finest to coarsest, so ghosts receiving data from finer ghosts pass it on too.
void GpuWaterSim::restrictToReal(cudaStream_t s) {
  for (int l = grid_.finestLevel(); l > 0; l--) {
    const int r = grid_.res(l) + 1;
    restrictKernel<<<blocks(r * r), kThreads, 0, s>>>(grid_, l);
    checkLaunch();
  }
}

void GpuWaterSim::uploadDt(real dt) {
  *dtHost_ = dt;  // pinned; the next step only rewrites it after this step's sync
  check(cudaMemcpyAsync(dtDevice_, dtHost_, sizeof(real), cudaMemcpyHostToDevice, 0));
}

void GpuWaterSim::updateGrid(real dt, cudaStream_t s) {
  updateGridKernel<<<blocks(grid_.nodeCount()), kThreads, 0, s>>>(grid_, params_, dtDevice_);
  checkLaunch();
  if (trace_) {
    traceNodesKernel<<<blocks(grid_.nodeCount()), kThreads>>>(grid_, dt, steps_);
    checkLaunch();
  }
}

// Coarsest to finest, so every ghost's parents are already known.
void GpuWaterSim::prolongToGhosts(cudaStream_t s) {
  for (int l = 1; l <= grid_.finestLevel(); l++) {
    const int r = grid_.res(l) + 1;
    prolongKernel<<<blocks(r * r), kThreads, 0, s>>>(grid_, l);
    checkLaunch();
  }
}

// restrict -> grid update -> prolong never changes shape (the grid is fixed), so it is
// captured once and replayed with one launch per step. dt comes from device memory.
void GpuWaterSim::gridSegmentGraph() {
  if (!graphExec_) {
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
    restrictToReal(stream_);
    updateGrid(0, stream_);
    prolongToGhosts(stream_);
    check(cudaStreamEndCapture(stream_, &graph));
    check(cudaGraphInstantiate(&graphExec_, graph, 0));
    check(cudaGraphDestroy(graph));
  }
  check(cudaGraphLaunch(graphExec_, stream_));
}

void GpuWaterSim::gridToParticles(real dt) {
  gridToParticlesKernel<<<blocks(count_), kThreads>>>(grid_, params_, particles_, count_, dt,
                                                        maxSpeedBits_);
  checkLaunch();
}

// Each pass splits every particle coarser than its leaf once; a particle can need up to
// numLevels - 1 splits, so repeat until a pass splits nothing (the CPU re-examines
// child 0 in place instead).
void GpuWaterSim::fetchScalars() {
  DeviceScalars s;
  check(cudaMemcpy(&s, deviceCount_, sizeof(s), cudaMemcpyDeviceToHost));
  count_ = s.count;
  std::memcpy(&vmaxCache_, &s.maxSpeedBits, sizeof(vmaxCache_));
  vmaxValid_ = true;  // G2P ran this step and split copies velocities, so the max is unchanged
}

void GpuWaterSim::splitParticles() {
  if (grid_.numLevels <= 1) fetchScalars();
  for (int pass = 0; pass < grid_.numLevels - 1; pass++) {
    const int before = count_;
    splitKernel<<<blocks(count_), kThreads>>>(grid_, particles_, count_, deviceCount_, capacity_);
    checkLaunch();
    fetchScalars();
    if (count_ > capacity_) throw std::runtime_error("Particle capacity exceeded in split");
    if (count_ == before) break;
  }
}

// Particles finer than their leaf merge four at a time into one coarser particle.
// (WaterSim::mergeParticles) Groups are found by sorting on the cell key; the sort is
// stable and merged particles are appended in key order, so the resulting particle
// array has the same order as the CPU's.
void GpuWaterSim::mergeParticles() {
  if (count_ == 0) return;
  const int n = count_;
  mergeKeysKernel<<<blocks(n), kThreads>>>(grid_, particles_, n, keys_, ids_, keep_);
  checkLaunch();
  check(cub::DeviceRadixSort::SortPairs(scratch_, scratchBytes_, keys_, sortedKeys_, ids_,
                                        sortedIds_, n));
  check(cub::DeviceRunLengthEncode::Encode(scratch_, scratchBytes_, sortedKeys_, runKeys_,
                                           runCounts_, numRuns_, n));
  check(cub::DeviceScan::ExclusiveSum(scratch_, scratchBytes_, runCounts_, runOffsets_, n));

  check(cudaMemset(mergedFlag_, 0, n));
  mergeRunsKernel<<<blocks(n), kThreads>>>(particles_, runKeys_, runCounts_, runOffsets_,
                                           numRuns_, sortedIds_, merged_, mergedFlag_, keep_);
  checkLaunch();

  // Survivors first, then the merged particles.
  int kept = 0, added = 0;
  check(cub::DeviceSelect::Flagged(scratch_, scratchBytes_, particles_, keep_, spare_,
                                   numSelected_, n));
  check(cudaMemcpy(&kept, numSelected_, sizeof(int), cudaMemcpyDeviceToHost));
  check(cub::DeviceSelect::Flagged(scratch_, scratchBytes_, merged_, mergedFlag_, spare_ + kept,
                                   numSelected_, n));
  check(cudaMemcpy(&added, numSelected_, sizeof(int), cudaMemcpyDeviceToHost));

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
  gatherParticlesKernel<<<blocks(n), kThreads>>>(particles_, sortedIds_, n, spare_);
  checkLaunch();
  std::swap(particles_, spare_);
}
