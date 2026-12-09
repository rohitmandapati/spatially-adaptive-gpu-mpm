#include "water_sim.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include "gimp.cuh"

using gpu::check;
using gpu::StepState;

// WHILE / IF conditional graph nodes arrived in CUDA 12.4.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
#define SA_GIMP_HAVE_CONDITIONAL_GRAPHS 1
#else
#define SA_GIMP_HAVE_CONDITIONAL_GRAPHS 0
#endif
using gpu::ScopedStage;
using gpu::Stage;

static_assert(sizeof(gpu::Particle) == sizeof(Particle) &&
                  offsetof(gpu::Particle, type) == offsetof(Particle, type),
              "gpu::Particle must match the CPU Particle layout");
static_assert(sizeof(gpu::Node) == sizeof(GridNode), "gpu::Node must match GridNode");

namespace {

constexpr int kThreads = 256;
constexpr int kMergeInterval = 20;  // steps between merge passes, as on the CPU

// P2G and G2P are latency bound and the scene has only a few thousand particles: with 256
// threads per block they ran on about 12 of the V100's 80 SMs. Smaller blocks spread the
// same particles over more SMs. These two kernels loop over particles (grid stride) with a
// grid of kParticleBlocksPerSM blocks per SM, so they cover any count up to capacity
// without launching hundreds of empty blocks.
constexpr int kParticleThreads = 64;
constexpr int kParticleBlocksPerSM = 2;

int blocks(int n) { return (n + kThreads - 1) / kThreads; }

int bitWidth(unsigned v) {
  int b = 0;
  while (v >> b) b++;
  return b;
}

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

// ---------------------------------------------------------------------------
// Step-state kernels. These replace the host's bookkeeping (dt, frame time, particle
// count, step counter) so that a frame never reads anything back.

// Last-block-done: every thread of every block must call it once, after its work. Returns
// true in the block that finishes last; that block sees all other blocks' writes and
// atomics, so it can finish the kernel's bookkeeping without a separate one-thread kernel.
// The caller's thread 0 must reset blocksDone to 0.
__device__ bool lastBlockDone(unsigned int* blocksDone) {
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(blocksDone, 1u) == gridDim.x - 1;
  __syncthreads();
  return last;
}

// t = 0 for a new frame. Runs before the frame's first substep.
__global__ void beginFrameKernel(StepState* s, real frameDt) {
  s->t = 0;
  s->frameDt = frameDt;
  s->vmaxBits = 0;
}

// Max |v| over live particles, then dt. Warp shuffles, then one atomicMax per block on the
// bit pattern of the (non-negative) double, which orders like the value itself; the last
// block to finish computes dt = min(stable dt, time left in the frame), the same
// arithmetic as WaterSim::stableDt and the CPU frame loop, and resets vmaxBits. Replaces
// the speeds kernel + CUB DeviceReduce::Max + copy to the host + host dt.
__global__ void maxSpeedKernel(const gpu::Particle* particles, StepState* s, real soundSpeed,
                               real cflDx, real dtVisc) {
  __shared__ real warpMax[kThreads / 32];
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  real v = 0;
  if (k < s->count) v = hypot(particles[k].v.x, particles[k].v.y);
  for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_down_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) warpMax[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = threadIdx.x < blockDim.x / 32 ? warpMax[threadIdx.x] : 0;
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_down_sync(0xffffffffu, v, o));
    if (threadIdx.x == 0 && v > 0)
      atomicMax(&s->vmaxBits, (unsigned long long)__double_as_longlong(v));
  }
  if (lastBlockDone(&s->blocksDone) && threadIdx.x == 0) {
    s->blocksDone = 0;
    const real vmax = __longlong_as_double((long long)atomicExch(&s->vmaxBits, 0ull));
    const real dtWave = cflDx / (soundSpeed + vmax);
    s->dt = fmin(fmin(dtWave, dtVisc), s->frameDt - s->t);
  }
}

// End of a substep: advance the frame time and the step counter. The last split pass does
// this itself; this kernel is only used when the grid has one level (no split passes).
__device__ void endStep(StepState* s) {
  s->t += s->dt;
  s->steps++;
}
__global__ void stepEndKernel(StepState* s) { endStep(s); }

// One thread per particle; scatter m, mv, f with atomicAdd. (WaterSim::particlesToGrid)
__global__ void particlesToGridKernel(DeviceGrid g, Params P, const gpu::Particle* particles,
                                      const StepState* st) {
  const int count = st->count;
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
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
__global__ void updateGridKernel(DeviceGrid g, Params P, const StepState* st) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= g.nodeCount()) return;
  const real dt = st->dt;
  if (g.kinds[n] != gpu::Real) return;
  Node& node = g.nodes[n];
  if (node.m <= 0) return;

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
__global__ void gridToParticlesKernel(DeviceGrid g, Params P, gpu::Particle* particles,
                                      const StepState* st) {
  const int count = st->count;
  const real dt = st->dt;
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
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
  }
}

// One particle; a particle coarser than its leaf becomes 2x2 children tiling its box.
// Child 0 takes slot k, the rest are appended with atomicAdd(count, 3). Children still too
// coarse are split by the next pass. (WaterSim::splitParticles)
__device__ void splitOne(const DeviceGrid& g, gpu::Particle* particles, StepState* st,
                         int capacity, int k) {
  const gpu::Particle p = particles[k];
  if (p.type >= g.leafLevelAt(p.x)) return;

  const int slot = atomicAdd(&st->count, 3);
  if (slot + 3 > capacity) {  // the last block clamps the count; the host throws
    st->overflow = 1;
    return;
  }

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

// One split pass over the first passCount particles, so children appended during the pass
// are left for the next one. The last block to finish clamps the count after an
// overflowing pass, sets passCount for the next pass (passCount == count between passes;
// finishMergeKernel keeps that true too), and on the substep's last pass ends the step.
__global__ void splitKernel(DeviceGrid g, gpu::Particle* particles, StepState* st, int capacity,
                           bool lastPass) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < st->passCount) splitOne(g, particles, st, capacity, k);
  if (lastBlockDone(&st->blocksDone) && threadIdx.x == 0) {
    st->blocksDone = 0;
    int count = atomicAdd(&st->count, 0);
    if (count > capacity) {
      st->overflow = 1;
      count = capacity;
      st->count = count;
    }
    st->passCount = count;
    if (lastPass) endStep(st);
  }
}

// Merge key: the particle's level-`type` cell as (type, i, j) packed into keyBits bits,
// or noMerge (all keyBits ones, which no cell reaches) if it is not finer than its leaf.
// Same grouping and order as WaterSim::mergeParticles' key, but packed tightly, so the
// radix sort needs 3 passes of 8 bits instead of 8. Also seeds the ids and keep flags.
// Runs over all capacity slots: dead slots get the no-merge key and keep = 0, so they
// sort to the end and the selects drop them, and no count has to come back to the host.
__global__ void mergeKeysKernel(DeviceGrid g, const gpu::Particle* particles, const StepState* st,
                                int capacity, int coordBits, unsigned long long noMerge,
                                unsigned long long* keys, int* ids, unsigned char* keep) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= capacity) return;
  ids[k] = k;
  if (k >= st->count) {
    keys[k] = noMerge;
    keep[k] = 0;
    return;
  }
  const gpu::Particle& p = particles[k];
  keep[k] = 1;
  if (p.type == 0 || p.type <= g.leafLevelAt(p.x)) {
    keys[k] = noMerge;
    return;
  }
  const real dx = g.dx(p.type);
  keys[k] = ((unsigned long long)p.type << (2 * coordBits)) |
            ((unsigned long long)(p.x.x / dx) << coordBits) | (unsigned long long)(p.x.y / dx);
}

// One thread per run of equal keys: merges its particles four at a time, in index order
// (the sort is stable), into one particle of the next coarser type. The merged particle
// goes to merged[sorted position of its first member], keeping the CPU's key order.
__global__ void mergeRunsKernel(const gpu::Particle* particles, const unsigned long long* runKeys,
                                const int* runCounts, const int* runOffsets, const StepState* st,
                                const int* sortedIds, unsigned long long noMerge,
                                gpu::Particle* merged, unsigned char* mergedFlag,
                                unsigned char* keep) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= st->numRuns || runKeys[r] == noMerge) return;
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
// Survivors (compacted into spare) then merged particles (compacted into mergedCompact)
// back into the particle array, and the new count. Replaces the host's two count reads,
// count upload and buffer swap; the particle buffer keeps its address, which a captured
// graph needs.
__global__ void finishMergeKernel(gpu::Particle* particles, const gpu::Particle* spare,
                                  const gpu::Particle* mergedCompact, StepState* st,
                                  int capacity) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= capacity) return;
  const int kept = st->kept, added = st->added;
  if (k < kept) particles[k] = spare[k];
  else if (k < kept + added) particles[k] = mergedCompact[k - kept];
  if (k == 0) st->count = st->passCount = kept + added;
}

// Copies the live particles and the step state to a staging slot, for the async copy
// to the host. Lets the next frame start while this frame's output is in flight.
__global__ void snapshotKernel(const gpu::Particle* particles, const StepState* st,
                               gpu::Particle* out, StepState* outState, int capacity) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= capacity) return;
  if (k < st->count) out[k] = particles[k];
  if (k == 0) *outState = *st;
}

#if SA_GIMP_HAVE_CONDITIONAL_GRAPHS
// Sets both conditions after a substep: the IF (merge this step?) and the WHILE (another
// substep?). It runs in the WHILE body, upstream of the IF node; a WHILE condition may be
// set by any kernel in the body and is read when the body finishes. The merge does not
// change t, so the loop condition can be decided before it.
__global__ void setStepCondsKernel(cudaGraphConditionalHandle mergeHandle,
                                   cudaGraphConditionalHandle loopHandle, const StepState* st) {
  cudaGraphSetConditional(mergeHandle, st->steps % kMergeInterval == 0 ? 1u : 0u);
  cudaGraphSetConditional(loopHandle, st->t < st->frameDt ? 1u : 0u);
}
#endif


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

namespace {

#if SA_GIMP_HAVE_CONDITIONAL_GRAPHS
// cudaGraphAddNode gained an edge-data argument in CUDA 13.
void addNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
             size_t numDeps, cudaGraphNodeParams* params) {
#if CUDART_VERSION >= 13000
  check(cudaGraphAddNode(node, graph, deps, nullptr, numDeps, params));
#else
  check(cudaGraphAddNode(node, graph, deps, numDeps, params));
#endif
}

// Adds a conditional node with one body graph and returns the body.
cudaGraph_t addConditional(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                           size_t numDeps, cudaGraphConditionalHandle handle,
                           cudaGraphConditionalNodeType type) {
  cudaGraphNodeParams params{};
  params.type = cudaGraphNodeTypeConditional;
  params.conditional.handle = handle;
  params.conditional.type = type;
  params.conditional.size = 1;
  addNode(node, graph, deps, numDeps, &params);
  return params.conditional.phGraph_out[0];
}

// One-thread kernel node running setStepCondsKernel.
cudaGraphNode_t addSetterNode(cudaGraph_t graph, cudaGraphNode_t dep,
                              cudaGraphConditionalHandle mergeHandle,
                              cudaGraphConditionalHandle loopHandle, StepState* state) {
  void* args[] = {&mergeHandle, &loopHandle, &state};
  cudaKernelNodeParams params{};
  params.func = (void*)setStepCondsKernel;
  params.gridDim = dim3(1);
  params.blockDim = dim3(1);
  params.kernelParams = args;
  cudaGraphNode_t node;
  check(cudaGraphAddKernelNode(&node, graph, &dep, 1, &params));
  return node;
}
#endif

}  // namespace

GpuWaterSim::GpuWaterSim(const AdaptiveGrid& grid, const WaterParams& params, real wallWidth,
                         const std::vector<Particle>& particles, bool useGraph)
    : grid_(gpu::uploadGrid(grid)), useGraph_(useGraph) {
  params_ = {params.density, params.bulkModulus, params.gamma, params.viscosity,
             {params.gravity.x, params.gravity.y}, params.flipRatio, params.cfl, wallWidth};

  // Stable-dt constants (WaterSim::stableDt), computed once.
  const real dx = grid_.dx(grid_.finestLeafLevel);
  soundSpeed_ = std::sqrt(params_.bulkModulus * params_.gamma / params_.density);
  cflDx_ = params_.cfl * dx;
  dtVisc_ = 0.25 * params_.density * dx * dx / std::max<real>(params_.viscosity, 1e-12);

  const int count = int(particles.size());
  // Each split turns one particle into four, once per level below the coarsest.
  capacity_ = std::max(1, count << (2 * (grid_.numLevels - 1)));
  const size_t n = capacity_;

  int device = 0, sms = 0;
  check(cudaGetDevice(&device));
  check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  particleBlocks_ = std::max(1, std::min((capacity_ + kParticleThreads - 1) / kParticleThreads,
                                         kParticleBlocksPerSM * sms));

  // Cell indices on level `type` are at most res(type) <= res(finest); types are below
  // numLevels, so a key of all ones is never a real cell.
  mergeCoordBits_ = bitWidth(unsigned(grid_.res(grid_.finestLevel())));
  mergeKeyBits_ = bitWidth(unsigned(grid_.numLevels)) + 2 * mergeCoordBits_;
  if (mergeKeyBits_ > 64) throw std::runtime_error("merge key does not fit in 64 bits");
  noMerge_ = mergeKeyBits_ == 64 ? ~0ull : (1ull << mergeKeyBits_) - 1;

  check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  check(cudaStreamCreateWithFlags(&copyStream_, cudaStreamNonBlocking));

  check(cudaMalloc(&particles_, n * sizeof(gpu::Particle)));
  check(cudaMalloc(&state_, sizeof(gpu::StepState)));
  check(cudaMallocHost(&pinnedState_, sizeof(gpu::StepState)));
  for (gpu::Particle** p : {&spare_, &merged_, &mergedCompact_})
    check(cudaMalloc(p, n * sizeof(gpu::Particle)));
  for (unsigned long long** p : {&keys_, &sortedKeys_, &runKeys_})
    check(cudaMalloc(p, n * sizeof(unsigned long long)));
  for (int** p : {&ids_, &sortedIds_, &runCounts_, &runOffsets_})
    check(cudaMalloc(p, n * sizeof(int)));
  check(cudaMalloc(&keep_, n));
  check(cudaMalloc(&mergedFlag_, n));

  for (int s = 0; s < kSlots; s++) {
    check(cudaMalloc(&staging_[s], n * sizeof(gpu::Particle)));
    check(cudaMalloc(&stagingState_[s], sizeof(gpu::StepState)));
    check(cudaMallocHost(&hostParticles_[s], n * sizeof(gpu::Particle)));
    check(cudaMallocHost(&hostState_[s], sizeof(gpu::StepState)));
    check(cudaEventCreate(&frameStart_[s]));
    check(cudaEventCreate(&frameEnd_[s]));
    check(cudaEventCreateWithFlags(&snapshotReady_[s], cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&copyDone_[s], cudaEventDisableTiming));
  }

  // One scratch buffer, sized for the largest CUB call at full capacity. Every merge
  // call runs over capacity_ items, so these sizes are the ones used.
  size_t bytes = 0;
  auto grow = [&](cudaError_t error) { check(error); scratchBytes_ = std::max(scratchBytes_, bytes); };
  grow(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys_, sortedKeys_, ids_, sortedIds_,
                                       capacity_, 0, mergeKeyBits_));
  grow(cub::DeviceRunLengthEncode::Encode(nullptr, bytes, sortedKeys_, runKeys_, runCounts_,
                                          &state_->numRuns, capacity_));
  grow(cub::DeviceScan::ExclusiveSum(nullptr, bytes, runCounts_, runOffsets_, capacity_));
  grow(cub::DeviceSelect::Flagged(nullptr, bytes, particles_, keep_, spare_, &state_->kept,
                                  capacity_));
  check(cudaMalloc(&scratch_, scratchBytes_));

  check(cudaMemcpy(particles_, particles.data(), count * sizeof(gpu::Particle),
                   cudaMemcpyHostToDevice));
  gpu::StepState initial;
  initial.count = count;
  initial.passCount = count;
  check(cudaMemcpy(state_, &initial, sizeof(initial), cudaMemcpyHostToDevice));
  // The uploads above go through the legacy default stream, which the non-blocking
  // streams do not wait for.
  check(cudaDeviceSynchronize());

  if (useGraph_) {
#if SA_GIMP_HAVE_CONDITIONAL_GRAPHS
    try {
      buildFrameGraph();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "CUDA graph setup failed (%s); running in eager mode\n", e.what());
      cudaGetLastError();  // clear the (non-sticky) error so later checks start clean
      if (frameExec_) cudaGraphExecDestroy(frameExec_);
      if (frameGraph_) cudaGraphDestroy(frameGraph_);
      frameExec_ = nullptr;
      frameGraph_ = nullptr;
      useGraph_ = false;
    }
#else
    std::fprintf(stderr, "built with CUDA %d.%d, conditional graph nodes need 12.4+; "
                         "running in eager mode\n",
                 CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10);
    useGraph_ = false;
#endif
  }
}

GpuWaterSim::~GpuWaterSim() {
  cudaStreamSynchronize(stream_);
  cudaStreamSynchronize(copyStream_);
  if (frameExec_) cudaGraphExecDestroy(frameExec_);
  if (frameGraph_) cudaGraphDestroy(frameGraph_);
  for (int s = 0; s < kSlots; s++) {
    cudaFree(staging_[s]);
    cudaFree(stagingState_[s]);
    cudaFreeHost(hostParticles_[s]);
    cudaFreeHost(hostState_[s]);
    for (cudaEvent_t e : {frameStart_[s], frameEnd_[s], snapshotReady_[s], copyDone_[s]})
      cudaEventDestroy(e);
  }
  for (void* p : {(void*)spare_, (void*)merged_, (void*)mergedCompact_, (void*)keys_,
                  (void*)sortedKeys_, (void*)runKeys_, (void*)ids_, (void*)sortedIds_,
                  (void*)runCounts_, (void*)runOffsets_, (void*)keep_, (void*)mergedFlag_,
                  scratch_, (void*)state_, (void*)particles_})
    cudaFree(p);
  cudaFreeHost(pinnedState_);
  cudaStreamDestroy(copyStream_);
  cudaStreamDestroy(stream_);
  gpu::freeGrid(grid_);
}

// One substep, in the order of WaterSim::advance + WaterSim::step, all on stream_ and
// with no host reads. Only the GPU knows the live count: the light particle kernels are
// launched over capacity_ and return early past it; P2G and G2P loop over it.
// Bookkeeping rides on the last block of a real kernel: maxSpeedKernel computes dt, each
// split pass prepares the next one, and the last pass ends the step.
void GpuWaterSim::enqueueSubstep() {
  const int pBlocks = blocks(capacity_);
  {
    ScopedStage timed(timer_, Stage::StableDt, stream_);
    maxSpeedKernel<<<pBlocks, kThreads, 0, stream_>>>(particles_, state_, soundSpeed_, cflDx_,
                                                      dtVisc_);
    checkLaunch();
  }
  {
    ScopedStage timed(timer_, Stage::ClearGrid, stream_);
    check(cudaMemsetAsync(grid_.nodes, 0, grid_.nodeCount() * sizeof(Node), stream_));
  }
  {
    ScopedStage timed(timer_, Stage::ParticlesToGrid, stream_);
    particlesToGridKernel<<<particleBlocks_, kParticleThreads, 0, stream_>>>(grid_, params_,
                                                                            particles_, state_);
    checkLaunch();
  }
  {
    // Finest to coarsest, so ghosts receiving data from finer ghosts pass it on too.
    ScopedStage timed(timer_, Stage::Restrict, stream_);
    for (int l = grid_.finestLevel(); l > 0; l--) {
      const int r = grid_.res(l) + 1;
      restrictKernel<<<blocks(r * r), kThreads, 0, stream_>>>(grid_, l);
      checkLaunch();
    }
  }
  {
    ScopedStage timed(timer_, Stage::UpdateGrid, stream_);
    updateGridKernel<<<blocks(grid_.nodeCount()), kThreads, 0, stream_>>>(grid_, params_, state_);
    checkLaunch();
  }
  {
    // Coarsest to finest, so every ghost's parents are already known.
    ScopedStage timed(timer_, Stage::Prolong, stream_);
    for (int l = 1; l <= grid_.finestLevel(); l++) {
      const int r = grid_.res(l) + 1;
      prolongKernel<<<blocks(r * r), kThreads, 0, stream_>>>(grid_, l);
      checkLaunch();
    }
  }
  {
    ScopedStage timed(timer_, Stage::GridToParticles, stream_);
    gridToParticlesKernel<<<particleBlocks_, kParticleThreads, 0, stream_>>>(grid_, params_,
                                                                            particles_, state_);
    checkLaunch();
  }
  {
    // A particle can need up to numLevels - 1 splits; always run that many passes (a
    // pass with nothing to split is one cheap kernel) instead of asking the host whether
    // the last pass added anything.
    ScopedStage timed(timer_, Stage::Split, stream_);
    const int passes = grid_.numLevels - 1;
    for (int pass = 0; pass < passes; pass++) {
      splitKernel<<<pBlocks, kThreads, 0, stream_>>>(grid_, particles_, state_, capacity_,
                                                     pass == passes - 1);
      checkLaunch();
    }
    if (passes == 0) {
      stepEndKernel<<<1, 1, 0, stream_>>>(state_);
      checkLaunch();
    }
  }
}

// Particles finer than their leaf merge four at a time into one coarser particle.
// (WaterSim::mergeParticles) Groups are found by sorting on the cell key; the sort is
// stable and merged particles are appended in key order, so the resulting particle
// array has the same order as the CPU's. Every pass covers capacity_ slots and the
// counts stay in StepState, so nothing comes back to the host.
void GpuWaterSim::enqueueMerge() {
  ScopedStage timed(timer_, Stage::Merge, stream_);
  const int n = capacity_;
  mergeKeysKernel<<<blocks(n), kThreads, 0, stream_>>>(grid_, particles_, state_, n,
                                                       mergeCoordBits_, noMerge_, keys_, ids_,
                                                       keep_);
  checkLaunch();
  check(cub::DeviceRadixSort::SortPairs(scratch_, scratchBytes_, keys_, sortedKeys_, ids_,
                                        sortedIds_, n, 0, mergeKeyBits_, stream_));
  check(cub::DeviceRunLengthEncode::Encode(scratch_, scratchBytes_, sortedKeys_, runKeys_,
                                           runCounts_, &state_->numRuns, n, stream_));
  check(cub::DeviceScan::ExclusiveSum(scratch_, scratchBytes_, runCounts_, runOffsets_, n,
                                      stream_));

  check(cudaMemsetAsync(mergedFlag_, 0, n, stream_));
  mergeRunsKernel<<<blocks(n), kThreads, 0, stream_>>>(particles_, runKeys_, runCounts_,
                                                       runOffsets_, state_, sortedIds_, noMerge_,
                                                       merged_, mergedFlag_, keep_);
  checkLaunch();

  // Survivors and merged particles are compacted separately, then joined in place.
  check(cub::DeviceSelect::Flagged(scratch_, scratchBytes_, particles_, keep_, spare_,
                                   &state_->kept, n, stream_));
  check(cub::DeviceSelect::Flagged(scratch_, scratchBytes_, merged_, mergedFlag_, mergedCompact_,
                                   &state_->added, n, stream_));
  finishMergeKernel<<<blocks(n), kThreads, 0, stream_>>>(particles_, spare_, mergedCompact_,
                                                         state_, n);
  checkLaunch();
}

// The frame graph:
//
//   top:   WHILE (t < frameDt)                       handle created with default 1
//   body:    [substep]  -> setStepConds -> IF (steps % 20 == 0)
//   IF body:   [merge]
//
// [substep] and [merge] are captured from enqueueSubstep / enqueueMerge into child
// graphs. setStepConds is a kernel node directly in the body, upstream of the IF node; it
// also sets the loop condition, which the WHILE node reads when the body finishes. These
// are the patterns the CUDA programming guide documents. beginFrameKernel runs before the
// graph.
void GpuWaterSim::buildFrameGraph() {
#if SA_GIMP_HAVE_CONDITIONAL_GRAPHS
  // The timer's events cannot go into a graph.
  const bool timing = timer_.enabled();
  timer_.setEnabled(false);
  struct Restore {
    gpu::StageTimer& t;
    bool on;
    ~Restore() { t.setEnabled(on); }
  } restore{timer_, timing};

  auto capture = [&](auto&& enqueue) {
    cudaGraph_t g = nullptr;
    check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
    try {
      enqueue();
    } catch (...) {
      cudaStreamEndCapture(stream_, &g);
      if (g) cudaGraphDestroy(g);
      throw;
    }
    check(cudaStreamEndCapture(stream_, &g));
    return g;
  };

  check(cudaGraphCreate(&frameGraph_, 0));

  cudaGraphConditionalHandle loopHandle;
  check(cudaGraphConditionalHandleCreate(&loopHandle, frameGraph_, 1, cudaGraphCondAssignDefault));
  cudaGraphNode_t loopNode;
  cudaGraph_t body = addConditional(&loopNode, frameGraph_, nullptr, 0, loopHandle,
                                    cudaGraphCondTypeWhile);

  cudaGraph_t substep = capture([&] { enqueueSubstep(); });
  cudaGraphNode_t substepNode;
  check(cudaGraphAddChildGraphNode(&substepNode, body, nullptr, 0, substep));
  check(cudaGraphDestroy(substep));  // the child node holds a copy

  cudaGraphConditionalHandle mergeHandle;
  check(cudaGraphConditionalHandleCreate(&mergeHandle, body, 0, 0));
  cudaGraphNode_t setConds = addSetterNode(body, substepNode, mergeHandle, loopHandle, state_);
  cudaGraphNode_t mergeNode;
  cudaGraph_t mergeBody =
      addConditional(&mergeNode, body, &setConds, 1, mergeHandle, cudaGraphCondTypeIf);

  cudaGraph_t merge = capture([&] { enqueueMerge(); });
  cudaGraphNode_t mergeChild;
  check(cudaGraphAddChildGraphNode(&mergeChild, mergeBody, nullptr, 0, merge));
  check(cudaGraphDestroy(merge));


  check(cudaGraphInstantiate(&frameExec_, frameGraph_, 0));
  check(cudaGraphUpload(frameExec_, stream_));
  check(cudaStreamSynchronize(stream_));
#endif
}

// Eager mode: the same substep work, launched directly. The host reads the step state
// back once per substep to know when the frame is over, and counts steps itself to
// decide when to merge. Stage timing works here.
void GpuWaterSim::runFrameEager(real frameDt) {
  beginFrameKernel<<<1, 1, 0, stream_>>>(state_, frameDt);
  checkLaunch();
  do {
    enqueueSubstep();
    if (++hostSteps_ % kMergeInterval == 0) enqueueMerge();
    check(cudaMemcpyAsync(pinnedState_, state_, sizeof(gpu::StepState), cudaMemcpyDeviceToHost,
                          stream_));
    check(cudaStreamSynchronize(stream_));
  } while (pinnedState_->t < pinnedState_->frameDt);
}

void GpuWaterSim::enqueueFrame(real frameDt) {
  if (enqueued_ - collected_ >= kSlots)
    throw std::logic_error("enqueueFrame: collect a frame before queueing another");
  const int slot = enqueued_ % kSlots;

  check(cudaEventRecord(frameStart_[slot], stream_));
  if (useGraph_) {
    beginFrameKernel<<<1, 1, 0, stream_>>>(state_, frameDt);
    checkLaunch();
    check(cudaGraphLaunch(frameExec_, stream_));
  } else {
    runFrameEager(frameDt);
  }
  check(cudaEventRecord(frameEnd_[slot], stream_));
  enqueueSnapshot(slot);
  enqueued_++;
}

// Snapshot on stream_, then the device-to-host copy on copyStream_, which overlaps the
// next frame's substeps on stream_. The copy is capacity_-sized because the host does
// not know the count until the copy lands. The slot is free: the frame that last used it
// has been collected, and collectFrame waited for its copy.
void GpuWaterSim::enqueueSnapshot(int slot) {
  snapshotKernel<<<blocks(capacity_), kThreads, 0, stream_>>>(particles_, state_, staging_[slot],
                                                              stagingState_[slot], capacity_);
  checkLaunch();
  check(cudaEventRecord(snapshotReady_[slot], stream_));
  check(cudaStreamWaitEvent(copyStream_, snapshotReady_[slot], 0));
  check(cudaMemcpyAsync(hostParticles_[slot], staging_[slot],
                        size_t(capacity_) * sizeof(gpu::Particle), cudaMemcpyDeviceToHost,
                        copyStream_));
  check(cudaMemcpyAsync(hostState_[slot], stagingState_[slot], sizeof(gpu::StepState),
                        cudaMemcpyDeviceToHost, copyStream_));
  check(cudaEventRecord(copyDone_[slot], copyStream_));
}

GpuWaterSim::FrameOutput GpuWaterSim::collectFrame() {
  if (collected_ == enqueued_) throw std::logic_error("collectFrame: no frame queued");
  const int slot = collected_ % kSlots;
  {
    ScopedStage timed(timer_, Stage::Download);
    check(cudaEventSynchronize(copyDone_[slot]));
  }
  float ms = 0;
  check(cudaEventElapsedTime(&ms, frameStart_[slot], frameEnd_[slot]));
  const gpu::StepState& st = *hostState_[slot];
  if (st.overflow) throw std::runtime_error("Particle capacity exceeded in split");
  collected_++;

  FrameOutput out;
  out.steps = st.steps;
  out.count = st.count;
  out.gpuMs = ms;
  out.particles = reinterpret_cast<const Particle*>(hostParticles_[slot]);
  return out;
}
