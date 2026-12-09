#pragma once
// GPU port of WaterSim (cpu_sims/sa_gimp_water_2d/water_sim.h): weakly compressible
// water on an adaptive GIMP grid, explicit symplectic Euler.
#include <array>
#include <vector>
#include "adaptive_grid.h"
#include "device_grid.cuh"
#include "water_sim.h"

class GpuWaterSim {
 public:
  // Starts from the CPU sim's particles so both runs begin in the same state.
  GpuWaterSim(const AdaptiveGrid& grid, const WaterParams& params, real wallWidth,
              const std::vector<Particle>& particles);
  ~GpuWaterSim();
  GpuWaterSim(const GpuWaterSim&) = delete;
  GpuWaterSim& operator=(const GpuWaterSim&) = delete;

  void advance(real frameDt);  // substeps up to frameDt
  void step(real dt);

  void download(std::vector<Particle>& out) const;  // particles to host
  int count() const { return count_; }
  int capacity() const { return capacity_; }
  int steps() const { return steps_; }
  // Per-phase GPU timing (CUDA events) for the profile plot; off by default.
  enum Phase { kStableDt, kClearGrid, kP2G, kRestrict, kUpdateGrid, kProlong, kG2P, kSplit,
               kMerge, kSort, kNumPhases };
  static const char* phaseName(int p);
  void enableProfile(bool on) { profile_ = on; }
  // Sums and clears the phase times (ms) recorded since the last call; syncs the device.
  std::array<double, kNumPhases> takeProfile();
  void enableTrace(bool on) { trace_ = on; }  // per-step dt / vmax / count on stderr
  // GPU-only stabilizer (not in the CPU code): grid nodes lighter than `relative` times a
  // finest particle's mass are treated as empty, so v = mv/m and f/m are never taken on
  // near-empty nodes. 0 (default) keeps the CPU's m <= 0 test. Set before the first step.
  void setMassCutoff(real relative) {
    const real side = 0.5 * grid_.dx(grid_.finestLevel());
    params_.massCutoff = relative * params_.density * side * side;
  }
  void setGraph(bool on) { useGraph_ = on; }  // replay restrict/update/prolong as one CUDA graph
  void setFusedDt(bool on) { fusedDt_ = on; }  // max speed from G2P, one host sync per step
  void setTiling(bool on) { tiling_ = on; }
  void setSortInterval(int steps) { sortInterval_ = steps; }  // 0 disables the spatial sort

 private:
  template <class F> void timed(Phase phase, F&& f);
  struct DeviceScalars { int count; int pad; unsigned long long maxSpeedBits; };
  void releaseResources() noexcept;
  real stableDt();
  real maxSpeedSlow();
  void fetchScalars();
  void particlesToGrid();
  void restrictToReal(cudaStream_t s);
  void uploadDt(real dt);
  void updateGrid(real dt, cudaStream_t s);
  void gridSegmentGraph();
  void prolongToGhosts(cudaStream_t s);
  void gridToParticles(real dt);
  void splitParticles();
  void mergeParticles();
  void sortParticles();

  gpu::DeviceGrid grid_;
  gpu::Params params_;
  gpu::ParticleSoA particles_;  // capacity_ per array; first count_ in use
  int* deviceCount_ = nullptr;          // particle count on the GPU, for appends in split
  int count_ = 0, capacity_ = 0;
  int steps_ = 0;
  bool profile_ = false, trace_ = false, fusedDt_ = true;
  bool useGraph_ = true;
  cudaStream_t stream_ = nullptr;      // blocking stream the graph is captured on and launched in
  cudaGraphExec_t graphExec_ = nullptr;
  real* dtDevice_ = nullptr;           // this step's dt, read by the update kernel
  real* dtHost_ = nullptr;             // pinned staging for dtDevice_
  bool vmaxValid_ = false;  // vmaxCache_ is the exact max speed of the current particles
  real vmaxCache_ = 0;
  unsigned long long* maxSpeedBits_ = nullptr;  // inside the deviceCount_ allocation
  struct PhaseEvents { Phase phase; cudaEvent_t begin, end; };
  std::vector<PhaseEvents> events_;  // grown on demand and reused; first usedEvents_ are live
  size_t usedEvents_ = 0;
  int sortInterval_ = 10;  // steps between spatial sorts of the particle array

  bool tiling_ = true;

  real* speeds_ = nullptr;  // per-particle |v|, reduced in stableDt
  real* maxSpeed_ = nullptr;
  void* scratch_ = nullptr;  // CUB temporary storage, sized for the largest CUB call
  size_t scratchBytes_ = 0;

  // Merge buffers, capacity_ entries each.
  gpu::ParticleSoA spare_;   // compaction target; swapped with particles_
  gpu::ParticleSoA merged_;  // merged particle at the sorted position of its group
  unsigned long long *keys_ = nullptr, *sortedKeys_ = nullptr, *runKeys_ = nullptr;
  int *ids_ = nullptr, *sortedIds_ = nullptr, *runCounts_ = nullptr, *runOffsets_ = nullptr;
  unsigned char *keep_ = nullptr, *mergedFlag_ = nullptr;
  int* numRuns_ = nullptr;
  int* numSelected_ = nullptr;
};
