#pragma once
// GPU port of WaterSim (cpu_sims/sa_gimp_water_2d/water_sim.h): weakly compressible
// water on an adaptive GIMP grid, explicit symplectic Euler.
#include <array>
#include <vector>
#include "adaptive_grid.h"
#include "device_grid.cuh"
#include "water_sim.h"

namespace gpu {
struct FrameState { real t, duration; int steps, sortInterval, error; };
}

class GpuWaterSim {
 public:
  GpuWaterSim(const AdaptiveGrid& grid, const WaterParams& params, real wallWidth,
              const std::vector<Particle>& particles);
  ~GpuWaterSim();
  GpuWaterSim(const GpuWaterSim&) = delete;
  GpuWaterSim& operator=(const GpuWaterSim&) = delete;

  void advance(real frameDt);  // substeps up to frameDt
  void step(real dt);

  void download(std::vector<Particle>& out) const;
  int count() const { return count_; }
  int capacity() const { return capacity_; }
  int steps() const { return steps_; }
  // Optional per-phase GPU timing.
  enum Phase { kStableDt, kClearGrid, kP2G, kRestrict, kUpdateGrid, kProlong, kG2P, kSplit,
               kMerge, kSort, kGridGraph, kNumPhases };
  static const char* phaseName(int p);
  void enableProfile(bool on) { profile_ = on; }
  // Sums and clears the phase times (ms) recorded since the last call; syncs the device.
  std::array<double, kNumPhases> takeProfile();
  void setGraph(bool on) { useGraph_ = on; }
  void setFrameGraph(bool on) { useFrameGraph_ = on; }
  void setFusedDt(bool on) { fusedDt_ = on; vmaxValid_ = false; }
  void checkFusedDt(bool on) { checkFusedDt_ = on; }
  void setTiling(bool on) { tiling_ = on; }
  void setSortInterval(int steps) { sortInterval_ = steps; }  // 0 disables the spatial sort

 private:
  struct StepGraph;
  template <class F> void timed(Phase phase, F&& f);
  void releaseResources() noexcept;
  struct DeviceScalars { int count; int overflow; unsigned long long maxSpeedBits; };
  real maxSpeedSlow();
  void fetchScalars();
  real stableDt();
  void particlesToGrid();
  void restrictToReal(cudaStream_t stream = nullptr);
  void updateGrid(real dt, cudaStream_t stream = nullptr);
  void prolongToGhosts(cudaStream_t stream = nullptr);
  void stepGraph(real dt);
  void clearGraphs() noexcept;
  void refreshGraphs();
  cudaGraph_t captureStepGraph(bool merge, bool sort, bool frame, StepGraph& cached);
  void advanceFrameGraph(real frameDt);
  void buildFrameGraph();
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
  int particleBlocks_ = 1;
  int mergeCoordBits_ = 0, mergeKeyBits_ = 64;
  unsigned long long noMerge_ = ~0ull;
  unsigned int* blocksDone_ = nullptr;
  bool profile_ = false;
  bool fusedDt_ = true, checkFusedDt_ = false, vmaxValid_ = false;
  real vmaxCache_ = 0;
  unsigned long long* maxSpeedBits_ = nullptr;
  struct PhaseEvents { Phase phase; cudaEvent_t begin, end; };
  std::vector<PhaseEvents> events_;  // grown on demand and reused; first usedEvents_ are live
  size_t usedEvents_ = 0;
  int sortInterval_ = 10;  // steps between spatial sorts of the particle array

  bool tiling_ = true;
  bool useGraph_ = true, useFrameGraph_ = false;
  cudaGraphExec_t frameExec_ = nullptr;
  gpu::FrameState *frameState_ = nullptr, *frameHost_ = nullptr;
  unsigned long long* phaseStarts_ = nullptr;
  real* phaseMs_ = nullptr;
  bool graphCheckFused_ = false;
  real* dtDevice_ = nullptr;
  real* dtHost_ = nullptr;
  cudaStream_t graphStream_ = nullptr;
  struct StepGraph { cudaGraphExec_t exec = nullptr; std::vector<PhaseEvents> events; };
  std::array<StepGraph, 4> stepGraphs_{};
  std::array<double, kNumPhases> graphProfileMs_{};
  bool graphTiling_ = true, graphFused_ = true, graphProfile_ = false;
  int *passCount_ = nullptr, *keptCount_ = nullptr;
  DeviceScalars* scalarsHost_ = nullptr;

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
