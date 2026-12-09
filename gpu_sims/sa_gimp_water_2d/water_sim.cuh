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
  void setTiling(bool on) { tiling_ = on; }
  void setSortInterval(int steps) { sortInterval_ = steps; }  // 0 disables the spatial sort

  // Build configuration, for run metadata.
  static const char* gridLayout();  // "AoS" or "SoA" (MPM_GRID_LAYOUT)
  static bool compactG2P();          // MPM_COMPACT_G2P
  static int p2gThreads();           // MPM_P2G_THREADS

  // Stages of step(), public so the layout validation (tests/grid_layout_check.cu) can
  // run them one at a time on prescribed states.
  void clearGrid();
  void particlesToGrid();
  void restrictToReal();
  void updateGrid(real dt);
  void prolongToGhosts();
  void gridToParticles(real dt);

  // Diagnostic access to the grid nodes, flat index order (level offsets, then
  // j * (res + 1) + i), converted field by field whatever the device layout.
  int nodeCount() const { return grid_.nodeCount(); }
  void readNodes(std::vector<GridNode>& out) const;
  void writeNodes(const std::vector<GridNode>& in);
  // Writes indexPatternValue(n, field) into every field of every node through the
  // kernel-side accessors (validation of the device addressing). Field order: m, mv.x,
  // mv.y, f.x, f.y, v.x, v.y, vNew.x, vNew.y.
  void writeIndexPattern();
  static real indexPatternValue(int node, int field);
  // Replaces the particle state (count <= capacity).
  void setParticles(const std::vector<Particle>& particles);

 private:
  template <class F> void timed(Phase phase, F&& f);
  void releaseResources() noexcept;
  real stableDt();
  void splitParticles();
  void mergeParticles();
  void sortParticles();

  gpu::DeviceGrid grid_;
  gpu::Params params_;
  gpu::ParticleSoA particles_;  // capacity_ per array; first count_ in use
  int* deviceCount_ = nullptr;          // particle count on the GPU, for appends in split
  int count_ = 0, capacity_ = 0;
  int steps_ = 0;
  bool profile_ = false;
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
