#pragma once
// GPU port of WaterSim (cpu_sims/sa_gimp_water_2d/water_sim.h): weakly compressible
// water on an adaptive GIMP grid, explicit symplectic Euler.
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
  void setSortInterval(int steps) { sortInterval_ = steps; }  // 0 disables the spatial sort

 private:
  real stableDt();
  void particlesToGrid();
  void restrictToReal();
  void updateGrid(real dt);
  void prolongToGhosts();
  void gridToParticles(real dt);
  void splitParticles();
  void mergeParticles();
  void sortParticles();

  gpu::DeviceGrid grid_;
  gpu::Params params_;
  gpu::Particle* particles_ = nullptr;  // capacity_ slots, first count_ in use
  int* deviceCount_ = nullptr;          // particle count on the GPU, for appends in split
  int count_ = 0, capacity_ = 0;
  int steps_ = 0;
  int sortInterval_ = 10;  // steps between spatial sorts of the particle array

  real* speeds_ = nullptr;  // per-particle |v|, reduced in stableDt
  real* maxSpeed_ = nullptr;
  void* scratch_ = nullptr;  // CUB temporary storage, sized for the largest CUB call
  size_t scratchBytes_ = 0;

  // Merge buffers, capacity_ entries each.
  gpu::Particle* spare_ = nullptr;   // compaction target; swapped with particles_
  gpu::Particle* merged_ = nullptr;  // merged particle at the sorted position of its group
  unsigned long long *keys_ = nullptr, *sortedKeys_ = nullptr, *runKeys_ = nullptr;
  int *ids_ = nullptr, *sortedIds_ = nullptr, *runCounts_ = nullptr, *runOffsets_ = nullptr;
  unsigned char *keep_ = nullptr, *mergedFlag_ = nullptr;
  int* numRuns_ = nullptr;
  int* numSelected_ = nullptr;
};
