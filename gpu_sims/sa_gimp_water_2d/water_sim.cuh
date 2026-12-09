#pragma once
// GPU port of WaterSim (cpu_sims/sa_gimp_water_2d/water_sim.h): weakly compressible
// water on an adaptive GIMP grid, explicit symplectic Euler.
//
// Everything a substep needs lives on the GPU (gpu::StepState: dt, frame time, particle
// count, step counter), so a whole frame runs without the host reading anything back.
// Two ways to run a frame (see docs/graphs_streams_explainer/graphs_streams_explainer.pdf):
//   graph mode (default)  one cudaGraphLaunch per frame: a WHILE conditional node loops
//                         over substeps, an IF node runs the merge every 20th step;
//   eager mode (--no-graph) the same work launched directly, with one host sync per
//                         substep to decide when the frame is over; stage timing works.
// In both modes frame output is double-buffered: a frame's particles are snapshotted on
// the GPU and copied to pinned host memory on a second stream while the next frame runs.
#include <cuda_runtime.h>
#include <vector>
#include "adaptive_grid.h"
#include "device_grid.cuh"
#include "stage_timer.cuh"
#include "water_sim.h"

class GpuWaterSim {
 public:
  // Starts from the CPU sim's particles so both runs begin in the same state.
  // useGraph: capture each frame as a CUDA graph (needs CUDA 12.4+; falls back to eager
  // mode with a message if graphs with conditional nodes are unavailable).
  GpuWaterSim(const AdaptiveGrid& grid, const WaterParams& params, real wallWidth,
              const std::vector<Particle>& particles, bool useGraph);
  ~GpuWaterSim();
  GpuWaterSim(const GpuWaterSim&) = delete;
  GpuWaterSim& operator=(const GpuWaterSim&) = delete;

  // Queues one frame of substeps covering frameDt, then a snapshot of the particles and
  // its copy to the host. In graph mode this returns at once; in eager mode it returns
  // when the frame's substeps have been issued (the host syncs once per substep).
  // At most two frames may be queued but not yet collected.
  void enqueueFrame(real frameDt);

  struct FrameOutput {
    int steps = 0;        // total substeps taken so far
    int count = 0;        // live particles at the end of the frame
    double gpuMs = 0;     // GPU time from the frame's first substep to its last
    const Particle* particles = nullptr;  // pinned host copy, valid until the next collect
  };
  // Waits for the oldest queued frame's output. Throws if a split overflowed capacity.
  FrameOutput collectFrame();

  bool usesGraph() const { return useGraph_; }
  int capacity() const { return capacity_; }

  // Per-stage timing (off by default); works in eager mode only, since graph nodes
  // cannot carry the timer's events. main reads it once per frame with flush().
  gpu::StageTimer& timer() { return timer_; }

 private:
  // Work issued for one substep / one merge, onto stream_. Used both for direct launches
  // (eager mode) and for stream capture (graph mode).
  void enqueueSubstep();
  void enqueueMerge();
  void enqueueSnapshot(int slot);
  void buildFrameGraph();
  void runFrameEager(real frameDt);

  gpu::DeviceGrid grid_;
  gpu::Params params_;
  bool useGraph_ = false;
  int capacity_ = 0;
  int particleBlocks_ = 1;  // grid for the grid-stride P2G / G2P kernels
  // Merge keys: (type, i, j) packed into mergeKeyBits_ bits, coordinates mergeCoordBits_
  // each; noMerge_ (all ones) marks particles that do not merge.
  int mergeCoordBits_ = 0, mergeKeyBits_ = 64;
  unsigned long long noMerge_ = ~0ull;
  int hostSteps_ = 0;  // eager mode only: decides when to merge

  cudaStream_t stream_ = nullptr;      // simulation
  cudaStream_t copyStream_ = nullptr;  // frame output, device to host

  gpu::Particle* particles_ = nullptr;  // capacity_ slots, first state->count in use
  gpu::StepState* state_ = nullptr;     // device-resident step state
  gpu::StepState* pinnedState_ = nullptr;  // eager mode: per-substep readback

  // Stable-dt constants, as in WaterSim::stableDt: dtWave = cflDx / (c + vmax).
  real soundSpeed_ = 0, cflDx_ = 0, dtVisc_ = 0;

  // Merge buffers, capacity_ entries each. All merge passes run over capacity_ entries
  // (dead slots get a no-merge key) so that no size has to come back to the host.
  void* scratch_ = nullptr;  // CUB temporary storage, sized for the largest CUB call
  size_t scratchBytes_ = 0;
  gpu::Particle* spare_ = nullptr;          // survivors, compacted
  gpu::Particle* merged_ = nullptr;         // merged particle at the sorted position of its group
  gpu::Particle* mergedCompact_ = nullptr;  // merged particles, compacted
  unsigned long long *keys_ = nullptr, *sortedKeys_ = nullptr, *runKeys_ = nullptr;
  int *ids_ = nullptr, *sortedIds_ = nullptr, *runCounts_ = nullptr, *runOffsets_ = nullptr;
  unsigned char *keep_ = nullptr, *mergedFlag_ = nullptr;

  // Double-buffered frame output: device snapshot -> pinned host copy.
  static constexpr int kSlots = 2;
  gpu::Particle* staging_[kSlots] = {};
  gpu::StepState* stagingState_[kSlots] = {};
  gpu::Particle* hostParticles_[kSlots] = {};  // pinned
  gpu::StepState* hostState_[kSlots] = {};     // pinned
  cudaEvent_t frameStart_[kSlots] = {}, frameEnd_[kSlots] = {};
  cudaEvent_t snapshotReady_[kSlots] = {}, copyDone_[kSlots] = {};
  int enqueued_ = 0, collected_ = 0;

  cudaGraph_t frameGraph_ = nullptr;
  cudaGraphExec_t frameExec_ = nullptr;

  gpu::StageTimer timer_;
};
