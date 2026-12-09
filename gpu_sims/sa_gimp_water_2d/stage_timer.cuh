#pragma once
// Per-stage timing for GpuWaterSim. Every stage is measured two ways:
//
//   gpu_ms   time on the GPU timeline between a pair of CUDA events recorded around
//            the stage: its kernels and copies, plus any gaps between them while the
//            host launches the stage's next call (use nsys for kernel-only times);
//   host_ms  wall-clock time the host spends inside the stage's call (launch overhead
//            for async stages; launch + wait for stages that copy a value back).
//
// The event pairs are only read back in flush(), once per frame, so timing adds no
// host syncs inside a step. Host-only stages (download, render) have host_ms only.
// The difference between a frame's wall time and the sum of gpu_ms is GPU idle time:
// launch gaps and host round trips, which is what CUDA graphs and streams target.
//
// A disabled timer costs one branch per stage; main enables it with --timing, which
// runs the sim in eager mode (graph nodes cannot carry the events).
#include <cuda_runtime.h>
#include <array>
#include <chrono>
#include <exception>
#include <vector>
#include "gpu_types.cuh"

namespace gpu {

// Stages in the order they run within a step, then the per-frame host stages.
enum class Stage : int {
  ClearGrid,        // cudaMemset of all grid nodes
  StableDt,         // max |v| kernel; its last block computes dt (all on the GPU)
  ParticlesToGrid,  // P2G scatter
  Restrict,         // ghost -> real, finest to coarsest, one launch per level
  UpdateGrid,       // grid velocity update + boundary conditions
  Prolong,          // real -> ghost, coarsest to finest, one launch per level
  GridToParticles,  // G2P gather + particle advection
  Split,            // fixed split passes + step-end kernel (no host copies)
  Merge,            // keys, sort, RLE, scan, merge, 2x select, join (every 20th step)
  Download,         // host stage: wait for the frame's async copy to the host
  Render,           // host stage: PPM write
  Count
};

constexpr int kStageCount = int(Stage::Count);

inline const char* stageName(Stage s) {
  static const char* names[kStageCount] = {"clear_grid", "stable_dt", "p2g",   "restrict",
                                           "update_grid", "prolong",  "g2p",   "split",
                                           "merge",       "download", "render"};
  return names[int(s)];
}

inline bool isHostStage(Stage s) { return s >= Stage::Download; }

struct StageTotals {
  std::array<double, kStageCount> gpuMs{}, hostMs{};
  std::array<long, kStageCount> calls{};

  void clear() { *this = StageTotals{}; }
  void add(const StageTotals& o) {
    for (int s = 0; s < kStageCount; s++) {
      gpuMs[s] += o.gpuMs[s];
      hostMs[s] += o.hostMs[s];
      calls[s] += o.calls[s];
    }
  }
  double gpuSum() const {
    double t = 0;
    for (double v : gpuMs) t += v;
    return t;
  }
};

class StageTimer {
 public:
  using Clock = std::chrono::steady_clock;

  explicit StageTimer(bool enabled = false) : enabled_(enabled) {}
  ~StageTimer() {
    for (cudaEvent_t e : pool_) cudaEventDestroy(e);
  }
  StageTimer(const StageTimer&) = delete;
  StageTimer& operator=(const StageTimer&) = delete;

  bool enabled() const { return enabled_; }
  void setEnabled(bool on) { enabled_ = on; }

  // Starts a stage: records a start event on `stream` (device stages) and the host time.
  void begin(Stage s, cudaStream_t stream = 0) {
    if (!enabled_) return;
    Open& o = open_[int(s)];
    o.event = isHostStage(s) ? -1 : record(stream);
    o.host = Clock::now();
  }

  // Ends a stage: host time is added now, the event pair is resolved in flush().
  void end(Stage s, cudaStream_t stream = 0) {
    if (!enabled_) return;
    const Open& o = open_[int(s)];
    frame_.hostMs[int(s)] += std::chrono::duration<double, std::milli>(Clock::now() - o.host).count();
    frame_.calls[int(s)]++;
    if (o.event >= 0) pending_.push_back({s, o.event, record(stream)});
  }

  // Waits for this frame's events and returns the frame's totals, then starts a new
  // frame. Call once per frame, after the frame's work has been issued.
  StageTotals flush() {
    if (!enabled_) return {};
    if (!pending_.empty()) check(cudaEventSynchronize(pool_[next_ - 1]));
    for (const Pending& p : pending_) {
      float ms = 0;
      check(cudaEventElapsedTime(&ms, pool_[p.start], pool_[p.stop]));
      frame_.gpuMs[int(p.stage)] += ms;
    }
    pending_.clear();
    next_ = 0;  // every event has been read, so the pool can be reused
    const StageTotals out = frame_;
    frame_.clear();
    return out;
  }

 private:
  struct Open { int event = -1; Clock::time_point host; };
  struct Pending { Stage stage; int start, stop; };

  int record(cudaStream_t stream) {
    if (next_ == int(pool_.size())) {
      cudaEvent_t e;
      check(cudaEventCreate(&e));  // default flags keep timing on
      pool_.push_back(e);
    }
    check(cudaEventRecord(pool_[next_], stream));
    return next_++;
  }

  bool enabled_;
  std::vector<cudaEvent_t> pool_;  // grows to the most events used in one frame
  int next_ = 0;
  std::array<Open, kStageCount> open_{};
  std::vector<Pending> pending_;
  StageTotals frame_;
};

// RAII bracket for one stage.
class ScopedStage {
 public:
  ScopedStage(StageTimer& t, Stage s, cudaStream_t stream = 0) : t_(t), s_(s), stream_(stream) {
    t_.begin(s_, stream_);
  }
  // Skipped while unwinding: the stage did not finish, and end() may throw.
  ~ScopedStage() {
    if (std::uncaught_exceptions() == 0) t_.end(s_, stream_);
  }
  ScopedStage(const ScopedStage&) = delete;
  ScopedStage& operator=(const ScopedStage&) = delete;

 private:
  StageTimer& t_;
  Stage s_;
  cudaStream_t stream_;
};

}  // namespace gpu
