// Adaptive GIMP water (Gao et al. 2017), 2D, GPU port of cpu_sims/sa_gimp_water_2d.
// Same scene: a block of water falls onto a thin slitted shelf; the grid is refined
// around the shelf only. The CPU code builds the grid and seeds the particles.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include "adaptive_grid.h"
#include "render.h"
#include "scene.h"
#include "water_sim.cuh"
#include "water_sim.h"

namespace {

bool isSolid(const Vec2& x) { return scene::isSolid(x.x, x.y); }

struct Stats {
  int count[4] = {0, 0, 0, 0};
  double mass = 0, comY = 0;  // total mass, center-of-mass height
};

Stats stats(const std::vector<Particle>& particles) {
  Stats s;
  for (const Particle& p : particles) {
    s.count[std::min(p.type, 3)]++;
    s.mass += p.mass;
    s.comY += p.mass * p.x.y;
  }
  if (s.mass > 0) s.comY /= s.mass;
  return s;
}

void print(const char* who, int frame, int steps, size_t n, const Stats& s, double ms) {
  std::printf("%s frame %4d  steps %6d  particles %6zu (by type: %d %d %d)  mass %.6f  "
              "com_y %.5f  %8.2f ms\n",
              who, frame, steps, n, s.count[0], s.count[1], s.count[2], s.mass, s.comY, ms);
}

// Per-stage table over the timed frames: totals, per-call averages and the share of the
// simulation wall time. "gpu idle" is wall time with no stage running on the GPU.
void printTimingSummary(const gpu::StageTotals& t, double simWallMs, long steps, int frames) {
  using gpu::Stage;
  std::printf("\nstage timing over %d frames, %ld steps (sim wall %.2f ms, %.2f ms/frame, "
              "%.1f us/step)\n",
              frames, steps, simWallMs, simWallMs / std::max(frames, 1),
              1e3 * simWallMs / std::max(steps, 1L));
  std::printf("  %-12s %9s %11s %10s %11s %10s %8s\n", "stage", "calls", "gpu ms", "gpu us/call",
              "host ms", "host us/call", "% wall");
  for (int i = 0; i < gpu::kStageCount; i++) {
    const Stage s = Stage(i);
    if (t.calls[i] == 0) continue;
    const double n = double(t.calls[i]);
    const bool host = gpu::isHostStage(s);
    std::printf("  %-12s %9ld %11.3f %10.2f %11.3f %10.2f %7.1f%%\n", gpu::stageName(s),
                t.calls[i], t.gpuMs[i], 1e3 * t.gpuMs[i] / n, t.hostMs[i], 1e3 * t.hostMs[i] / n,
                host ? 0.0 : 100 * t.gpuMs[i] / std::max(simWallMs, 1e-12));
  }
  const double busy = t.gpuSum();
  std::printf("  %-12s %9s %11.3f %10s %11s %10s %7.1f%%\n", "gpu busy", "", busy, "", "", "",
              100 * busy / std::max(simWallMs, 1e-12));
  std::printf("  %-12s %9s %11.3f %10s %11s %10s %7.1f%%\n", "gpu idle", "", simWallMs - busy,
              "", "", "", 100 * (simWallMs - busy) / std::max(simWallMs, 1e-12));
}

}  // namespace

int main(int argc, char** argv) {
  int frames = 300;
  std::string mode = "adaptive";  // adaptive | coarse | fine
  std::string out, csvPath, timingCsvPath;
  bool render = true, compare = false, timing = false, useGraph = true;
  for (int a = 1; a < argc; a++) {
    if (!std::strcmp(argv[a], "-n") && a + 1 < argc) frames = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--mode") && a + 1 < argc) mode = argv[++a];
    else if (!std::strcmp(argv[a], "--out") && a + 1 < argc) out = argv[++a];
    else if (!std::strcmp(argv[a], "--csv") && a + 1 < argc) csvPath = argv[++a];
    else if (!std::strcmp(argv[a], "--no-render")) render = false;
    else if (!std::strcmp(argv[a], "--compare")) compare = true;
    else if (!std::strcmp(argv[a], "--timing")) timing = true;
    else if (!std::strcmp(argv[a], "--no-graph")) useGraph = false;
    else if (!std::strcmp(argv[a], "--timing-csv") && a + 1 < argc) {
      timing = true;
      timingCsvPath = argv[++a];
    }
    else {
      std::printf("usage: %s [-n frames] [--mode adaptive|coarse|fine] [--out DIR] [--csv FILE] "
                  "[--no-render] [--compare] [--timing] [--timing-csv FILE] [--no-graph]\n"
                  "  --out DIR    frame directory (default frames_<mode>)\n"
                  "  --csv FILE   write per-frame timings (frame,particles,gpu_ms,cpu_ms)\n"
                  "  --no-render  skip writing frames\n"
                  "  --compare    also run the CPU sim and print its stats each frame\n"
                  "  --timing     time every stage with CUDA events; print a summary at the end\n"
                  "               (eager mode only, so it implies --no-graph)\n"
                  "  --timing-csv FILE  also write per-frame, per-stage timings (implies --timing)\n"
                  "  --no-graph   launch each substep's kernels directly instead of running each\n"
                  "               frame as one CUDA graph; frames are then not overlapped\n",
                  argv[0]);
      return 1;
    }
  }
  if (mode != "adaptive" && mode != "coarse" && mode != "fine") {
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
  }
  if (out.empty()) out = "frames_" + mode;

  try {
    // Grid and particles exactly as in the CPU main.cpp.
    const int baseRes = mode == "fine" ? scene::kBaseRes << (scene::kLevels - 1) : scene::kBaseRes;
    const int levels = mode == "adaptive" ? scene::kLevels : 1;
    AdaptiveGrid grid(baseRes, levels);
    const real finestDx = grid.dx(grid.finestLevel());
    grid.build([&](int /*I*/, int J) {
      const real y = (J + 0.5) * finestDx;
      const bool nearShelf = y > scene::kShelfY0 - scene::kRefineBand &&
                             y < scene::kShelfY1 + scene::kRefineBand;
      return nearShelf ? grid.finestLevel() : 0;
    });

    WaterSim cpu(grid, WaterParams{}, isSolid, scene::kWall);
    cpu.addBlock(Vec2(scene::kBlockLo[0], scene::kBlockLo[1]),
                 Vec2(scene::kBlockHi[0], scene::kBlockHi[1]));

    cudaDeviceProp device{};
    gpu::check(cudaGetDeviceProperties(&device, 0));
    std::printf("GPU: %s, mode %s, %zu particles\n", device.name, mode.c_str(),
                cpu.particles().size());
    if (timing && useGraph) {
      std::printf("--timing: per-stage events cannot go into a CUDA graph; using --no-graph\n");
      useGraph = false;
    }
    GpuWaterSim sim(grid, WaterParams{}, scene::kWall, cpu.particles(), useGraph);
    // Graph mode overlaps frames: frame f+1 is queued before frame f's output is processed,
    // so rendering and stats run on the host while the GPU simulates the next frame.
    const bool overlap = sim.usesGraph();
    std::printf("execution: %s\n",
                sim.usesGraph() ? "graph (one CUDA graph launch per frame, output overlapped)"
                                : "eager (direct launches, one host sync per substep)");
    gpu::StageTimer& timer = sim.timer();
    timer.setEnabled(timing);

    if (render) std::filesystem::create_directories(out);
    const real frameDt = 1.0 / 60;
    std::vector<Particle> host;
    std::ofstream csv;
    if (!csvPath.empty()) {
      csv.open(csvPath);
      csv << "mode,frame,steps,particles,gpu_ms,cpu_ms\n";  // cpu_ms empty without --compare
    }
    std::ofstream timingCsv;
    if (!timingCsvPath.empty()) {
      timingCsv.open(timingCsvPath);
      timingCsv << "mode,frame,steps,particles,wall_ms,gpu_busy_ms";
      for (int i = 0; i < gpu::kStageCount; i++) {
        const char* n = gpu::stageName(gpu::Stage(i));
        timingCsv << ',' << n << "_calls," << n << "_gpu_ms," << n << "_host_ms";
      }
      timingCsv << '\n';
    }
    // Run totals skip frame 0 when there is more than one frame: it creates the event
    // pool and pays one-time CUDA and CUB setup.
    gpu::StageTotals timed;
    double timedWallMs = 0;
    long timedSteps = 0;
    int timedFrames = 0;

    // Per-frame time is GPU time from the frame's first substep to its last (events on
    // the sim stream), so it is comparable between modes and excludes output work that
    // overlaps the next frame. The loop wall time below is the end-to-end throughput.
    double simWallMs = 0;
    int prevSteps = 0, totalSteps = 0;
    const auto loopStart = std::chrono::steady_clock::now();
    if (frames > 0) sim.enqueueFrame(frameDt);
    for (int f = 0; f < frames; f++) {
      if (overlap && f + 1 < frames) sim.enqueueFrame(frameDt);
      const GpuWaterSim::FrameOutput frame = sim.collectFrame();
      const double ms = frame.gpuMs;
      simWallMs += ms;
      totalSteps = frame.steps;
      host.assign(frame.particles, frame.particles + frame.count);

      if (render) {
        gpu::ScopedStage stage(timer, gpu::Stage::Render);
        char path[512];
        std::snprintf(path, sizeof(path), "%s/frame_%04d.ppm", out.c_str(), f);
        renderParticles(grid, host, isSolid, path, 768);
      }
      if (timing) {
        const gpu::StageTotals t = timer.flush();
        if (f > 0 || frames == 1) {
          timed.add(t);
          timedWallMs += ms;
          timedSteps += frame.steps - prevSteps;
          timedFrames++;
        }
        if (timingCsv.is_open()) {
          timingCsv << mode << ',' << f << ',' << frame.steps << ',' << host.size() << ',' << ms
                    << ',' << t.gpuSum();
          for (int i = 0; i < gpu::kStageCount; i++)
            timingCsv << ',' << t.calls[i] << ',' << t.gpuMs[i] << ',' << t.hostMs[i];
          timingCsv << '\n';
          timingCsv.flush();
        }
      }
      prevSteps = frame.steps;
      print("gpu", f, frame.steps, host.size(), stats(host), ms);
      if (csv.is_open()) csv << mode << ',' << f << ',' << frame.steps << ',' << host.size() << ',' << ms << ',';

      double cms = 0;
      if (compare) {
        const auto c0 = std::chrono::steady_clock::now();
        cpu.advance(frameDt);
        cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        print("cpu", f, cpu.steps(), cpu.particles().size(), stats(cpu.particles()), cms);
      }
      if (csv.is_open()) {
        if (compare) csv << cms;
        csv << '\n';
        csv.flush();
      }
      std::fflush(stdout);
      if (!overlap && f + 1 < frames) sim.enqueueFrame(frameDt);
    }
    const double loopWallMs = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - loopStart).count();
    // Sim wall: sum of per-frame GPU spans. Loop wall: the whole frame loop, including
    // output, stats and --compare (and, in graph mode, overlapped with the simulation).
    std::printf("\ntotal sim wall time: %.3f ms over %d frames, %d steps (%.3f ms/frame, %.2f us/step)\n",
                simWallMs, frames, totalSteps, simWallMs / std::max(frames, 1),
                1e3 * simWallMs / std::max(totalSteps, 1));
    std::printf("total loop wall time: %.3f ms\n", loopWallMs);
    if (timing) printTimingSummary(timed, timedWallMs, timedSteps, timedFrames);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
  return 0;
}
