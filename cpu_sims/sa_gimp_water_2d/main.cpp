// Adaptive GIMP water (Gao et al. 2017), 2D, CPU.
// A block of water falls onto a thin shelf perforated with slits narrower than a coarse
// cell. The grid is refined (non-graded, coarsest -> finest) around the shelf only.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include "adaptive_grid.h"
#include "render.h"
#include "water_sim.h"

namespace scene {
constexpr int kBaseRes = 64;            // coarsest cells per side
constexpr int kLevels = 3;              // finest dx = 1 / 256
constexpr real kWall = 2.0 / 64;        // slip walls within this distance of the box
constexpr real kShelfY0 = 0.43, kShelfY1 = 0.45;
constexpr real kSlitPitch = 0.05, kSlitWidth = 3.0 / 256;
constexpr real kRefineBand = 0.04;      // refine within this distance of the shelf

bool isSolid(const Vec2& x) {
  if (x.y < kShelfY0 || x.y > kShelfY1) return false;
  return std::fmod(x.x, kSlitPitch) > kSlitWidth;  // slits at multiples of the pitch
}
}  // namespace scene

int main(int argc, char** argv) {
  int frames = 300;
  std::string mode = "adaptive";  // adaptive | coarse | fine
  for (int a = 1; a < argc; a++) {
    if (!std::strcmp(argv[a], "-n") && a + 1 < argc) frames = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--mode") && a + 1 < argc) mode = argv[++a];
    else {
      std::printf("usage: %s [-n frames] [--mode adaptive|coarse|fine]\n", argv[0]);
      return 1;
    }
  }

  // "coarse" and "fine" are uniform grids at the coarsest / finest adaptive resolution.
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

  WaterSim sim(grid, WaterParams{}, scene::isSolid, scene::kWall);
  sim.addBlock(Vec2(0.2, 0.6), Vec2(0.8, 0.9));

  const std::string dir = "frames_" + mode;
  std::filesystem::create_directories(dir);
  const real frameDt = 1.0 / 60;

  // Same format as cpu_sims/water_2d/benchmark.csv, for plotting/plot_benchmarks.py.
  const std::string csvPath = "benchmark_" + mode + ".csv";
  std::ofstream csv(csvPath);
  csv << "particles,frame,time_ms\n";

  for (int f = 0; f < frames; f++) {
    const auto t0 = std::chrono::steady_clock::now();
    sim.advance(frameDt);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    char path[256];
    std::snprintf(path, sizeof(path), "%s/frame_%04d.ppm", dir.c_str(), f);
    renderFrame(grid, sim, scene::isSolid, path, 768);

    int count[4] = {0, 0, 0, 0};
    for (const Particle& p : sim.particles()) count[std::min(p.type, 3)]++;
    std::printf("frame %4d  steps %6d  particles %6zu (by type: %d %d %d)  %7.1f ms\n", f,
                sim.steps(), sim.particles().size(), count[0], count[1], count[2], ms);
    std::fflush(stdout);
    csv << sim.particles().size() << "," << f << "," << ms << "\n" << std::flush;
  }
  std::printf("Results saved to %s\n", csvPath.c_str());
  return 0;
}
