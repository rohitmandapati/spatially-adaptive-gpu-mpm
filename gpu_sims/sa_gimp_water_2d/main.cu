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

}  // namespace

int main(int argc, char** argv) {
  int frames = 300;
  std::string mode = "adaptive";  // adaptive | coarse | fine
  std::string out, csvPath, dumpPath;
  bool render = true, compare = false, cpuOnly = false, sort = true, profile = false, tiling = true;
  int base = scene::kBaseRes;
  for (int a = 1; a < argc; a++) {
    if (!std::strcmp(argv[a], "-n") && a + 1 < argc) frames = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--mode") && a + 1 < argc) mode = argv[++a];
    else if (!std::strcmp(argv[a], "--out") && a + 1 < argc) out = argv[++a];
    else if (!std::strcmp(argv[a], "--csv") && a + 1 < argc) csvPath = argv[++a];
    else if (!std::strcmp(argv[a], "--no-render")) render = false;
    else if (!std::strcmp(argv[a], "--compare")) compare = true;
    else if (!std::strcmp(argv[a], "--cpu-only")) cpuOnly = true;
    else if (!std::strcmp(argv[a], "--no-sort")) sort = false;
    else if (!std::strcmp(argv[a], "--no-tiling")) tiling = false;
    else if (!std::strcmp(argv[a], "--profile")) profile = true;
    else if (!std::strcmp(argv[a], "--base-res") && a + 1 < argc) base = std::atoi(argv[++a]);
    else if (!std::strcmp(argv[a], "--dump-particles") && a + 1 < argc) dumpPath = argv[++a];
    else {
      std::printf("usage: %s [-n frames] [--mode adaptive|coarse|fine] [--out DIR] [--csv FILE] "
                  "[--no-render] [--compare] [--cpu-only] [--no-sort] [--no-tiling] [--profile] [--base-res N]\n"
                  "       [--dump-particles FILE]\n"
                  "  --out DIR    frame directory (default frames_<mode>)\n"
                  "  --csv FILE   write per-frame timings (frame,particles,gpu_ms,cpu_ms); the build\n"
                  "               and run configuration goes to FILE.meta\n"
                  "  --no-render  skip writing frames\n"
                  "  --compare    also run the CPU sim and print its stats each frame\n"
                  "  --cpu-only   run only the CPU sim (no GPU needed); csv gpu_ms is left empty\n"
                  "  --profile    add per-phase GPU ms columns to the csv (CUDA events)\n"
                  "  --no-tiling  use the baseline global-atomic P2G kernel (GPU)\n"
                  "  --no-sort    disable the periodic spatial sort of particles (GPU)\n"
                  "  --base-res N coarsest cells per side (default 64); N=128 gives ~4x the particles\n"
                  "  --dump-particles FILE  write the final particle state (full precision CSV, GPU)\n",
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
    const int baseRes = mode == "fine" ? base << (scene::kLevels - 1) : base;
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

    if (cpuOnly) {
      const real frameDt = 1.0 / 60;
      std::ofstream csv(csvPath);
      csv << "mode,frame,steps,particles,gpu_ms,cpu_ms\n";
      for (int f = 0; f < frames; f++) {
        const auto c0 = std::chrono::steady_clock::now();
        cpu.advance(frameDt);
        const double cms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        print("cpu", f, cpu.steps(), cpu.particles().size(), stats(cpu.particles()), cms);
        csv << mode << ',' << f << ',' << cpu.steps() << ',' << cpu.particles().size() << ",," << cms << '\n';
        csv.flush();
        std::fflush(stdout);
      }
      return 0;
    }

    cudaDeviceProp device{};
    gpu::check(cudaGetDeviceProperties(&device, 0));
    std::printf("GPU: %s (sm_%d%d), mode %s, %zu particles, grid layout %s, compact G2P %d, "
                "P2G threads %d, warp P2G %s, sort %s\n",
                device.name, device.major, device.minor, mode.c_str(), cpu.particles().size(),
                GpuWaterSim::gridLayout(), int(GpuWaterSim::compactG2P()),
                GpuWaterSim::p2gThreads(), tiling ? "on" : "off", sort ? "on" : "off");
    if (!csvPath.empty()) {  // companion metadata; the CSV columns stay unchanged
      std::ofstream meta(csvPath + ".meta");
      meta << "device=" << device.name << "\ncompute_capability=" << device.major << '.'
           << device.minor << "\ngrid_layout=" << GpuWaterSim::gridLayout()
           << "\ncompact_g2p=" << int(GpuWaterSim::compactG2P())
           << "\np2g_threads=" << GpuWaterSim::p2gThreads()
           << "\nwarp_p2g=" << (tiling ? "on" : "off") << "\nsort=" << (sort ? "on" : "off")
           << "\nprofile=" << (profile ? "on" : "off") << "\nmode=" << mode
           << "\nbase_res=" << base << "\nframes=" << frames << '\n';
    }
    GpuWaterSim sim(grid, WaterParams{}, scene::kWall, cpu.particles());
    if (!sort) sim.setSortInterval(0);
    sim.enableProfile(profile);
    sim.setTiling(tiling);

    if (render) std::filesystem::create_directories(out);
    const real frameDt = 1.0 / 60;
    std::vector<Particle> host;
    std::ofstream csv;
    if (!csvPath.empty()) {
      csv.open(csvPath);
      csv << "mode,frame,steps,particles,gpu_ms,cpu_ms";  // cpu_ms empty without --compare
      if (profile)
        for (int p = 0; p < GpuWaterSim::kNumPhases; p++) csv << ",ms_" << GpuWaterSim::phaseName(p);
      csv << '\n';
    }

    for (int f = 0; f < frames; f++) {
      gpu::check(cudaDeviceSynchronize());
      const auto t0 = std::chrono::steady_clock::now();
      sim.advance(frameDt);
      gpu::check(cudaDeviceSynchronize());
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      sim.download(host);
      if (render) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/frame_%04d.ppm", out.c_str(), f);
        renderParticles(grid, host, isSolid, path, 768);
      }
      print("gpu", f, sim.steps(), host.size(), stats(host), ms);
      if (csv.is_open()) csv << mode << ',' << f << ',' << sim.steps() << ',' << host.size() << ',' << ms << ',';

      double cms = 0;
      if (compare) {
        const auto c0 = std::chrono::steady_clock::now();
        cpu.advance(frameDt);
        cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
        print("cpu", f, cpu.steps(), cpu.particles().size(), stats(cpu.particles()), cms);
      }
      if (csv.is_open()) {
        if (compare) csv << cms;
        if (profile)
          for (double t : sim.takeProfile()) csv << ',' << t;
        csv << '\n';
        csv.flush();
      }
      std::fflush(stdout);
    }
    if (!dumpPath.empty()) {
      sim.download(host);
      FILE* dump = std::fopen(dumpPath.c_str(), "w");
      if (!dump) throw std::runtime_error("cannot write " + dumpPath);
      std::fprintf(dump, "x,y,vx,vy,Cxx,Cxy,Cyx,Cyy,J,mass,vol0,type\n");
      for (const Particle& p : host)
        std::fprintf(dump, "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d\n",
                     p.x.x, p.x.y, p.v.x, p.v.y, p.C.xx, p.C.xy, p.C.yx, p.C.yy, p.J, p.mass,
                     p.vol0, p.type);
      std::fclose(dump);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
  return 0;
}
