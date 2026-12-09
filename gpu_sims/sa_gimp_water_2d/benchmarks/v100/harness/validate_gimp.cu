#include <cstdlib>
// External validation driver: compiles directly against an unchanged checkout.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "scene.h"
#include "water_sim.cuh"

namespace {
void printBuildConfiguration() {
#ifdef MPM_PARTICLE_LAYOUT_AOSOA
  constexpr int tileSize = gpu::kParticleTileSize;
  static_assert(tileSize == MPM_PARTICLE_TILE_SIZE, "AoSoA tile definition mismatch");
#else
  constexpr int tileSize = 0;
#endif
#ifdef MPM_P2G_THREADS
  constexpr int p2gThreads = MPM_P2G_THREADS;
#else
  constexpr int p2gThreads = 256;  // Original fixed launch configuration.
#endif
#ifdef MPM_COMPACT_G2P
  constexpr int compactG2P = MPM_COMPACT_G2P;
#else
  constexpr int compactG2P = 0;  // Original array-based G2P.
#endif
  std::cout << "BUILD_CONFIG {\"particle_layout\":\"" << MPM_VALIDATION_PARTICLE_LAYOUT
            << "\",\"particle_tile_size\":" << tileSize
            << ",\"p2g_threads\":" << p2gThreads
            << ",\"compact_g2p\":" << compactG2P << "}\n";
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
std::array<double, 11> values(const Particle& p) {
  return {p.x.x, p.x.y, p.v.x, p.v.y, p.C.xx, p.C.xy, p.C.yx, p.C.yy,
          p.J, p.mass, p.vol0};
}
struct Summary {
  long double mass = 0, vol0 = 0, mx = 0, my = 0, px = 0, py = 0, kinetic = 0;
  std::array<size_t, 3> types{};
  double minJ = 1e300, maxJ = -1e300;
};
Summary inspect(const std::vector<Particle>& state, int levels,
                long double mass0, long double vol0) {
  require(!state.empty(), "empty particle state");
  Summary s;
  for (size_t i = 0; i < state.size(); ++i) {
    const auto& p = state[i];
    for (double value : values(p))
      require(std::isfinite(value), "nonfinite state at particle " + std::to_string(i));
    require(p.type >= 0 && p.type < levels, "invalid particle type");
    require(p.mass > 0 && p.vol0 > 0 && p.J > 0, "nonpositive mass, volume or J");
    require(p.x.x >= 0 && p.x.x <= 1 && p.x.y >= 0 && p.x.y <= 1,
            "particle outside unit domain");
    ++s.types[p.type];
    s.mass += p.mass; s.vol0 += p.vol0;
    s.mx += (long double)p.mass * p.x.x; s.my += (long double)p.mass * p.x.y;
    s.px += (long double)p.mass * p.v.x; s.py += (long double)p.mass * p.v.y;
    s.kinetic += 0.5L * p.mass * (p.v.x * p.v.x + p.v.y * p.v.y);
    s.minJ = std::min(s.minJ, p.J); s.maxJ = std::max(s.maxJ, p.J);
  }
  if (mass0 > 0)
    require(std::abs(s.mass - mass0) <= 2e-11L * mass0,
            "relative mass error exceeds 2e-11");
  if (vol0 > 0)
    require(std::abs(s.vol0 - vol0) <= 2e-11L * vol0,
            "relative reference-volume error exceeds 2e-11");
  return s;
}
void writeState(const std::filesystem::path& path, const std::vector<Particle>& state) {
  std::ofstream out(path);
  require(bool(out), "cannot write " + path.string());
  out << std::setprecision(17)
      << "type,x,y,vx,vy,Cxx,Cxy,Cyx,Cyy,J,mass,vol0\n";
  for (const auto& p : state) {
    out << p.type;
    for (double value : values(p)) out << ',' << value;
    out << '\n';
  }
}
void writeSummary(std::ofstream& out, const std::string& stage, int frame, int steps,
                  size_t n, const Summary& s) {
  out << stage << ',' << frame << ',' << steps << ',' << n << ',' << s.mass << ','
      << s.vol0 << ',' << s.mx / s.mass << ',' << s.my / s.mass << ','
      << s.px << ',' << s.py << ',' << s.kinetic << ',' << s.minJ << ',' << s.maxJ;
  for (auto ntype : s.types) out << ',' << ntype;
  out << '\n'; out.flush();
}
void configureGrid(AdaptiveGrid& grid) {
  const double h = grid.dx(grid.finestLevel());
  grid.build([&](int, int j) {
    double y = (j + 0.5) * h;
    return y > scene::kShelfY0 - scene::kRefineBand &&
                   y < scene::kShelfY1 + scene::kRefineBand
               ? grid.finestLevel() : 0;
  });
}
void selectTransfer(GpuWaterSim& sim, int tiling) {
#ifdef HAVE_TILING
  if (tiling >= 0) sim.setTiling(tiling != 0);
#else
  (void)sim;
  require(tiling < 0, "--tiling requires a branch exposing setTiling");
#endif
}

// Test storage through the public API, without knowing whether device storage
// is AoS or SoA. Never compare struct padding; it is not particle state.
double compareParticleStates(std::vector<Particle> expected, std::vector<Particle> actual,
                             const std::string& label, bool canonical) {
  require(expected.size() == actual.size(), label + ": wrong particle count");
  if (canonical) {
    auto identityOrder = [](const Particle& a, const Particle& b) {
      return std::tie(a.mass, a.vol0) < std::tie(b.mass, b.vol0);
    };
    std::sort(expected.begin(), expected.end(), identityOrder);
    std::sort(actual.begin(), actual.end(), identityOrder);
    for (size_t i = 1; i < expected.size(); ++i)
      require(expected[i - 1].mass != expected[i].mass || expected[i - 1].vol0 != expected[i].vol0,
              label + ": ambiguous fixture identity");
  }
  double maxError = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    require(expected[i].type == actual[i].type, label + ": wrong type at " + std::to_string(i));
    const auto a = values(expected[i]), b = values(actual[i]);
    for (size_t k = 0; k < a.size(); ++k) {
      const double error = std::abs(a[k] - b[k]);
      require(std::isfinite(b[k]) && error <= 3e-10 + 3e-9 * std::abs(a[k]),
              label + ": wrong field " + std::to_string(k) + " at particle " + std::to_string(i));
      maxError = std::max(maxError, error);
    }
  }
  return maxError;
}

Particle taggedParticle(int id) {
  Particle p;
  p.v = Vec2(0.002 * (id % 11 - 5), 0.003 * (id % 7 - 3));
  p.C = Mat2{0.02 + id / 65536.0, -0.03 - id / 32768.0,
             0.01 + id / 16384.0, -0.04 + id / 8192.0};
  p.J = 0.98 + id / 65536.0;
  return p;
}

void wideStencilCpuCase(const std::filesystem::path& out, int tiling) {
  AdaptiveGrid grid(8, 5);
  grid.build([&](int, int j) { return j >= grid.res(4) / 2 ? 4 : 0; });
  WaterParams params;
  params.gravity = Vec2(1, 3);
  WaterSim cpu(grid, params,
               [](const Vec2& x) { return scene::isSolid(x.x, x.y); }, scene::kWall);
  // Public seeding creates one coarse particle below the fine half-domain.
  // Its box touches that fine region, giving L/dx=8. Two CPU warm-up steps
  // create nonzero velocity/gradient/volume change and shift both support
  // endpoints off exact grid lines: the stencil is the maximum 10 by 10.
  cpu.addBlock(Vec2(0.03, 0.46), Vec2(0.04, 0.48));
  require(cpu.particles().size() == 1, "wide stencil fixture seed count");
  cpu.step(1e-6);
  cpu.step(1e-6);
  auto checkSupport = [&](const std::vector<Particle>& particles) {
    require(particles.size() == 1 && particles[0].type == 0,
            "wide stencil fixture changed particle identity");
    const auto& p = particles[0];
    const double side = 0.5 * grid.dx(p.type);
    const Vec2 half(side / 2, side / 2);
    const int level = grid.finestLeafLevelIn(p.x - half, p.x + half);
    const auto sx = gimpStencil1D(p.x.x, side, grid.dx(level));
    const auto sy = gimpStencil1D(p.x.y, side, grid.dx(level));
    require(grid.leafLevelAt(p.x) == 0 && level == 4 &&
                sx.count == Stencil1D::kMax && sy.count == Stencil1D::kMax,
            "wide stencil fixture must exercise full 10x10 support");
    require(std::abs(p.v.x) > 1e-8 && std::abs(p.v.y) > 1e-8 &&
                std::abs(p.C.xx) > 1e-7 && std::abs(p.J - 1) > 1e-12,
            "wide stencil fixture lacks nontrivial dynamics");
  };
  checkSupport(cpu.particles());
  GpuWaterSim candidate(grid, params, scene::kWall, cpu.particles());
  candidate.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  candidate.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  candidate.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  candidate.checkFusedDt(true);
  selectTransfer(candidate, tiling);
  candidate.setSortInterval(0);
  std::vector<Particle> state;
  double maximum = 0;
  for (int step = 0; step < 2; ++step) {
    cpu.step(1e-6);
    candidate.step(1e-6);
    candidate.download(state);
    checkSupport(cpu.particles());
    checkSupport(state);
    maximum = std::max(maximum, compareParticleStates(cpu.particles(), state,
                                                       "wide stencil CPU/GPU", false));
  }
  writeState(out / "wide_cpu.csv", cpu.particles());
  writeState(out / "wide_gpu.csv", state);
  std::cout << "PASS wide stencil CPU comparison: levels=5, particles=1, support=10x10, "
               "steps=2, sort=off, max_abs=" << maximum << '\n';
}

void layoutRegressionCases(const std::filesystem::path& out, int tiling) {
  // A fixed small adaptive grid makes these checks identical in every outer
  // scene mode, including baseline branches without the optional tiling API.
  AdaptiveGrid grid(16, 3);
  configureGrid(grid);
  WaterParams params;
  params.gravity = Vec2(0, 0);
  for (int count : {0, 1, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257}) {
    std::vector<Particle> seeds;
    for (int i = 0; i < count; ++i) {
      Particle p = taggedParticle(i);
      p.x = Vec2((i + 0.25) / (count + 1), (i + 0.75) / (count + 1));
      p.v.x = i % 2 ? -0.0 : 0.0;
      p.v.y = (i + 1) / 1024.0;
      p.mass = (i + 1) / 1048576.0;
      p.vol0 = (i + 3) / 2097152.0;
      p.type = i % 3;
      seeds.push_back(p);
    }
    GpuWaterSim sim(grid, params, scene::kWall, seeds);
  sim.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  sim.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  sim.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  sim.checkFusedDt(true);
    std::vector<Particle> downloaded;
    sim.download(downloaded);
    require(downloaded.size() == seeds.size(), "layout roundtrip count mismatch");
    for (size_t i = 0; i < seeds.size(); ++i) {
      require(seeds[i].type == downloaded[i].type, "layout roundtrip type mismatch");
      const auto expected = values(seeds[i]), actual = values(downloaded[i]);
      for (size_t k = 0; k < expected.size(); ++k)
        require(std::memcmp(&expected[k], &actual[k], sizeof(double)) == 0,
                "layout exact roundtrip count " + std::to_string(count) + " particle " +
                    std::to_string(i) + " field " + std::to_string(k));
    }
  }
  std::cout << "PASS layout roundtrip: cases=15, fields=12, max_count=257, exact_bits=1\n";

  double sortError = 0;
  for (int count : {31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257}) {
    std::vector<Particle> seeds;
    const int rows = (count + 16) / 17;
    for (int i = 0; i < count; ++i) {
      const int shuffled = (73 * i + 19) % count;
      Particle p = taggedParticle(i);
      p.x = Vec2(0.2 + 0.6 * (shuffled % 17 + 0.5) / 17,
                 0.65 + 0.22 * (shuffled / 17 + 0.5) / rows);
      p.type = 0;
      p.mass = (1 + i / 1024.0) / 4096.0;
      p.vol0 = (1 + i / 2048.0) / 4096.0;
      seeds.push_back(p);
    }
    GpuWaterSim unsorted(grid, params, scene::kWall, seeds);
  unsorted.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  unsorted.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  unsorted.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  unsorted.checkFusedDt(true);
    GpuWaterSim sorted(grid, params, scene::kWall, seeds);
  sorted.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  sorted.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  sorted.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  sorted.checkFusedDt(true);
    selectTransfer(unsorted, tiling); selectTransfer(sorted, tiling);
    unsorted.setSortInterval(0); sorted.setSortInterval(1);
    unsorted.step(1e-7); sorted.step(1e-7);
    std::vector<Particle> reference, candidate;
    unsorted.download(reference); sorted.download(candidate);
    require(reference.size() == seeds.size() && candidate.size() == seeds.size(),
            "layout sort fixture changed count");
    bool moved = false;
    for (size_t i = 0; i < candidate.size(); ++i) moved |= candidate[i].mass != reference[i].mass;
    require(moved, "layout sort fixture did not produce a nontrivial permutation");
    sortError = std::max(sortError, compareParticleStates(reference, candidate, "layout sort", true));
    writeState(out / ("layout_sort_" + std::to_string(count) + ".csv"), candidate);
  }
  std::cout << "PASS layout sort permutation: cases=12, fields=12, max_count=257, max_abs="
            << sortError << '\n';

  // 257 coarse survivors interleaved with fine groups of 5, 8, and 3 particles.
  // On step 20 the first group produces one merged record + a survivor, the
  // second produces two records, and the third cannot merge. Input and output
  // both cross a 256-thread boundary; group members are noncontiguous in input.
  std::vector<Particle> seeds;
  std::vector<std::vector<size_t>> groups(3);
  int fine = 0;
  const double h = grid.dx(1);
  for (int i = 0; i < 273; ++i) {
    Particle p = taggedParticle(i);
    if (i % 17 == 0 && fine < 16) {
      const int group = fine < 5 ? 0 : (fine < 13 ? 1 : 2);
      const int member = fine - (group == 0 ? 0 : (group == 1 ? 5 : 13));
      const double centerX = (std::floor((0.30 + group * 0.22) / h) + 0.5) * h;
      const double centerY = (std::floor(0.80 / h) + 0.5) * h;
      p.x = Vec2(centerX + (member % 3 - 1) * h / 12,
                 centerY + (member / 3 - 1) * h / 12);
      p.type = 1;
      p.mass = (1 + i / 4096.0) / 4096.0;
      groups[group].push_back(seeds.size());
      ++fine;
    } else {
      p.x = Vec2(0.12 + 0.76 * (i % 19 + 0.5) / 19,
                 0.65 + 0.24 * (i / 19 + 0.5) / 15);
      p.type = 0;
      p.mass = (2 + i / 4096.0) / 1024.0;
    }
    p.vol0 = p.mass * (1 + i / 8192.0);
    seeds.push_back(p);
  }
  const auto initial = inspect(seeds, 3, 0, 0);
  GpuWaterSim compacted(grid, params, scene::kWall, seeds);
  compacted.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  compacted.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  compacted.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  compacted.checkFusedDt(true);
  selectTransfer(compacted, tiling);
  compacted.setSortInterval(0);
  for (int i = 0; i < 19; ++i) compacted.step(1e-7);
  std::vector<Particle> beforeMerge;
  compacted.download(beforeMerge);
  require(beforeMerge.size() == seeds.size(), "layout merge fixture changed before step 20");

  // Restarting the public simulation resets its step counter. One step performs
  // the same physical update but cannot invoke the periodic step-20 merge.
  GpuWaterSim physicsOnly(grid, params, scene::kWall, beforeMerge);
  physicsOnly.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  physicsOnly.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  physicsOnly.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  physicsOnly.checkFusedDt(true);
  selectTransfer(physicsOnly, tiling);
  physicsOnly.setSortInterval(0);
  physicsOnly.step(1e-7);
  std::vector<Particle> unmerged;
  physicsOnly.download(unmerged);
  require(unmerged.size() == seeds.size(), "layout no-merge reference changed count");
  for (const auto& ids : groups) {
    const Particle& first = unmerged[ids.front()];
    for (size_t id : ids)
      require(unmerged[id].type == 1 &&
                  int(unmerged[id].x.x / h) == int(first.x.x / h) &&
                  int(unmerged[id].x.y / h) == int(first.x.y / h),
              "layout merge fixture crossed a group cell boundary");
  }
  std::vector<bool> removed(seeds.size(), false);
  std::vector<Particle> merged;
  for (const auto& quartet : {std::array<size_t, 4>{groups[0][0], groups[0][1], groups[0][2], groups[0][3]},
                              std::array<size_t, 4>{groups[1][0], groups[1][1], groups[1][2], groups[1][3]},
                              std::array<size_t, 4>{groups[1][4], groups[1][5], groups[1][6], groups[1][7]}}) {
    Particle expected;
    expected.type = 0;
    expected.J = 0;
    for (size_t id : quartet) {
      const Particle& p = unmerged[id];
      expected.mass += p.mass; expected.vol0 += p.vol0;
      expected.x += p.mass * p.x; expected.v += p.mass * p.v;
      expected.C += p.mass * p.C; expected.J += p.vol0 * p.J;
      removed[id] = true;
    }
    expected.x = expected.x / expected.mass;
    expected.v = expected.v / expected.mass;
    expected.C = (1 / expected.mass) * expected.C;
    expected.J /= expected.vol0;
    merged.push_back(expected);
  }
  std::vector<Particle> expected;
  for (size_t i = 0; i < unmerged.size(); ++i) if (!removed[i]) expected.push_back(unmerged[i]);
  require(expected.size() == 261 && merged.size() == 3, "layout expected compaction shape changed");
  expected.insert(expected.end(), merged.begin(), merged.end());
  compacted.step(1e-7);
  std::vector<Particle> actual;
  compacted.download(actual);
  inspect(actual, 3, initial.mass, initial.vol0);
  const double mergeError = compareParticleStates(expected, actual, "layout mixed compaction", true);
  writeState(out / "layout_compaction_expected.csv", expected);
  writeState(out / "layout_compaction_actual.csv", actual);
  std::cout << "PASS layout mixed compaction: input=273, survivors=261, merged=3, output=264, max_abs="
            << mergeError << '\n';
  std::cout << "PASS layout regression suite: checks=3\n";
}

void syntheticCases(AdaptiveGrid& grid, const std::filesystem::path& out, int tiling) {
  WaterParams params;
  params.gravity = Vec2(0, 0);
  std::vector<Particle> state;
  // A coarse particle centered entirely inside a refined band must split twice.
  Particle p;
  p.x = Vec2(0.30, 0.475);
  p.mass = p.vol0 = std::pow(0.5 * grid.dx(0), 2);
  require(grid.leafLevelAt(p.x) == 2, "synthetic split seed is not in fine region");
  GpuWaterSim split(grid, params, scene::kWall, {p});
  split.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  split.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  split.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  split.checkFusedDt(true);
  selectTransfer(split, tiling);
  split.setSortInterval(1);
  split.step(1e-7);
  split.download(state);
  inspect(state, 3, p.mass, p.vol0);
  require(state.size() == 16, "synthetic two-level split did not create 16 particles");
  for (const auto& child : state) require(child.type == 2, "wrong split child type");
  writeState(out / "synthetic_split.csv", state);

  // Four fine particles within one level-1 cell in a coarse leaf must merge.
  std::vector<Particle> seeds;
  const double h = grid.dx(1), q = h / 8;
  const Vec2 center((std::floor(0.30 / h) + 0.5) * h,
                    (std::floor(0.80 / h) + 0.5) * h);
  for (int y : {-1, 1}) for (int x : {-1, 1}) {
    Particle m;
    m.type = 1; m.x = center + Vec2(x * q, y * q);
    m.mass = m.vol0 = h * h / 4;
    seeds.push_back(m);
  }
  auto initial = inspect(seeds, 3, 0, 0);
  GpuWaterSim merge(grid, params, scene::kWall, seeds);
  merge.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  merge.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  merge.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  merge.checkFusedDt(true);
  selectTransfer(merge, tiling);
  merge.setSortInterval(1);
  for (int i = 0; i < 20; ++i) merge.step(1e-7);
  merge.download(state);
  inspect(state, 3, initial.mass, initial.vol0);
  require(state.size() == 1 && state.front().type == 0,
          "synthetic merge did not create one coarse particle");
  writeState(out / "synthetic_merge.csv", state);
  std::cout << "PASS synthetic split 1->16, merge 4->1, sort every step\n";
}
#ifdef HAVE_TILING
double comparePairedSeeds(AdaptiveGrid& grid, int levels,
                          const std::vector<Particle>& seeds, int steps,
                          const std::string& name, const std::filesystem::path& out) {
  const auto initial = inspect(seeds, levels, 0, 0);
  GpuWaterSim direct(grid, WaterParams{}, scene::kWall, seeds);
  direct.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  direct.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  direct.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  direct.checkFusedDt(true);
  GpuWaterSim tiled(grid, WaterParams{}, scene::kWall, seeds);
  tiled.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  tiled.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  tiled.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  tiled.checkFusedDt(true);
  direct.setTiling(false); tiled.setTiling(true);
  direct.setSortInterval(0); tiled.setSortInterval(0);
  std::vector<Particle> reference, candidate;
  double maxError = 0;
  for (int step = 0; step < steps; ++step) {
    direct.step(1e-6); tiled.step(1e-6);
    direct.download(reference); tiled.download(candidate);
    inspect(reference, levels, initial.mass, initial.vol0);
    inspect(candidate, levels, initial.mass, initial.vol0);
    require(reference.size() == seeds.size() && candidate.size() == seeds.size(),
            name + ": seed count changed; particle identity is no longer stable");
    for (size_t i = 0; i < seeds.size(); ++i) {
      require(reference[i].type == candidate[i].type, name + ": paired type mismatch");
      auto a = values(reference[i]), b = values(candidate[i]);
      for (size_t k = 0; k < a.size(); ++k) {
        const double error = std::abs(a[k] - b[k]);
        maxError = std::max(maxError, error);
        require(error <= 3e-10 + 3e-9 * std::abs(a[k]),
                name + ": direct/tiled mismatch at step " + std::to_string(step) +
                    " particle " + std::to_string(i) + " component " + std::to_string(k));
      }
    }
  }
  writeState(out / (name + "_direct.csv"), reference);
  writeState(out / (name + "_tiled.csv"), candidate);
  return maxError;
}

void pairedTiling(AdaptiveGrid& grid, int levels, const std::filesystem::path& out) {
  WaterSim seeder(grid, WaterParams{},
                  [](const Vec2& x) { return scene::isSolid(x.x, x.y); }, scene::kWall);
  seeder.addBlock(Vec2(0.08, 0.30), Vec2(0.92, 0.58));
  std::vector<Particle> seeds = seeder.particles();
  // Place coarse boxes across level boundaries, including x-tile boundaries.
  // No particle center crosses a leaf boundary during the six tiny steps.
  if (levels == 3) {
    const int r = 1 << 10;
    int previous = grid.leafLevelAt(Vec2(0.5, 0));
    for (int j = 1; j < r; ++j) {
      const double y = double(j) / r;
      int level = grid.leafLevelAt(Vec2(0.5, y));
      if (level != previous) {
        Particle p;
        p.x = Vec2(0.5 - 1e-5, y + (level == 0 ? 1e-4 : -1e-4));
        p.type = grid.leafLevelAt(p.x);
        p.mass = p.vol0 = std::pow(grid.dx(p.type) * 0.5, 2);
        seeds.push_back(p);
      }
      previous = level;
    }
  }
  for (auto& p : seeds) {
    p.v = Vec2(0.07 * std::sin(9 * p.x.y), -0.05 * std::cos(7 * p.x.x));
    p.C = Mat2{0.03, -0.02, 0.01, 0.04};
    p.J = 0.98 + 0.01 * std::sin(5 * p.x.x + 3 * p.x.y);
  }
  const double maxError = comparePairedSeeds(grid, levels, seeds, 6, "paired", out);
  std::cout << "PASS direct/tiled: " << seeds.size()
            << " stressed interface particles, 6 steps, max_abs=" << maxError << '\n';
}

void focusedWarpCases(AdaptiveGrid& grid, int levels, const std::filesystem::path& out) {
  const double h = grid.dx(0), epsilon = 1e-4;
  const double margin = std::max(0.5 * scene::kWall, 0.25 * h) + epsilon;
  // Repeated cluster A alternates with remote/differently sized clusters, giving
  // sparse, noncontiguous matching lanes. The shifted A cluster hits shared
  // nodes at different stencil offsets and has a different 2D stencil width.
  std::vector<Vec2> anchors = {{0.25, 0.75}, {0.75, 0.75},
                               {0.25 + 0.5 * h, 0.75 + 0.5 * h},
                               {margin, 0.75}, {1 - margin, 0.75}};
  if (levels == 3) {
    const int resolution = grid.res(grid.finestLevel());
    int previous = grid.leafLevelAt(Vec2(0.5, 0));
    for (int j = 1; j < resolution; ++j) {
      const double y = double(j) / resolution;
      const int level = grid.leafLevelAt(Vec2(0.5, y));
      if (level != previous) {
        // Both centers remain on their initial side during the three tiny steps.
        // Coarse-side support boxes cross onto the fine grid, widening stencils.
        anchors.emplace_back(0.5 - epsilon, y - epsilon);
        anchors.emplace_back(0.5 + epsilon, y + epsilon);
      }
      previous = level;
    }
  }
  double maximum = 0;
  for (int count : {1, 7, 31, 32, 33, 63, 65}) {
    std::vector<Particle> seeds;
    std::set<std::tuple<int, int, int>> stencilLayouts;
    std::set<int> transferLevels;
    for (int i = 0; i < count; ++i) {
      Particle p;
      const size_t anchor = i % 2 == 0 ? 0 : 1 + (i / 2) % (anchors.size() - 1);
      p.x = anchors[anchor];
      p.type = grid.leafLevelAt(p.x);
      const double side = 0.5 * grid.dx(p.type);
      // Different contributions from equal-position peers expose dropped,
      // duplicated or stale subgroup reductions rather than cancelling them.
      p.mass = p.vol0 = side * side * (0.5 + 0.125 * (i % 5));
      p.v = Vec2(0.015 * (i % 7 - 3), 0.013 * (i % 9 - 4));
      p.C = Mat2{0.03 + i * 0.0003, -0.02, 0.01, -0.04 + i * 0.0002};
      p.J = 0.97 + 0.003 * (i % 8);
      seeds.push_back(p);
      const Vec2 half(side * 0.5, side * 0.5);
      const int level = grid.finestLeafLevelIn(p.x - half, p.x + half);
      const auto sx = gimpStencil1D(p.x.x, side, grid.dx(level));
      const auto sy = gimpStencil1D(p.x.y, side, grid.dx(level));
      stencilLayouts.emplace(level, sx.count, sy.count);
      transferLevels.insert(level);
    }
    if (count >= 7) require(stencilLayouts.size() >= 2, "focused case lacks varied stencil widths");
    if (count >= 31 && levels == 3)
      require(transferLevels.size() >= 2, "focused case lacks mixed transfer levels");
    for (int reversed = 0; reversed < 2; ++reversed) {
      if (reversed) std::reverse(seeds.begin(), seeds.end());
      const std::string name = "focused_" + std::to_string(count) +
                               (reversed ? "_reverse" : "_forward");
      const double error = comparePairedSeeds(grid, levels, seeds, 3, name, out);
      maximum = std::max(maximum, error);
      std::cout << "PASS focused direct/tiled: particles=" << count
                << ", order=" << (reversed ? "reverse" : "forward")
                << ", stencil_layouts=" << stencilLayouts.size()
                << ", transfer_levels=" << transferLevels.size()
                << ", steps=3, sort=off, max_abs=" << error << '\n';
    }
  }
  std::cout << "PASS focused warp matrix: 14 cases, max_abs=" << maximum << '\n';

  // One identical stencil per warp exercises the complete reduction tree,
  // including non-power-of-two groups and a 32-lane group followed by a tail.
  // Keep centers away from all fine-cell and stencil boundaries so even the
  // metadata construction follows identical control flow before partitioning.
  double denseMaximum = 0;
  for (int count : {3, 5, 17, 31, 32, 33}) {
    std::vector<Particle> seeds;
    std::set<std::tuple<int, int, int, int, int>> completeStencils;
    for (int i = 0; i < count; ++i) {
      Particle p;
      p.x = Vec2(0.25 + h * (0.1 + 1e-5 * (i % 7 - 3)),
                 0.75 + h * (0.1 + 1e-5 * (i % 5 - 2)));
      p.type = grid.leafLevelAt(p.x);
      const double side = 0.5 * grid.dx(p.type);
      p.mass = p.vol0 = side * side * (0.5 + 0.125 * (i % 5));
      p.v = Vec2(0.015 * (i % 7 - 3), 0.013 * (i % 9 - 4));
      p.C = Mat2{0.03 + i * 0.0003, -0.02, 0.01, -0.04 + i * 0.0002};
      p.J = 0.97 + 0.003 * (i % 8);
      seeds.push_back(p);
      const Vec2 half(side * 0.5, side * 0.5);
      const int level = grid.finestLeafLevelIn(p.x - half, p.x + half);
      const auto sx = gimpStencil1D(p.x.x, side, grid.dx(level));
      const auto sy = gimpStencil1D(p.x.y, side, grid.dx(level));
      completeStencils.emplace(level, sx.first, sy.first, sx.count, sy.count);
    }
    require(completeStencils.size() == 1,
            "dense reduction case does not have one shared stencil origin/shape");
    const double error = comparePairedSeeds(grid, levels, seeds, 3,
                                            "focused_dense_" + std::to_string(count), out);
    denseMaximum = std::max(denseMaximum, error);
    std::cout << "PASS dense direct/tiled: particles=" << count
              << ", shared_stencils=1, steps=3, sort=off, max_abs=" << error << '\n';
  }
  std::cout << "PASS dense warp matrix: 6 cases, max_abs=" << denseMaximum << '\n';
}
#endif
}  // namespace


void graphTransitions(const AdaptiveGrid& grid, const std::vector<Particle>& seeds) {
  GpuWaterSim reference(grid, WaterParams{}, scene::kWall, seeds);
  reference.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  GpuWaterSim candidate(grid, WaterParams{}, scene::kWall, seeds);
  candidate.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  reference.setGraph(false);
  candidate.checkFusedDt(true);
  for (int i = 0; i < 70; ++i) {
    const bool graph = i < 25 || i >= 35;
    const bool fused = i < 40 || i >= 50;
    const bool tiling = i < 15 || i >= 30;
    const bool profile = i >= 10 && i < 60;
    const int sort = i < 45 ? 7 : 0;
    reference.setFusedDt(fused); candidate.setFusedDt(fused);
    reference.setTiling(tiling); candidate.setTiling(tiling);
    reference.setSortInterval(sort); candidate.setSortInterval(sort);
    candidate.setGraph(graph); candidate.enableProfile(profile);
    reference.step(5e-5); candidate.step(5e-5);
    std::vector<Particle> a,b; reference.download(a); candidate.download(b);
    compareParticleStates(a,b,"graph option transitions",false);
    auto times = candidate.takeProfile();
    if (profile) require(times[GpuWaterSim::kP2G] > 0 && times[GpuWaterSim::kG2P] > 0,
                         "captured phase timing missing");
  }
  reference.setFusedDt(true); candidate.setFusedDt(true);
  reference.setSortInterval(7); candidate.setSortInterval(7);
  candidate.setGraph(true);
  for (int i = 0; i < 8; ++i) {
    candidate.setFrameGraph(i % 2 == 0 && std::getenv("MPM_TEST_NO_FRAME") == nullptr);
    candidate.enableProfile(i >= 4);
    reference.advance(1e-3); candidate.advance(1e-3);
    std::vector<Particle> a,b; reference.download(a); candidate.download(b);
    compareParticleStates(a,b,"frame graph transitions",false);
    auto times = candidate.takeProfile();
    if (i >= 4) require(times[GpuWaterSim::kP2G] > 0 && times[GpuWaterSim::kG2P] > 0,
                        "frame graph phase timing missing");
  }
  GpuWaterSim empty(grid, WaterParams{}, scene::kWall, {});
  empty.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  empty.checkFusedDt(true); empty.setSortInterval(1);
  for (int i = 0; i < 25; ++i) empty.advance(1e-4);
  require(empty.count() == 0, "empty graph changed particle count");
  std::cout << "PASS graph transitions: flags, profiling, sort/merge scheduling, empty state\n";
}

int main(int argc, char** argv) {
  try {
    std::string mode = "adaptive";
    int base = 16, frames = 60, sortInterval = 10, cpuSteps = 40;
    int tiling = -1;  // Omitted: preserve constructor policy; 0/1 explicitly select it.
    bool focusedOnly = false;
    bool layoutOnly = false;
    bool configOnly = false;
    std::filesystem::path out = "validation";
    for (int i = 1; i < argc; ++i) {
      std::string flag = argv[i];
      require(i + 1 < argc, "missing argument for " + flag);
      std::string value = argv[++i];
      if (flag == "--mode") mode = value;
      else if (flag == "--base") base = std::stoi(value);
      else if (flag == "--frames") frames = std::stoi(value);
      else if (flag == "--sort") sortInterval = std::stoi(value);
      else if (flag == "--cpu-steps") cpuSteps = std::stoi(value);
      else if (flag == "--tiling") {
        require(value == "0" || value == "1", "--tiling expects 0 or 1");
        tiling = value == "1" ? 1 : 0;
      }
      else if (flag == "--focused-only") {
        require(value == "0" || value == "1", "--focused-only expects 0 or 1");
        focusedOnly = value == "1";
      }
      else if (flag == "--layout-only") {
        require(value == "0" || value == "1", "--layout-only expects 0 or 1");
        layoutOnly = value == "1";
      }
      else if (flag == "--config-only") {
        require(value == "0" || value == "1", "--config-only expects 0 or 1");
        configOnly = value == "1";
      }
      else if (flag == "--out") out = value;
      else throw std::runtime_error("unknown flag " + flag);
    }
    printBuildConfiguration();
    if (configOnly) return 0;  // No grid construction, CUDA API, or device access.
    require(mode == "adaptive" || mode == "coarse" || mode == "fine", "invalid mode");
    require((base == 16 || base == 32) && frames >= 0 && cpuSteps > 0 && sortInterval >= 0,
            "use base 16/32, nonnegative frames/sort, and positive CPU steps");
    std::filesystem::create_directories(out);
    require(!(focusedOnly && layoutOnly), "Choose either --focused-only or --layout-only");
    if (layoutOnly) {
      layoutRegressionCases(out, tiling);
      gpu::check(cudaDeviceSynchronize());
      return 0;
    }
    const int levels = mode == "adaptive" ? 3 : 1;
    AdaptiveGrid grid(mode == "fine" ? base * 4 : base, levels);
    configureGrid(grid);
    if (focusedOnly) {
#ifdef HAVE_TILING
      focusedWarpCases(grid, levels, out);
      gpu::check(cudaDeviceSynchronize());
      return 0;
#else
      throw std::runtime_error("--focused-only needs a branch exposing setTiling");
#endif
    }
    WaterSim cpu(grid, WaterParams{},
                 [](const Vec2& x) { return scene::isSolid(x.x, x.y); }, scene::kWall);
    cpu.addBlock(Vec2(scene::kBlockLo[0], scene::kBlockLo[1]),
                 Vec2(scene::kBlockHi[0], scene::kBlockHi[1]));
    graphTransitions(grid, cpu.particles());
    const auto initial = inspect(cpu.particles(), levels, 0, 0);
    std::ofstream log(out / "summary.csv");
    require(bool(log), "cannot open summary output");
    log << std::setprecision(20)
        << "stage,frame,steps,particles,mass,vol0,com_x,com_y,px,py,kinetic,minJ,maxJ,type0,type1,type2\n";
    writeSummary(log, "initial", -1, 0, cpu.particles().size(), initial);

    // No sorting or refinement crossings in this short interval: indices retain
    // their seed identity, allowing strict comparison of every state component.
    GpuWaterSim shortRun(grid, WaterParams{}, scene::kWall, cpu.particles());
  shortRun.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  shortRun.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  shortRun.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  shortRun.checkFusedDt(true);
    selectTransfer(shortRun, tiling);
    shortRun.setSortInterval(0);
    for (int i = 0; i < cpuSteps; ++i) {
      cpu.step(5e-5);
      shortRun.step(5e-5);
    }
    std::vector<Particle> state;
    shortRun.download(state);
    const auto shortSummary = inspect(state, levels, initial.mass, initial.vol0);
    require(state.size() == cpu.particles().size(), "short CPU/GPU count mismatch");
    double maxAbs = 0, maxScaled = 0;
    for (size_t i = 0; i < state.size(); ++i) {
      require(state[i].type == cpu.particles()[i].type, "short CPU/GPU type mismatch");
      auto gpu = values(state[i]), ref = values(cpu.particles()[i]);
      for (size_t k = 0; k < gpu.size(); ++k) {
        const double difference = std::abs(gpu[k] - ref[k]);
        const double tolerance = 3e-10 + 3e-9 * std::abs(ref[k]);
        maxAbs = std::max(maxAbs, difference);
        maxScaled = std::max(maxScaled, difference / tolerance);
        require(difference <= tolerance,
                "CPU comparison failed at particle " + std::to_string(i) +
                    " component " + std::to_string(k));
      }
    }
    writeState(out / "short_gpu.csv", state);
    writeState(out / "short_cpu.csv", cpu.particles());
    writeSummary(log, "short", -1, shortRun.steps(), state.size(), shortSummary);
    std::cout << std::setprecision(12) << "PASS " << mode << " CPU comparison: "
              << cpuSteps << " fixed steps, max_abs=" << maxAbs
              << ", max_tolerance_fraction=" << maxScaled << '\n';

    // Start the physical scene afresh, with the selected sorting interval.
    WaterSim seed(grid, WaterParams{},
                  [](const Vec2& x) { return scene::isSolid(x.x, x.y); }, scene::kWall);
    seed.addBlock(Vec2(scene::kBlockLo[0], scene::kBlockLo[1]),
                  Vec2(scene::kBlockHi[0], scene::kBlockHi[1]));
    GpuWaterSim sim(grid, WaterParams{}, scene::kWall, seed.particles());
  sim.setFrameGraph(std::getenv("MPM_TEST_NO_FRAME") == nullptr);
  sim.setGraph(std::getenv("MPM_TEST_NO_GRAPH") == nullptr);
  sim.setFusedDt(std::getenv("MPM_TEST_NO_FUSED") == nullptr);
  sim.checkFusedDt(true);
    selectTransfer(sim, tiling);
    sim.setSortInterval(sortInterval);
    size_t previous = seed.particles().size(), peak = previous;
    int growthFrames = 0, decreaseFrames = 0;
    for (int frame = 0; frame < frames; ++frame) {
      sim.advance(1.0 / 60);
      sim.download(state);
      const auto s = inspect(state, levels, initial.mass, initial.vol0);
      require(state.size() <= size_t(sim.capacity()), "count exceeds capacity");
      growthFrames += state.size() > previous;
      decreaseFrames += state.size() < previous;
      previous = state.size(); peak = std::max(peak, previous);
      writeSummary(log, "long", frame, sim.steps(), state.size(), s);
    }
    if (frames > 0) writeState(out / "long_gpu.csv", state);
    if (mode == "adaptive") syntheticCases(grid, out, tiling);
    layoutRegressionCases(out, tiling);
    wideStencilCpuCase(out, tiling);
#ifdef HAVE_TILING
    pairedTiling(grid, levels, out);
    focusedWarpCases(grid, levels, out);
#endif
    gpu::check(cudaDeviceSynchronize());
    std::cout << "PASS " << mode << " invariants: frames=" << frames
              << ", steps=" << sim.steps() << ", sort_interval=" << sortInterval
              << ", tiling=" << (tiling < 0 ? "default" : (tiling ? "on" : "off"))
              << ", peak_particles=" << peak << ", growth_frames=" << growthFrames
              << ", decrease_frames=" << decreaseFrames << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
