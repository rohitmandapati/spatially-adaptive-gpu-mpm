#pragma once
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// Same scene as cpu_sims/sa_gimp_water_2d/main.cpp; keep the two in sync.
namespace scene {
constexpr int kBaseRes = 64;            // coarsest cells per side
constexpr int kLevels = 3;              // finest dx = 1 / 256
constexpr double kWall = 2.0 / 64;      // slip walls within this distance of the box
constexpr double kShelfY0 = 0.43, kShelfY1 = 0.45;
constexpr double kSlitPitch = 0.05, kSlitWidth = 3.0 / 256;
constexpr double kRefineBand = 0.04;    // refine within this distance of the shelf
constexpr double kBlockLo[2] = {0.2, 0.6}, kBlockHi[2] = {0.8, 0.9};  // initial water

HD inline bool isSolid(double x, double y) {
  if (y < kShelfY0 || y > kShelfY1) return false;
  return fmod(x, kSlitPitch) > kSlitWidth;  // slits at multiples of the pitch
}
}  // namespace scene
