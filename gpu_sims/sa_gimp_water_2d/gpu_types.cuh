#pragma once
// Device-usable mirrors of the CPU types in vec2.h and water_sim.h. Particle is
// layout-compatible with the CPU Particle (checked in water_sim.cu), so particle
// arrays copy between the two with a plain cudaMemcpy.
#include <cuda_runtime.h>
#include <stdexcept>
#include "scene.h"

namespace gpu {

using real = double;

inline void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

struct Vec2 {
  real x = 0, y = 0;
  Vec2() = default;
  HD Vec2(real x_, real y_) : x(x_), y(y_) {}
  HD Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
  HD Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
  HD Vec2 operator*(real s) const { return {x * s, y * s}; }
  HD Vec2 operator/(real s) const { return {x / s, y / s}; }
  HD Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
};
HD inline Vec2 operator*(real s, const Vec2& v) { return v * s; }

// 2x2 matrix, row-major: [xx xy; yx yy]
struct Mat2 {
  real xx = 0, xy = 0, yx = 0, yy = 0;

  HD static Mat2 identity(real s = 1) { return {s, 0, 0, s}; }
  HD static Mat2 outer(const Vec2& a, const Vec2& b) {
    return {a.x * b.x, a.x * b.y, a.y * b.x, a.y * b.y};
  }
  HD Mat2 operator+(const Mat2& o) const { return {xx + o.xx, xy + o.xy, yx + o.yx, yy + o.yy}; }
  HD Mat2 operator*(real s) const { return {xx * s, xy * s, yx * s, yy * s}; }
  HD Vec2 operator*(const Vec2& v) const { return {xx * v.x + xy * v.y, yx * v.x + yy * v.y}; }
  HD Mat2& operator+=(const Mat2& o) { *this = *this + o; return *this; }
  HD Mat2 transpose() const { return {xx, yx, xy, yy}; }
  HD real det() const { return xx * yy - xy * yx; }
};
HD inline Mat2 operator*(real s, const Mat2& m) { return m * s; }

struct Particle {
  Vec2 x, v;
  Mat2 C;              // velocity gradient
  real J = 1;          // volume ratio V / V0
  real mass = 0, vol0 = 0;
  int type = 0;        // size class: box side = dx(type) / 2
};

// Per-node data, as GridNode in adaptive_grid.h. m, mv, f are accumulated in P2G;
// v, vNew are read in G2P.
struct Node {
  real m = 0;
  Vec2 mv, f;
  Vec2 v, vNew;  // velocity before / after the grid update
};

enum NodeKind : unsigned char { Unused, Real, Ghost };  // same values as the CPU enum

// WaterParams plus the scene constants the kernels need.
struct Params {
  real density, bulkModulus, gamma, viscosity;
  Vec2 gravity;
  real flipRatio, cfl;
  real wall;
};

// Per-substep state kept on the GPU so no step has to read anything back to the host.
// Written only by kernels (and by beginFrameKernel at the start of a frame).
struct StepState {
  real t = 0;        // time covered in the current frame
  real frameDt = 0;  // frame length (1/60 s)
  real dt = 0;       // this substep's dt
  unsigned long long vmaxBits = 0;  // max |v| as the bits of a non-negative double (atomicMax)
  int count = 0;      // live particles
  int passCount = 0;  // count at the start of the current split pass
  int steps = 0;      // substeps taken since the start of the run
  int overflow = 0;   // set if a split would have exceeded capacity
  int numRuns = 0;    // merge: runs of equal keys (CUB run-length encode output)
  int kept = 0;       // merge: surviving particles (CUB select output)
  int added = 0;      // merge: merged particles (CUB select output)
  unsigned int blocksDone = 0;  // finished blocks of the running kernel (last-block-done)
};

}  // namespace gpu
