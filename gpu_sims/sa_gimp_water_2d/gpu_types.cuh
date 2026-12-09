#pragma once
// Device arithmetic types and SoA particle storage.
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

// Per-thread value; persistent device storage uses ParticleSoA.
struct Particle {
  Vec2 x, v;
  Mat2 C;              // velocity gradient
  real J = 1;          // volume ratio V / V0
  real mass = 0, vol0 = 0;
  int type = 0;        // size class: box side = dx(type) / 2
};

// Non-owning view of twelve scalar arrays.
struct ParticleSoA {
  real *x = nullptr, *y = nullptr, *vx = nullptr, *vy = nullptr;
  real *Cxx = nullptr, *Cxy = nullptr, *Cyx = nullptr, *Cyy = nullptr;
  real *J = nullptr, *mass = nullptr, *vol0 = nullptr;
  int* type = nullptr;

  __device__ __forceinline__ Particle load(int i) const {
    return {{x[i], y[i]}, {vx[i], vy[i]}, {Cxx[i], Cxy[i], Cyx[i], Cyy[i]},
            J[i], mass[i], vol0[i], type[i]};
  }

  // G2P leaves mass, vol0 and type unchanged.
  __device__ __forceinline__ void storeDynamic(int i, const Particle& p) const {
    x[i] = p.x.x; y[i] = p.x.y;
    vx[i] = p.v.x; vy[i] = p.v.y;
    Cxx[i] = p.C.xx; Cxy[i] = p.C.xy; Cyx[i] = p.C.yx; Cyy[i] = p.C.yy;
    J[i] = p.J;
  }

  __device__ __forceinline__ void store(int i, const Particle& p) const {
    storeDynamic(i, p);
    mass[i] = p.mass; vol0[i] = p.vol0; type[i] = p.type;
  }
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
  real massCutoff = 0;  // GPU-only option: nodes with m <= massCutoff are treated as empty
};

}  // namespace gpu
