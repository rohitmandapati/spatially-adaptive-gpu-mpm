#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include "vec2.h"

// Unit hat N(t) = max(0, 1 - |t|): the 1D multilinear basis in grid units.
inline real hat(real t) { return std::max<real>(0, 1 - std::abs(t)); }

// Antiderivative of the hat: integral of N from -inf to t.
inline real hatIntegral(real t) {
  if (t <= -1) return 0;
  if (t >= 1) return 1;
  return t < 0 ? 0.5 * (1 + t) * (1 + t) : 1 - 0.5 * (1 - t) * (1 - t);
}

// 1D uGIMP weights on a uniform grid (Eqs. 5-6): each node's hat averaged over the
// particle interval [c - L/2, c + L/2]. The 2D weights are tensor products of these.
struct Stencil1D {
  static constexpr int kMax = 10;
  int first = 0;    // index of the first node
  int count = 0;    // number of nodes
  real w[kMax];     // weights w_i
  real dw[kMax];    // derivatives dw_i/dx
};

inline Stencil1D gimpStencil1D(real c, real L, real dx) {
  const real a = c - 0.5 * L, b = c + 0.5 * L;
  Stencil1D s;
  s.first = (int)std::floor(a / dx);
  s.count = (int)std::ceil(b / dx) - s.first + 1;
  assert(s.count <= Stencil1D::kMax);
  for (int k = 0; k < s.count; k++) {
    const real xi = (s.first + k) * dx;
    const real ta = (a - xi) / dx, tb = (b - xi) / dx;
    s.w[k] = dx / L * (hatIntegral(tb) - hatIntegral(ta));
    s.dw[k] = (hat(tb) - hat(ta)) / L;
  }
  return s;
}
