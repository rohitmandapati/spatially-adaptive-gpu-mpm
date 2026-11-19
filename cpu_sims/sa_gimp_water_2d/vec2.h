#pragma once
#include <cmath>

using real = double;

struct Vec2 {
  real x = 0, y = 0;
  Vec2() = default;
  Vec2(real x_, real y_) : x(x_), y(y_) {}
  Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
  Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
  Vec2 operator*(real s) const { return {x * s, y * s}; }
  Vec2 operator/(real s) const { return {x / s, y / s}; }
  Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
};
inline Vec2 operator*(real s, const Vec2& v) { return v * s; }

// 2x2 matrix, row-major: [xx xy; yx yy]
struct Mat2 {
  real xx = 0, xy = 0, yx = 0, yy = 0;

  static Mat2 identity(real s = 1) { return {s, 0, 0, s}; }
  static Mat2 outer(const Vec2& a, const Vec2& b) {
    return {a.x * b.x, a.x * b.y, a.y * b.x, a.y * b.y};
  }
  Mat2 operator+(const Mat2& o) const { return {xx + o.xx, xy + o.xy, yx + o.yx, yy + o.yy}; }
  Mat2 operator*(real s) const { return {xx * s, xy * s, yx * s, yy * s}; }
  Vec2 operator*(const Vec2& v) const { return {xx * v.x + xy * v.y, yx * v.x + yy * v.y}; }
  Mat2& operator+=(const Mat2& o) { *this = *this + o; return *this; }
  Mat2 transpose() const { return {xx, yx, xy, yy}; }
  real det() const { return xx * yy - xy * yx; }
};
inline Mat2 operator*(real s, const Mat2& m) { return m * s; }
