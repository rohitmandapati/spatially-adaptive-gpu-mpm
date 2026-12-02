#include "render.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>

// Colors and drawing match cpu_sims/sa_gimp_water_2d/render.cpp; keep the two in sync.
namespace {

constexpr uint32_t kBackground = 0x112F41;
constexpr uint32_t kGridLine = 0x24495E;
constexpr uint32_t kSolid = 0x9AA7B0;
constexpr uint32_t kTypeColor[] = {0x4CB963, 0x26C6DA, 0x2F6BFF, 0xAB47BC};  // coarse -> fine

struct Image {
  int w, h;
  std::vector<uint8_t> rgb;

  Image(int w_, int h_, uint32_t c) : w(w_), h(h_), rgb(size_t(w_) * h_ * 3) {
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) set(x, y, c);
  }
  void set(int x, int y, uint32_t c) {
    if (x < 0 || y < 0 || x >= w || y >= h) return;
    uint8_t* p = &rgb[(size_t(y) * w + x) * 3];
    p[0] = uint8_t(c >> 16), p[1] = uint8_t(c >> 8), p[2] = uint8_t(c);
  }
  void disc(int cx, int cy, int r, uint32_t c) {
    for (int y = -r; y <= r; y++)
      for (int x = -r; x <= r; x++)
        if (x * x + y * y <= r * r) set(cx + x, cy + y, c);
  }
  bool writePPM(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::fwrite(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
    return true;
  }
};

}  // namespace

bool renderParticles(const AdaptiveGrid& grid, const std::vector<Particle>& particles,
                     const std::function<bool(const Vec2&)>& solid, const std::string& path,
                     int size) {
  Image img(size, size, kBackground);
  auto toPx = [&](real u) { return int(u * size); };

  // Leaf cell outlines
  grid.forEachLeaf([&](int l, int i, int j) {
    const real dx = grid.dx(l);
    const int x0 = toPx(i * dx), x1 = toPx((i + 1) * dx);
    const int y0 = size - 1 - toPx(j * dx), y1 = size - 1 - toPx((j + 1) * dx);
    for (int x = x0; x <= x1; x++) img.set(x, y0, kGridLine), img.set(x, y1, kGridLine);
    for (int y = y1; y <= y0; y++) img.set(x0, y, kGridLine), img.set(x1, y, kGridLine);
  });

  // Obstacles
  for (int y = 0; y < size; y++)
    for (int x = 0; x < size; x++)
      if (solid(Vec2((x + 0.5) / size, 1 - (y + 0.5) / size))) img.set(x, y, kSolid);

  // Particles
  for (const Particle& p : particles) {
    const int t = std::min(p.type, 3);
    const real boxSize = 0.5 * grid.dx(p.type);
    const int r = std::max(1, int(0.35 * boxSize * size + 0.5));  // ~ particle box
    img.disc(toPx(p.x.x), size - 1 - toPx(p.x.y), r, kTypeColor[t]);
  }
  return img.writePPM(path);
}
