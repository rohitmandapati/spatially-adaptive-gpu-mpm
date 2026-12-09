// Validation of the grid node storage layout (MPM_GRID_LAYOUT=AOS|SOA).
//
//   grid_layout_check [--tiling on|off] [--dump FILE]
//       Runs every grid stage of GpuWaterSim on prescribed inputs and compares it with a
//       host reference built from the CPU code (gimp.h stencils, AdaptiveGrid restriction
//       and prolongation), plus mass/momentum conservation and constant-field transfer.
//       --dump writes the stage outputs for a pairwise comparison of two builds.
//   grid_layout_check --compare-stages A B
//       Compares two --dump files (e.g. AoS vs SoA builds, same other options).
//   grid_layout_check --compare-particles A B [C D]
//       Compares two sa_gimp_water --dump-particles files; with C D (two runs of one
//       build) also reports the run-to-run floor caused by atomic summation order.
//
// Tolerances (eps = 2^-52):
//   * Stages without atomics (grid update, prolongation, G2P) read identical uploaded
//     inputs with the same arithmetic in both layouts, so the two layouts must agree
//     bit for bit. Prolongation must also match the host exactly: weights are powers
//     of two, so every product is exact and each sum is rounded once in the same order.
//   * Atomic stages (P2G, restriction) sum per-particle terms in an unspecified order.
//     For n terms the result differs from any other order by at most
//     (n - 1) eps sum|terms|, so two layouts may differ by 2 n eps sum|terms| per node.
//   * Against the host reference the terms themselves also differ slightly: weights are
//     differences of hat antiderivatives (values <= 1, absolute error ~ eps dx / L),
//     gradients differences of hats (~ eps / L), and the GPU may fuse multiply-adds.
//     Per node: (64 + n) eps sum_p s_p, where s_p bounds the particle's term scale
//     (mass: m_p max(1, dx/L); momentum: m_p |v_p| max(1, dx/L); force: |V sigma|_F / L).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "adaptive_grid.h"
#include "gimp.h"
#include "scene.h"
#include "water_sim.cuh"
#include "water_sim.h"

namespace {

constexpr double kEps = 2.220446049250313e-16;
constexpr int kF = 9;  // node fields: m, mv.x, mv.y, f.x, f.y, v.x, v.y, vNew.x, vNew.y
constexpr int kP = 11;  // particle scalars compared: x, y, vx, vy, Cxx, Cxy, Cyx, Cyy, J, mass, vol0

int failures = 0;

double* fieldPtr(GridNode& n, int k) {
  double* f[kF] = {&n.m, &n.mv.x, &n.mv.y, &n.f.x, &n.f.y, &n.v.x, &n.v.y, &n.vNew.x, &n.vNew.y};
  return f[k];
}
double fieldOf(const GridNode& n, int k) { return *fieldPtr(const_cast<GridNode&>(n), k); }
double particleScalar(const Particle& p, int k) {
  const double v[kP] = {p.x.x, p.x.y, p.v.x, p.v.y, p.C.xx, p.C.xy, p.C.yx, p.C.yy, p.J, p.mass, p.vol0};
  return v[k];
}

bool solidAt(const Vec2& x) { return scene::isSolid(x.x, x.y); }

// Flat node index of the device grid (gpu::uploadGrid order).
struct Indexer {
  std::vector<int> offset;
  const AdaptiveGrid& g;
  explicit Indexer(const AdaptiveGrid& grid) : g(grid) {
    int n = 0;
    for (int l = 0; l < grid.numLevels(); l++) {
      offset.push_back(n);
      n += (grid.res(l) + 1) * (grid.res(l) + 1);
    }
    offset.push_back(n);
  }
  int count() const { return offset.back(); }
  int operator()(int l, int i, int j) const { return offset[l] + j * (g.res(l) + 1) + i; }
};

// Copies between the flat node vector and an AdaptiveGrid's nodes.
void toGrid(const std::vector<GridNode>& flat, AdaptiveGrid& g, const Indexer& ix) {
  for (int l = 0; l < g.numLevels(); l++)
    for (int j = 0; j <= g.res(l); j++)
      for (int i = 0; i <= g.res(l); i++) g.node(l, i, j) = flat[ix(l, i, j)];
}
void fromGrid(const AdaptiveGrid& g, std::vector<GridNode>& flat, const Indexer& ix) {
  flat.assign(ix.count(), GridNode{});
  for (int l = 0; l < g.numLevels(); l++)
    for (int j = 0; j <= g.res(l); j++)
      for (int i = 0; i <= g.res(l); i++) flat[ix(l, i, j)] = g.node(l, i, j);
}

// Per-check bookkeeping: max |error| and max |error| / tolerance.
struct Stat {
  std::string name;
  double maxAbs = 0, maxRatio = 0;
  long count = 0, bad = 0;
  void add(double a, double b, double tol) {
    const double e = std::abs(a - b);
    count++;
    if (!(e <= tol)) bad++;  // NaN fails
    maxAbs = std::max(maxAbs, e);
    if (tol > 0) maxRatio = std::max(maxRatio, e / tol);
    else if (e > 0) maxRatio = INFINITY;
  }
  void report() {
    std::printf("  %-44s %8ld values  max|err| %.3e  max err/tol %.3f  %s\n", name.c_str(), count,
                maxAbs, maxRatio, bad ? "FAIL" : "ok");
    if (bad) failures++;
  }
};

void check(bool ok, const char* what) {
  std::printf("  %-44s %s\n", what, ok ? "ok" : "FAIL");
  if (!ok) failures++;
}

// ---------------------------------------------------------------------------
// Scene and prescribed particles

void buildStaticGrid(AdaptiveGrid& grid) {  // same band as main.cu
  const real finestDx = grid.dx(grid.finestLevel());
  grid.build([&](int, int J) {
    const real y = (J + 0.5) * finestDx;
    return y > scene::kShelfY0 - scene::kRefineBand && y < scene::kShelfY1 + scene::kRefineBand
               ? grid.finestLevel() : 0;
  });
}

Particle makeParticle(const AdaptiveGrid& g, double x, double y, int type, std::mt19937& rng) {
  std::uniform_real_distribution<double> u(-1, 1);
  Particle p;
  p.x = {x, y};
  p.type = type;
  const double side = 0.5 * g.dx(type);
  p.vol0 = side * side;
  p.mass = p.vol0;  // density 1
  p.v = {u(rng), u(rng)};
  p.C = {5 * u(rng), 5 * u(rng), 5 * u(rng), 5 * u(rng)};
  p.J = 1 + 0.05 * u(rng);
  return p;
}

// Three groups: coarse interior, fine interior (inside the shelf band), and boxes that
// straddle the coarse/fine interface at y = 25/64 (stencils on level 2 with ghost nodes
// in the coarse leaves below). Clustered so many particles share nodes and warps.
std::vector<Particle> prescribedParticles(const AdaptiveGrid& g, int& firstInterface) {
  std::mt19937 rng(20261209);
  std::uniform_real_distribution<double> u(0, 1);
  std::vector<Particle> ps;
  for (int k = 0; k < 700; k++)  // coarse interior, type 0 and some fine particles
    ps.push_back(makeParticle(g, 0.30 + 0.06 * u(rng), 0.70 + 0.04 * u(rng), k % 5 == 0 ? 2 : 0, rng));
  for (int k = 0; k < 600; k++)  // fine interior: level-2 leaves between the band edges
    ps.push_back(makeParticle(g, 0.50 + 0.03 * u(rng), 0.405 + 0.015 * u(rng), 2, rng));
  firstInterface = int(ps.size());
  const double yi = 25.0 / 64;  // band edge
  for (int k = 0; k < 700; k++) {  // interface: types 0/1/2 within a box of the edge
    const int type = k % 3;
    const double half = 0.25 * g.dx(type);
    ps.push_back(makeParticle(g, 0.60 + 0.04 * u(rng), yi + (2 * u(rng) - 1) * 1.5 * half, type, rng));
  }
  std::shuffle(ps.begin() + 1300, ps.end(), rng);  // mixed warps at the interface
  return ps;
}

// ---------------------------------------------------------------------------
// Host reference

double pressure(double J) {
  const WaterParams wp;
  return std::max(0.0, wp.bulkModulus * (std::pow(J, -wp.gamma) - 1));
}

struct Stencil { int level; Stencil1D sx, sy; double L, dx; };
Stencil stencilOf(const AdaptiveGrid& g, const Particle& p) {
  const double L = 0.5 * g.dx(p.type);
  const Vec2 half(0.5 * L, 0.5 * L);
  const int level = g.finestLeafLevelIn(p.x - half, p.x + half);
  const double dx = g.dx(level);
  return {level, gimpStencil1D(p.x.x, L, dx), gimpStencil1D(p.x.y, L, dx), L, dx};
}

struct P2GRef {
  std::vector<GridNode> value;      // reference sums
  std::vector<double> absSum;       // 5 per node: sum |term| for m, mv, f
  std::vector<double> scaleSum;     // 5 per node: sum of term scale bounds s_p
  std::vector<int> terms;           // contributions per node
};

P2GRef hostP2G(const AdaptiveGrid& g, const Indexer& ix, const std::vector<Particle>& ps) {
  const WaterParams wp;
  P2GRef r;
  r.value.assign(ix.count(), GridNode{});
  r.absSum.assign(5 * ix.count(), 0);
  r.scaleSum.assign(5 * ix.count(), 0);
  r.terms.assign(ix.count(), 0);
  for (const Particle& p : ps) {
    const Stencil s = stencilOf(g, p);
    const Mat2 stress = Mat2::identity(-pressure(p.J)) + wp.viscosity * (p.C + p.C.transpose());
    const Mat2 vs = (p.vol0 * p.J) * stress;
    const double vsNorm = std::sqrt(vs.xx * vs.xx + vs.xy * vs.xy + vs.yx * vs.yx + vs.yy * vs.yy);
    const double wScale = p.mass * std::max(1.0, s.dx / s.L);
    const double scales[5] = {wScale, wScale * std::abs(p.v.x), wScale * std::abs(p.v.y),
                              vsNorm / s.L, vsNorm / s.L};
    for (int b = 0; b < s.sy.count; b++)
      for (int a = 0; a < s.sx.count; a++) {
        const double w = s.sx.w[a] * s.sy.w[b];
        const Vec2 grad(s.sx.dw[a] * s.sy.w[b], s.sx.w[a] * s.sy.dw[b]);
        const int n = ix(s.level, s.sx.first + a, s.sy.first + b);
        const Vec2 f = -1.0 * (vs * grad);
        const double t[5] = {w * p.mass, w * p.mass * p.v.x, w * p.mass * p.v.y, f.x, f.y};
        GridNode& d = r.value[n];
        d.m += t[0];
        d.mv.x += t[1];
        d.mv.y += t[2];
        d.f.x += t[3];
        d.f.y += t[4];
        for (int k = 0; k < 5; k++) {
          r.absSum[5 * n + k] += std::abs(t[k]);
          r.scaleSum[5 * n + k] += scales[k];
        }
        r.terms[n]++;
      }
  }
  return r;
}

void hostUpdate(const AdaptiveGrid& g, const Indexer& ix, std::vector<GridNode>& nodes, double dt) {
  const WaterParams wp;
  const double wall = scene::kWall;
  for (int l = 0; l < g.numLevels(); l++)
    for (int j = 0; j <= g.res(l); j++)
      for (int i = 0; i <= g.res(l); i++) {
        if (g.kind(l, i, j) != NodeKind::Real) continue;
        GridNode& n = nodes[ix(l, i, j)];
        if (n.m <= 0) continue;
        n.v = n.mv / n.m;
        Vec2 v = n.v + dt * (n.f / n.m + wp.gravity);
        const Vec2 x = Vec2(i, j) * g.dx(l);
        if (solidAt(x)) v = Vec2();
        if (x.x < wall || x.x > 1 - wall) v.x = 0;
        if (x.y < wall || x.y > 1 - wall) v.y = 0;
        n.vNew = v;
      }
}

// G2P reference; also returns per-particle tolerance scales for v, x, C, J.
struct G2PTol { double v, x, C, J; };
std::vector<Particle> hostG2P(const AdaptiveGrid& g, const Indexer& ix,
                              const std::vector<GridNode>& nodes, std::vector<Particle> ps,
                              double dt, std::vector<G2PTol>& tol) {
  const WaterParams wp;
  const double alpha = wp.flipRatio, margin = 0.5 * scene::kWall;
  tol.clear();
  for (Particle& p : ps) {
    const Stencil s = stencilOf(g, p);
    Vec2 vPic, dv;
    Mat2 gradV;
    double vScale = 0, gScale = 0;
    const int n = s.sx.count * s.sy.count;
    for (int b = 0; b < s.sy.count; b++)
      for (int a = 0; a < s.sx.count; a++) {
        const double w = s.sx.w[a] * s.sy.w[b];
        const Vec2 grad(s.sx.dw[a] * s.sy.w[b], s.sx.w[a] * s.sy.dw[b]);
        const GridNode& gn = nodes[ix(s.level, s.sx.first + a, s.sy.first + b)];
        vPic += w * gn.vNew;
        dv += w * (gn.vNew - gn.v);
        gradV += Mat2::outer(gn.vNew, grad);
        const double vn = std::abs(gn.vNew.x) + std::abs(gn.vNew.y) + std::abs(gn.v.x) + std::abs(gn.v.y);
        vScale += std::max(1.0, s.dx / s.L) * vn;
        gScale += vn / s.L;
      }
    const double K = (64 + n) * kEps;
    G2PTol t;
    const double eV = K * vScale, eG = K * gScale;
    t.v = eV + 8 * kEps * (std::abs(p.v.x) + std::abs(p.v.y));
    t.x = dt * eV + 4 * kEps * (std::abs(p.x.x) + std::abs(p.x.y));
    t.C = eG;
    const double gNorm = std::abs(gradV.xx) + std::abs(gradV.xy) + std::abs(gradV.yx) + std::abs(gradV.yy);
    t.J = std::abs(p.J) * (dt * eG * 4 * (1 + dt * gNorm) + 16 * kEps * (1 + dt * gNorm) * (1 + dt * gNorm));
    tol.push_back(t);

    p.v = alpha * (p.v + dv) + (1 - alpha) * vPic;
    p.x += dt * vPic;
    p.J *= (Mat2::identity() + dt * gradV).det();
    p.C = gradV;
    p.x.x = std::clamp(p.x.x, margin, 1 - margin);
    p.x.y = std::clamp(p.x.y, margin, 1 - margin);
  }
  return ps;
}

// ---------------------------------------------------------------------------
// Stage dump for pairwise (AoS vs SoA) comparison

using Arrays = std::map<std::string, std::vector<double>>;

std::vector<double> flatten(const std::vector<GridNode>& nodes) {
  std::vector<double> v;
  v.reserve(nodes.size() * kF);
  for (const GridNode& n : nodes)
    for (int k = 0; k < kF; k++) v.push_back(fieldOf(n, k));
  return v;
}
std::vector<double> flatten(const std::vector<Particle>& ps) {
  std::vector<double> v;
  for (const Particle& p : ps) {
    for (int k = 0; k < kP; k++) v.push_back(particleScalar(p, k));
    v.push_back(p.type);
  }
  return v;
}

void writeArrays(const std::string& path, const Arrays& a) {
  std::ofstream f(path, std::ios::binary);
  for (const auto& [name, v] : a) {
    const uint64_t len = name.size(), n = v.size();
    f.write(reinterpret_cast<const char*>(&len), 8);
    f.write(name.data(), len);
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(reinterpret_cast<const char*>(v.data()), n * 8);
  }
}
Arrays readArrays(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  Arrays a;
  uint64_t len, n;
  while (f.read(reinterpret_cast<char*>(&len), 8)) {
    std::string name(len, ' ');
    f.read(name.data(), len);
    f.read(reinterpret_cast<char*>(&n), 8);
    std::vector<double> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * 8);
    a[name] = std::move(v);
  }
  return a;
}

// ---------------------------------------------------------------------------

int runChecks(bool tiling, const std::string& dumpPath) {
  AdaptiveGrid grid(scene::kBaseRes, scene::kLevels);
  buildStaticGrid(grid);
  const Indexer ix(grid);
  int firstInterface = 0;
  const std::vector<Particle> ps = prescribedParticles(grid, firstInterface);
  const double dt = 1e-4;

  GpuWaterSim sim(grid, WaterParams{}, scene::kWall, ps);
  sim.setTiling(tiling);
  std::printf("grid layout %s, compact G2P %d, P2G threads %d, warp P2G %s; %d nodes, %zu particles "
              "(%d at the interface)\n",
              GpuWaterSim::gridLayout(), int(GpuWaterSim::compactG2P()), GpuWaterSim::p2gThreads(),
              tiling ? "on" : "off", ix.count(), ps.size(), int(ps.size()) - firstInterface);
  check(sim.nodeCount() == ix.count(), "device node count matches the level layout");
  Arrays dump;

  // Interface particles really have stencils on level 2 over coarse leaves.
  int crossing = 0;
  for (size_t k = firstInterface; k < ps.size(); k++) {
    const Stencil s = stencilOf(grid, ps[k]);
    crossing += s.level == 2 && grid.leafLevelAt(Vec2(ps[k].x.x, 25.0 / 64 - 1e-6)) == 0 &&
                ps[k].x.y - 0.5 * s.L < 25.0 / 64;
  }
  std::printf("  interface particles whose level-2 support crosses into coarse leaves: %d\n", crossing);
  check(crossing > 100, "interface case exercises coarse/fine support");

  // 1. Indexing: every field of every node, written through the device accessors.
  {
    sim.writeIndexPattern();
    std::vector<GridNode> nodes;
    sim.readNodes(nodes);
    Stat s{"index pattern, all levels and fields (exact)"};
    for (int n = 0; n < ix.count(); n++)
      for (int k = 0; k < kF; k++) s.add(fieldOf(nodes[n], k), GpuWaterSim::indexPatternValue(n, k), 0);
    s.report();
  }
  // 2. Clearing: nonzero garbage in every field, then clearGrid.
  {
    std::vector<GridNode> garbage(ix.count());
    for (int n = 0; n < ix.count(); n++)
      for (int k = 0; k < kF; k++) *fieldPtr(garbage[n], k) = 1.5 + n + 0.1 * k;
    sim.writeNodes(garbage);
    std::vector<GridNode> back;
    sim.readNodes(back);
    Stat w{"node write/read round trip (exact)"};
    for (int n = 0; n < ix.count(); n++)
      for (int k = 0; k < kF; k++) w.add(fieldOf(back[n], k), fieldOf(garbage[n], k), 0);
    w.report();
    sim.clearGrid();
    sim.readNodes(back);
    Stat s{"clearGrid zeroes every field (exact)"};
    for (int n = 0; n < ix.count(); n++)
      for (int k = 0; k < kF; k++) s.add(fieldOf(back[n], k), 0, 0);
    s.report();
  }

  // 3. P2G (atomic stage) against the host reference.
  const P2GRef ref = hostP2G(grid, ix, ps);
  std::vector<GridNode> p2g;
  {
    sim.setParticles(ps);
    sim.clearGrid();
    sim.particlesToGrid();
    sim.readNodes(p2g);
    Stat s{std::string("P2G vs host (") + (tiling ? "warp" : "atomic") + ")"};
    for (int n = 0; n < ix.count(); n++) {
      for (int k = 0; k < 5; k++)
        s.add(fieldOf(p2g[n], k), fieldOf(ref.value[n], k), (64 + ref.terms[n]) * kEps * ref.scaleSum[5 * n + k]);
      for (int k = 5; k < kF; k++) s.add(fieldOf(p2g[n], k), 0, 0);  // v, vNew untouched
    }
    s.report();
    dump["p2g"] = flatten(p2g);
    std::vector<double> abs5(ref.absSum), terms(ref.terms.begin(), ref.terms.end());
    dump["p2g_abs"] = abs5;
    dump["p2g_terms"] = terms;
  }

  // 4. Restriction on the host P2G result (identical inputs for both layouts).
  std::vector<GridNode> restricted, absRestricted;
  {
    AdaptiveGrid h(scene::kBaseRes, scene::kLevels);
    buildStaticGrid(h);
    toGrid(ref.value, h, ix);
    h.restrictToReal();
    fromGrid(h, restricted, ix);
    // sum |terms| of the restriction: restrict the absolute values.
    std::vector<GridNode> absIn(ref.value);
    for (GridNode& n : absIn)
      for (int k = 0; k < 5; k++) *fieldPtr(n, k) = std::abs(fieldOf(n, k));
    toGrid(absIn, h, ix);
    h.restrictToReal();
    fromGrid(h, absRestricted, ix);

    sim.writeNodes(ref.value);
    sim.restrictToReal();
    std::vector<GridNode> gpu;
    sim.readNodes(gpu);
    Stat s{"restriction vs host (order of atomic sums)"};
    for (int n = 0; n < ix.count(); n++)
      for (int k = 0; k < kF; k++)
        s.add(fieldOf(gpu[n], k), fieldOf(restricted[n], k), k < 5 ? 32 * kEps * fieldOf(absRestricted[n], k) : 0);
    s.report();
    dump["restrict"] = flatten(gpu);
    dump["restrict_abs"] = flatten(absRestricted);
  }

  // 5. Mass and momentum conservation through GPU P2G + restriction.
  {
    sim.setParticles(ps);
    sim.clearGrid();
    sim.particlesToGrid();
    sim.restrictToReal();
    std::vector<GridNode> gpu;
    sim.readNodes(gpu);
    double m = 0, mx = 0, my = 0, pm = 0, px = 0, py = 0, absx = 0, absy = 0;
    for (int l = 0; l < grid.numLevels(); l++)
      for (int j = 0; j <= grid.res(l); j++)
        for (int i = 0; i <= grid.res(l); i++)
          if (grid.kind(l, i, j) == NodeKind::Real) {
            const GridNode& n = gpu[ix(l, i, j)];
            m += n.m, mx += n.mv.x, my += n.mv.y;
          }
    for (const Particle& p : ps) {
      pm += p.mass, px += p.mass * p.v.x, py += p.mass * p.v.y;
      absx += p.mass * std::abs(p.v.x), absy += p.mass * std::abs(p.v.y);
    }
    std::printf("  real-node mass %.17g vs particle mass %.17g (rel %.2e); momentum err %.2e, %.2e "
                "(scale %.2e)\n", m, pm, std::abs(m - pm) / pm, std::abs(mx - px), std::abs(my - py), absx);
    check(std::abs(m - pm) <= 1e-12 * pm, "mass conserved on real nodes (rel 1e-12)");
    check(std::abs(mx - px) <= 1e-12 * absx && std::abs(my - py) <= 1e-12 * absy,
          "momentum conserved on real nodes (1e-12 of sum m|v|)");
  }

  // 6. Grid update on the host-restricted state.
  std::vector<GridNode> updated = restricted;
  hostUpdate(grid, ix, updated, dt);
  {
    sim.writeNodes(restricted);
    sim.updateGrid(dt);
    std::vector<GridNode> gpu;
    sim.readNodes(gpu);
    const WaterParams wp;
    Stat s{"grid update vs host"};
    for (int n = 0; n < ix.count(); n++) {
      const GridNode& r = restricted[n];
      const double scale = r.m > 0 ? (std::abs(r.mv.x) + std::abs(r.mv.y) + dt * (std::abs(r.f.x) + std::abs(r.f.y))) / r.m +
                                         dt * std::abs(wp.gravity.y) : 0;
      for (int k = 0; k < kF; k++) s.add(fieldOf(gpu[n], k), fieldOf(updated[n], k), k < 5 ? 0 : 8 * kEps * scale);
    }
    s.report();
    dump["update"] = flatten(gpu);
  }

  // 7. Prolongation on the host-updated state: must match the host exactly.
  std::vector<GridNode> prolonged;
  {
    AdaptiveGrid h(scene::kBaseRes, scene::kLevels);
    buildStaticGrid(h);
    toGrid(updated, h, ix);
    h.prolongToGhosts();
    fromGrid(h, prolonged, ix);
    sim.writeNodes(updated);
    sim.prolongToGhosts();
    std::vector<GridNode> gpu;
    sim.readNodes(gpu);
    Stat s{"prolongation vs host (exact)"};
    for (int n = 0; n < ix.count(); n++)
      for (int k = 0; k < kF; k++) s.add(fieldOf(gpu[n], k), fieldOf(prolonged[n], k), 0);
    s.report();
    dump["prolong"] = flatten(gpu);
  }

  // 8. G2P on the host-prolonged grid, prescribed particles.
  {
    std::vector<G2PTol> tol;
    const std::vector<Particle> want = hostG2P(grid, ix, prolonged, ps, dt, tol);
    sim.writeNodes(prolonged);
    sim.setParticles(ps);
    sim.gridToParticles(dt);
    std::vector<Particle> got;
    sim.download(got);
    Stat sx{"G2P vs host: position"}, sv{"G2P vs host: velocity"}, sc{"G2P vs host: velocity gradient C"},
        sj{"G2P vs host: J"}, sk{"G2P: mass, vol0, type unchanged (exact)"};
    Stat ix2{"G2P vs host: interface particles, all fields"};
    for (size_t k = 0; k < ps.size(); k++) {
      const Particle &a = got[k], &b = want[k];
      sx.add(a.x.x, b.x.x, tol[k].x), sx.add(a.x.y, b.x.y, tol[k].x);
      sv.add(a.v.x, b.v.x, tol[k].v), sv.add(a.v.y, b.v.y, tol[k].v);
      sc.add(a.C.xx, b.C.xx, tol[k].C), sc.add(a.C.xy, b.C.xy, tol[k].C);
      sc.add(a.C.yx, b.C.yx, tol[k].C), sc.add(a.C.yy, b.C.yy, tol[k].C);
      sj.add(a.J, b.J, tol[k].J);
      sk.add(a.mass, b.mass, 0), sk.add(a.vol0, b.vol0, 0), sk.add(a.type, b.type, 0);
      if (int(k) >= firstInterface) {
        ix2.add(a.v.x, b.v.x, tol[k].v), ix2.add(a.C.xx, b.C.xx, tol[k].C), ix2.add(a.J, b.J, tol[k].J);
      }
    }
    for (Stat* s : {&sx, &sv, &sc, &sj, &sk, &ix2}) s->report();
    bool finite = true;
    for (const Particle& p : got)
      for (int k = 0; k < kP; k++) finite &= std::isfinite(particleScalar(p, k));
    bool positiveJ = true;
    for (const Particle& p : got) positiveJ &= p.J > 0;
    check(finite && positiveJ, "G2P particle states finite, J > 0");
    dump["g2p"] = flatten(got);
  }

  // 9. Constant field: real nodes v = vNew = c, prolongation, G2P. Partition of unity
  //    gives vPic = c and zero velocity gradient for every particle, interface included.
  {
    const Vec2 c(1.25, -0.75);
    std::vector<GridNode> nodes(ix.count());
    for (int l = 0; l < grid.numLevels(); l++)
      for (int j = 0; j <= grid.res(l); j++)
        for (int i = 0; i <= grid.res(l); i++)
          if (grid.kind(l, i, j) == NodeKind::Real) nodes[ix(l, i, j)].v = nodes[ix(l, i, j)].vNew = c;
    sim.writeNodes(nodes);
    sim.prolongToGhosts();
    sim.setParticles(ps);
    sim.gridToParticles(dt);
    std::vector<Particle> got;
    sim.download(got);
    const WaterParams wp;
    const double margin = 0.5 * scene::kWall;
    Stat sv{"constant field: v = alpha v_p + (1-alpha) c"}, sx{"constant field: x += dt c"},
        sc{"constant field: C = 0"}, sj{"constant field: J unchanged"};
    for (size_t k = 0; k < ps.size(); k++) {
      const Particle &a = got[k], &p = ps[k];
      // Per-particle bounds from its stencil: weights carry ~eps max(1, dx/L) error each,
      // gradients ~eps / L, and n terms are summed (same model as the G2P check).
      const Stencil st = stencilOf(grid, p);
      const int n = st.sx.count * st.sy.count;
      const double cn = std::abs(c.x) + std::abs(c.y);
      double gSum = 0;
      for (int jb = 0; jb < st.sy.count; jb++)
        for (int ia = 0; ia < st.sx.count; ia++)
          gSum += std::abs(st.sx.dw[ia] * st.sy.w[jb]) + std::abs(st.sx.w[ia] * st.sy.dw[jb]) + 2 / st.L;
      const double tolPic = (64 + n) * kEps * n * std::max(1.0, st.dx / st.L) * cn;
      const double tolC = (64 + n) * kEps * gSum * cn;
      const Vec2 v = wp.flipRatio * p.v + (1 - wp.flipRatio) * c;
      const double tolV = (1 - wp.flipRatio) * tolPic + 8 * kEps * (std::abs(v.x) + std::abs(v.y));
      sv.add(a.v.x, v.x, tolV), sv.add(a.v.y, v.y, tolV);
      const double tolX = dt * tolPic + 4 * kEps;
      sx.add(a.x.x, std::clamp(p.x.x + dt * c.x, margin, 1 - margin), tolX);
      sx.add(a.x.y, std::clamp(p.x.y + dt * c.y, margin, 1 - margin), tolX);
      sc.add(a.C.xx, 0, tolC), sc.add(a.C.xy, 0, tolC), sc.add(a.C.yx, 0, tolC), sc.add(a.C.yy, 0, tolC);
      sj.add(a.J, p.J, std::abs(p.J) * (4 * dt * tolC + 8 * kEps));
    }
    for (Stat* s : {&sv, &sx, &sc, &sj}) s->report();
    dump["constant_g2p"] = flatten(got);
  }

  if (!dumpPath.empty()) {
    writeArrays(dumpPath, dump);
    std::printf("stage outputs written to %s\n", dumpPath.c_str());
  }
  std::printf("%s\n", failures ? "SOME CHECKS FAILED" : "all checks passed");
  return failures ? 1 : 0;
}

// AoS vs SoA builds, same options: non-atomic stages bit for bit, atomic stages within
// the summation-order bound 2 n eps sum|terms|.
int compareStages(const std::string& a, const std::string& b) {
  const Arrays A = readArrays(a), B = readArrays(b);
  std::printf("comparing stage outputs %s vs %s\n", a.c_str(), b.c_str());
  const std::vector<double>& abs5 = A.at("p2g_abs");
  const std::vector<double>& terms = A.at("p2g_terms");
  const std::vector<double>& rabs = A.at("restrict_abs");
  for (const char* name : {"p2g", "restrict", "update", "prolong", "g2p", "constant_g2p"}) {
    const std::vector<double>&x = A.at(name), &y = B.at(name);
    Stat s{std::string(name) + (std::string(name) == "p2g" || std::string(name) == "restrict"
                                    ? " (atomic-order bound)" : " (bitwise)")};
    if (x.size() != y.size()) { std::printf("  %s: size mismatch\n", name); failures++; continue; }
    for (size_t i = 0; i < x.size(); i++) {
      double tol = 0;
      if (!std::strcmp(name, "p2g") && i % kF < 5) {
        const size_t n = i / kF;
        tol = 2 * std::max(1.0, terms[n]) * kEps * abs5[5 * n + i % kF];
      } else if (!std::strcmp(name, "restrict") && i % kF < 5) {
        tol = 2 * 32 * kEps * rabs[i];
      }
      s.add(x[i], y[i], tol);
    }
    s.report();
  }
  std::printf("%s\n", failures ? "SOME CHECKS FAILED" : "all checks passed");
  return failures ? 1 : 0;
}

std::vector<std::vector<double>> readParticleCsv(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::string line;
  std::getline(f, line);
  std::vector<std::vector<double>> rows;
  while (std::getline(f, line)) {
    std::vector<double> r;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) r.push_back(std::stod(cell));
    rows.push_back(r);
  }
  return rows;
}

// End-to-end: max per-field difference between two final particle states. Differences
// are judged against physical scales, not each field's own magnitude (in free fall vx and
// C are pure round-off): positions against the domain (1), velocities against the max
// speed U, velocity gradients against U / dx with dx the finest particle's cell, J
// against 1. With a second pair (two runs of one build, giving the run-to-run floor
// from atomic summation order) the difference must stay within max(10 x floor,
// 1e-12 x scale); without it, within 1e-12 x scale.
int compareParticles(const std::vector<std::string>& files) {
  auto diff = [](const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
    std::vector<double> maxd(12, 0);
    for (size_t i = 0; i < a.size(); i++)
      for (int k = 0; k < 12; k++) maxd[k] = std::max(maxd[k], std::abs(a[i][k] - b[i][k]));
    return maxd;
  };
  const auto A = readParticleCsv(files[0]), B = readParticleCsv(files[1]);
  std::printf("particles: %zu vs %zu\n", A.size(), B.size());
  check(A.size() == B.size(), "same particle count");
  if (A.size() != B.size()) return 1;
  double massA = 0, massB = 0, U = 0, minVol0 = INFINITY, massScale = 0;
  bool finite = true, positiveJ = true, types = true;
  for (const auto* run : {&A, &B})
    for (const auto& r : *run) {
      U = std::max({U, std::abs(r[2]), std::abs(r[3])});
      minVol0 = std::min(minVol0, r[10]);
      massScale = std::max(massScale, r[9]);
    }
  for (size_t i = 0; i < A.size(); i++) {
    massA += A[i][9], massB += B[i][9];
    for (int k = 0; k < 12; k++) finite &= std::isfinite(A[i][k]) && std::isfinite(B[i][k]);
    positiveJ &= A[i][8] > 0 && B[i][8] > 0;
    types &= A[i][11] == B[i][11];
  }
  check(finite && positiveJ, "all particle states finite, J > 0");
  check(types, "same size class per particle");
  std::printf("  total mass %.17g vs %.17g (rel %.2e)\n", massA, massB, std::abs(massA - massB) / massA);
  check(std::abs(massA - massB) <= 1e-13 * massA, "total mass agrees (rel 1e-13)");
  const double dx = 2 * std::sqrt(minVol0);  // box side = dx / 2
  const double scale[12] = {1, 1, U, U, U / dx, U / dx, U / dx, U / dx, 1, massScale, massScale, 1};
  const std::vector<double> d = diff(A, B);
  const bool haveFloor = files.size() == 4;
  std::vector<double> floorD(12, 0);
  if (haveFloor) {
    const auto C = readParticleCsv(files[2]), D = readParticleCsv(files[3]);
    if (C.size() != D.size()) { std::printf("floor pair sizes differ\n"); return 1; }
    floorD = diff(C, D);
  }
  std::printf("  scales: U %.4g m/s, dx %.4g, U/dx %.4g 1/s\n", U, dx, U / dx);
  const char* names[12] = {"x", "y", "vx", "vy", "Cxx", "Cxy", "Cyx", "Cyy", "J", "mass", "vol0", "type"};
  for (int k = 0; k < 12; k++) {
    const double allowed = std::max(haveFloor ? 10 * floorD[k] : 0.0, 1e-12 * scale[k]);
    char floorText[64] = "";
    if (haveFloor)
      std::snprintf(floorText, sizeof(floorText), "  floor %.3e (diff/floor %s)", floorD[k],
                    floorD[k] > 0 ? std::to_string(d[k] / floorD[k]).substr(0, 5).c_str() : "-");
    std::printf("  %-5s max|diff| %.3e%s  scale %.3e  allowed %.3e  %s\n", names[k], d[k], floorText,
                scale[k], allowed, d[k] <= allowed ? "ok" : "EXCEEDS");
    if (!(d[k] <= allowed)) failures++;
  }
  std::printf("%s\n", failures ? "SOME CHECKS FAILED" : "all checks passed");
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc >= 4 && !std::strcmp(argv[1], "--compare-stages")) return compareStages(argv[2], argv[3]);
    if (argc >= 4 && !std::strcmp(argv[1], "--compare-particles"))
      return compareParticles(std::vector<std::string>(argv + 2, argv + argc));
    bool tiling = true;
    std::string dump;
    for (int a = 1; a < argc; a++) {
      if (!std::strcmp(argv[a], "--tiling") && a + 1 < argc) tiling = !std::strcmp(argv[++a], "on");
      else if (!std::strcmp(argv[a], "--dump") && a + 1 < argc) dump = argv[++a];
      else {
        std::printf("usage: %s [--tiling on|off] [--dump FILE] | --compare-stages A B | "
                    "--compare-particles A B [C D]\n", argv[0]);
        return 2;
      }
    }
    return runChecks(tiling, dump);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 2;
  }
}
