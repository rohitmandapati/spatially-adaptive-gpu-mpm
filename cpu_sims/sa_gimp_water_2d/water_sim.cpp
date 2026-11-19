#include "water_sim.h"
#include <algorithm>
#include <cstdint>
#include <map>

namespace {
constexpr int kMergeInterval = 20;  // steps between merge passes
}

WaterSim::WaterSim(AdaptiveGrid& grid, const WaterParams& params, SolidFn solid, real wallWidth)
    : grid_(grid), params_(params), solid_(std::move(solid)), wall_(wallWidth) {}

void WaterSim::addBlock(const Vec2& lo, const Vec2& hi) {
  grid_.forEachLeaf([&](int l, int i, int j) {
    const real dx = grid_.dx(l), side = 0.5 * dx;
    for (int b = 0; b < 2; b++)
      for (int a = 0; a < 2; a++) {
        const Vec2 x((i + 0.25 + 0.5 * a) * dx, (j + 0.25 + 0.5 * b) * dx);
        if (x.x < lo.x || x.x >= hi.x || x.y < lo.y || x.y >= hi.y || solid_(x)) continue;
        Particle p;
        p.x = x;
        p.type = l;
        p.vol0 = side * side;
        p.mass = params_.density * p.vol0;
        particles_.push_back(p);
      }
  });
}

// Transfers happen on the uniform grid of the finest leaf level touching the particle
// box; coarser regions under the box are represented there by ghost nodes (Sec. 6.1).
WaterSim::ParticleStencil WaterSim::stencilFor(const Particle& p) const {
  const real L = boxSize(p);
  const Vec2 half(0.5 * L, 0.5 * L);
  const int level = grid_.finestLeafLevelIn(p.x - half, p.x + half);
  const real dx = grid_.dx(level);
  return {level, gimpStencil1D(p.x.x, L, dx), gimpStencil1D(p.x.y, L, dx)};
}

// Tait-like equation of state on the density rho0 / J; no tension.
real WaterSim::pressure(real J) const {
  return std::max<real>(0, params_.bulkModulus * (std::pow(J, -params_.gamma) - 1));
}

real WaterSim::stableDt() const {
  real vmax = 0;
  for (const Particle& p : particles_) vmax = std::max(vmax, std::hypot(p.v.x, p.v.y));
  const real c = std::sqrt(params_.bulkModulus * params_.gamma / params_.density);
  const real dx = grid_.dx(grid_.finestLeafLevel());
  const real dtWave = params_.cfl * dx / (c + vmax);
  const real dtVisc = 0.25 * params_.density * dx * dx / std::max<real>(params_.viscosity, 1e-12);
  return std::min(dtWave, dtVisc);
}

void WaterSim::advance(real frameDt) {
  for (real t = 0; t < frameDt;) {
    const real dt = std::min(stableDt(), frameDt - t);
    step(dt);
    t += dt;
  }
}

void WaterSim::step(real dt) {
  grid_.clearNodes();
  particlesToGrid();
  grid_.restrictToReal();
  updateGrid(dt);
  grid_.prolongToGhosts();
  gridToParticles(dt);

  splitParticles();
  if (++steps_ % kMergeInterval == 0) mergeParticles();
}

// Sec. 3.2 steps 1-2: mass, momentum and force f_i = -sum_p V_p sigma_p grad w_ip.
void WaterSim::particlesToGrid() {
  for (const Particle& p : particles_) {
    const ParticleStencil s = stencilFor(p);
    const Mat2 stress =
        Mat2::identity(-pressure(p.J)) + params_.viscosity * (p.C + p.C.transpose());
    const Mat2 volStress = (p.vol0 * p.J) * stress;

    for (int b = 0; b < s.sy.count; b++)
      for (int a = 0; a < s.sx.count; a++) {
        const real w = s.sx.w[a] * s.sy.w[b];
        const Vec2 grad(s.sx.dw[a] * s.sy.w[b], s.sx.w[a] * s.sy.dw[b]);
        GridNode& g = grid_.node(s.level, s.sx.first + a, s.sy.first + b);
        g.m += w * p.mass;
        g.mv += (w * p.mass) * p.v;
        g.f += -1.0 * (volStress * grad);
      }
  }
}

// Sec. 3.2 steps 3-4, on real DOFs only.
void WaterSim::updateGrid(real dt) {
  grid_.forEachRealNode([&](int l, int i, int j, GridNode& g) {
    if (g.m <= 0) return;
    g.v = g.mv / g.m;
    Vec2 v = g.v + dt * (g.f / g.m + params_.gravity);

    const Vec2 x = Vec2(i, j) * grid_.dx(l);
    if (solid_(x)) v = Vec2();                    // sticky obstacle
    if (x.x < wall_ || x.x > 1 - wall_) v.x = 0;  // slip tank walls
    if (x.y < wall_ || x.y > 1 - wall_) v.y = 0;
    g.vNew = v;
  });
}

// Sec. 3.2 steps 5-6: PIC/FLIP velocity, position, and volume update.
void WaterSim::gridToParticles(real dt) {
  const real alpha = params_.flipRatio;
  const real margin = 0.5 * wall_;
  for (Particle& p : particles_) {
    const ParticleStencil s = stencilFor(p);
    Vec2 vPic, dv;
    Mat2 gradV;
    for (int b = 0; b < s.sy.count; b++)
      for (int a = 0; a < s.sx.count; a++) {
        const real w = s.sx.w[a] * s.sy.w[b];
        const Vec2 grad(s.sx.dw[a] * s.sy.w[b], s.sx.w[a] * s.sy.dw[b]);
        const GridNode& g = grid_.node(s.level, s.sx.first + a, s.sy.first + b);
        vPic += w * g.vNew;
        dv += w * (g.vNew - g.v);
        gradV += Mat2::outer(g.vNew, grad);
      }

    p.v = alpha * (p.v + dv) + (1 - alpha) * vPic;
    p.x += dt * vPic;
    p.J *= (Mat2::identity() + dt * gradV).det();
    p.C = gradV;

    p.x.x = std::clamp(p.x.x, margin, 1 - margin);
    p.x.y = std::clamp(p.x.y, margin, 1 - margin);
  }
}

// Sec. 7.2 split, axis-aligned variant: a particle coarser than its leaf becomes 2x2
// children that exactly tile its box, so the transferred mass distribution is unchanged.
void WaterSim::splitParticles() {
  for (size_t k = 0; k < particles_.size();) {
    const Particle p = particles_[k];
    if (p.type >= grid_.leafLevelAt(p.x)) { k++; continue; }

    Particle child = p;
    child.type++;
    child.mass *= 0.25;
    child.vol0 *= 0.25;
    const real q = 0.25 * boxSize(p);
    const Vec2 offsets[4] = {{-q, -q}, {q, -q}, {-q, q}, {q, q}};
    for (int c = 0; c < 4; c++) {
      child.x = p.x + offsets[c];
      if (c == 0) particles_[k] = child;  // re-examined next iteration
      else particles_.push_back(child);
    }
  }
}

// Sec. 7.2 merge: particles finer than their leaf are grouped by their level-`type`
// cell and merged four at a time into one particle of the next coarser type.
void WaterSim::mergeParticles() {
  std::map<uint64_t, std::vector<size_t>> groups;
  for (size_t k = 0; k < particles_.size(); k++) {
    const Particle& p = particles_[k];
    if (p.type == 0 || p.type <= grid_.leafLevelAt(p.x)) continue;
    const real dx = grid_.dx(p.type);
    const uint64_t key = (uint64_t(p.type) << 48) | (uint64_t(p.x.x / dx) << 24) |
                         uint64_t(p.x.y / dx);
    groups[key].push_back(k);
  }

  std::vector<char> removed(particles_.size(), 0);
  std::vector<Particle> merged;
  for (const auto& [key, ids] : groups)
    for (size_t s = 0; s + 4 <= ids.size(); s += 4) {
      Particle m;
      m.type = particles_[ids[s]].type - 1;
      m.J = 0;
      for (size_t k = s; k < s + 4; k++) {
        const Particle& p = particles_[ids[k]];
        m.mass += p.mass;
        m.vol0 += p.vol0;
        m.x += p.mass * p.x;
        m.v += p.mass * p.v;
        m.C += p.mass * p.C;
        m.J += p.vol0 * p.J;  // conserve current volume
        removed[ids[k]] = 1;
      }
      m.x = m.x / m.mass;
      m.v = m.v / m.mass;
      m.C = (1 / m.mass) * m.C;
      m.J /= m.vol0;
      merged.push_back(m);
    }

  size_t n = 0;
  for (size_t k = 0; k < particles_.size(); k++)
    if (!removed[k]) particles_[n++] = particles_[k];
  particles_.resize(n);
  particles_.insert(particles_.end(), merged.begin(), merged.end());
}
