#pragma once
#include <functional>
#include <vector>
#include "adaptive_grid.h"
#include "gimp.h"

struct Particle {
  Vec2 x, v;
  Mat2 C;              // velocity gradient
  real J = 1;          // volume ratio V / V0
  real mass = 0, vol0 = 0;
  int type = 0;        // size class: box side = dx(type) / 2, i.e. 2x2 per level-`type` cell
};

struct WaterParams {
  real density = 1;
  real bulkModulus = 50;   // EOS stiffness K
  real gamma = 4;          // EOS exponent
  real viscosity = 1e-3;
  Vec2 gravity{0, -9.8};
  real flipRatio = 0.95;   // alpha in Sec. 3.2, step 6
  real cfl = 0.4;
};

// Weakly compressible water on an adaptive GIMP grid, explicit symplectic Euler.
class WaterSim {
 public:
  using SolidFn = std::function<bool(const Vec2&)>;

  WaterSim(AdaptiveGrid& grid, const WaterParams& params, SolidFn solid, real wallWidth);

  void addBlock(const Vec2& lo, const Vec2& hi);  // sampled at the local leaf resolution
  void advance(real frameDt);                      // substeps up to frameDt
  void step(real dt);

  const std::vector<Particle>& particles() const { return particles_; }
  real boxSize(const Particle& p) const { return 0.5 * grid_.dx(p.type); }
  int steps() const { return steps_; }

 private:
  struct ParticleStencil { int level; Stencil1D sx, sy; };
  ParticleStencil stencilFor(const Particle& p) const;

  real pressure(real J) const;
  real stableDt() const;
  void particlesToGrid();
  void updateGrid(real dt);
  void gridToParticles(real dt);
  void splitParticles();
  void mergeParticles();

  AdaptiveGrid& grid_;
  WaterParams params_;
  SolidFn solid_;
  real wall_;
  int steps_ = 0;
  std::vector<Particle> particles_;
};
