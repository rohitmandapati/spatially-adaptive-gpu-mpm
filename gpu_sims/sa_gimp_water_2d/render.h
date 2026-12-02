#pragma once
#include <functional>
#include <string>
#include <vector>
#include "adaptive_grid.h"
#include "water_sim.h"

// Same picture as the CPU renderFrame (cpu_sims/sa_gimp_water_2d/render.cpp), drawn from
// a particle array instead of a WaterSim, so GPU and CPU frames compare pixel for pixel.
bool renderParticles(const AdaptiveGrid& grid, const std::vector<Particle>& particles,
                     const std::function<bool(const Vec2&)>& solid, const std::string& path,
                     int size);
