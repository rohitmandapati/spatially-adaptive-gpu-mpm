#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include "adaptive_grid.h"
#include "water_sim.h"

// Writes a PPM image: leaf cells, obstacles, and particles colored by size class.
bool renderFrame(const AdaptiveGrid& grid, const WaterSim& sim,
                 const std::function<bool(const Vec2&)>& solid,
                 const std::string& path, int size);
