#pragma once
#include <cstdint>
#include <functional>
#include <vector>
#include "vec2.h"

// Per-node data. m, mv, f are accumulated in P2G; v, vNew are read in G2P.
struct GridNode {
  real m = 0;
  Vec2 mv, f;
  Vec2 v, vNew;  // velocity before / after the grid update
};

// Role of a node within one level of the grid stack (Sec. 5.2, 6.1):
//   Real   - a degree of freedom of the quadtree, owned by this level
//   Ghost  - a T-junction, a point inside a coarser leaf, or an alias of a coarser
//            real node; its value is embedded in (interpolated from) level l-1
//   Unused - covered only by finer leaves; never touched
enum class NodeKind : uint8_t { Unused, Real, Ghost };

// A quadtree over [0,1]^2 stored as a stack of uniform grids, one per level: the
// dense analogue of the multi-level SPGrid layout in the paper. Level l has
// baseRes * 2^l cells per side. Refinement may be non-graded.
class AdaptiveGrid {
 public:
  AdaptiveGrid(int baseRes, int numLevels);

  // Build the quadtree; targetLevel(I, J) is the desired level of finest cell (I, J).
  void build(const std::function<int(int, int)>& targetLevel);

  int numLevels() const { return numLevels_; }
  int finestLevel() const { return numLevels_ - 1; }
  int finestLeafLevel() const { return finestLeafLevel_; }
  int res(int l) const { return baseRes_ << l; }
  real dx(int l) const { return real(1) / res(l); }

  int leafLevelAt(const Vec2& x) const;                         // leaf containing x
  int finestLeafLevelIn(const Vec2& lo, const Vec2& hi) const;  // finest leaf touching box

  GridNode& node(int l, int i, int j) { return nodes_[l][index(l, i, j)]; }
  const GridNode& node(int l, int i, int j) const { return nodes_[l][index(l, i, j)]; }
  NodeKind kind(int l, int i, int j) const { return kinds_[l][index(l, i, j)]; }

  void clearNodes();
  void restrictToReal();   // after P2G: push ghost data down to the real DOFs
  void prolongToGhosts();  // before G2P: interpolate real velocities up to ghosts

  // fn(level, i, j, node) for every real DOF
  template <class F> void forEachRealNode(F&& fn) {
    for (int l = 0; l < numLevels_; l++)
      for (int j = 0; j <= res(l); j++)
        for (int i = 0; i <= res(l); i++)
          if (kind(l, i, j) == NodeKind::Real) fn(l, i, j, node(l, i, j));
  }

  // fn(level, i, j) for every leaf cell
  template <class F> void forEachLeaf(F&& fn) const {
    const int R = res(finestLevel());
    for (int J = 0; J < R; J++)
      for (int I = 0; I < R; I++) {
        const int l = leafLevelOfCell(I, J), s = 1 << (finestLevel() - l);
        if (I % s == 0 && J % s == 0) fn(l, I / s, J / s);
      }
  }

 private:
  int index(int l, int i, int j) const { return j * (res(l) + 1) + i; }
  int leafLevelOfCell(int I, int J) const { return leafLevel_[J * res(finestLevel()) + I]; }
  void classifyNodes();

  int baseRes_, numLevels_, finestLeafLevel_ = 0;
  std::vector<uint8_t> leafLevel_;            // level of the leaf holding each finest cell
  std::vector<std::vector<GridNode>> nodes_;  // per level
  std::vector<std::vector<NodeKind>> kinds_;  // per level
};
