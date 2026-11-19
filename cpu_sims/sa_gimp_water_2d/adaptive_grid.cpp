#include "adaptive_grid.h"
#include <algorithm>

AdaptiveGrid::AdaptiveGrid(int baseRes, int numLevels)
    : baseRes_(baseRes), numLevels_(numLevels), nodes_(numLevels), kinds_(numLevels) {
  for (int l = 0; l < numLevels; l++) {
    const size_t n = size_t(res(l) + 1) * (res(l) + 1);
    nodes_[l].resize(n);
    kinds_[l].resize(n);
  }
  build([](int, int) { return 0; });
}

void AdaptiveGrid::build(const std::function<int(int, int)>& targetLevel) {
  const int Lf = finestLevel(), R = res(Lf);

  // maxTarget[l]: max requested level over the finest cells inside each level-l cell
  std::vector<std::vector<int>> maxTarget(numLevels_);
  maxTarget[Lf].resize(R * R);
  for (int J = 0; J < R; J++)
    for (int I = 0; I < R; I++)
      maxTarget[Lf][J * R + I] = std::clamp(targetLevel(I, J), 0, Lf);
  for (int l = Lf - 1; l >= 0; l--) {
    const int r = res(l), rc = res(l + 1);
    maxTarget[l].assign(r * r, 0);
    for (int j = 0; j < r; j++)
      for (int i = 0; i < r; i++)
        for (int b = 0; b < 2; b++)
          for (int a = 0; a < 2; a++)
            maxTarget[l][j * r + i] =
                std::max(maxTarget[l][j * r + i], maxTarget[l + 1][(2 * j + b) * rc + 2 * i + a]);
  }

  // A level-l cell is a leaf if nothing inside it asks for more than level l.
  leafLevel_.assign(R * R, 0);
  finestLeafLevel_ = 0;
  for (int J = 0; J < R; J++)
    for (int I = 0; I < R; I++)
      for (int l = 0; l <= Lf; l++) {
        const int s = Lf - l;
        if (maxTarget[l][(J >> s) * res(l) + (I >> s)] <= l) {
          leafLevel_[J * R + I] = uint8_t(l);
          finestLeafLevel_ = std::max(finestLeafLevel_, l);
          break;
        }
      }

  classifyNodes();
}

void AdaptiveGrid::classifyNodes() {
  const int Lf = finestLevel(), R = res(Lf);
  for (int l = 0; l < numLevels_; l++) {
    const int shift = Lf - l;
    for (int j = 0; j <= res(l); j++)
      for (int i = 0; i <= res(l); i++) {
        const int I = i << shift, J = j << shift;  // position in finest-cell units
        bool constrained = false;
        int owner = Lf + 1;  // coarsest leaf having this point as a corner

        // Inspect the (up to) four leaves touching this point.
        for (int dj = -1; dj <= 0; dj++)
          for (int di = -1; di <= 0; di++) {
            const int ci = I + di, cj = J + dj;
            if (ci < 0 || cj < 0 || ci >= R || cj >= R) continue;
            const int lv = leafLevelOfCell(ci, cj), s = 1 << (Lf - lv);
            if (I % s == 0 && J % s == 0)
              owner = std::min(owner, lv);  // a corner of this leaf
            else
              constrained = true;           // on an edge of a coarser leaf: T-junction
          }

        NodeKind k = NodeKind::Unused;
        if (constrained || owner < l) k = NodeKind::Ghost;
        else if (owner == l) k = NodeKind::Real;
        kinds_[l][index(l, i, j)] = k;
      }
  }
}

int AdaptiveGrid::leafLevelAt(const Vec2& x) const {
  const int R = res(finestLevel());
  const int I = std::clamp(int(x.x * R), 0, R - 1), J = std::clamp(int(x.y * R), 0, R - 1);
  return leafLevelOfCell(I, J);
}

int AdaptiveGrid::finestLeafLevelIn(const Vec2& lo, const Vec2& hi) const {
  const int R = res(finestLevel());
  const int I0 = std::clamp(int(std::floor(lo.x * R)), 0, R - 1);
  const int I1 = std::clamp(int(std::floor(hi.x * R)), 0, R - 1);
  const int J0 = std::clamp(int(std::floor(lo.y * R)), 0, R - 1);
  const int J1 = std::clamp(int(std::floor(hi.y * R)), 0, R - 1);
  int level = 0;
  for (int J = J0; J <= J1; J++)
    for (int I = I0; I <= I1; I++) level = std::max(level, leafLevelOfCell(I, J));
  return level;
}

void AdaptiveGrid::clearNodes() {
  for (auto& level : nodes_) std::fill(level.begin(), level.end(), GridNode{});
}

// Level-(l-1) nodes embedding a level-l node along one axis, with bilinear weights.
static int parents1D(int i, int idx[2], real w[2]) {
  idx[0] = i / 2;
  if (i % 2 == 0) { w[0] = 1; return 1; }
  idx[1] = i / 2 + 1;
  w[0] = w[1] = 0.5;
  return 2;
}

void AdaptiveGrid::restrictToReal() {
  // Finest to coarsest, so ghosts receiving data from finer ghosts pass it on too.
  for (int l = finestLevel(); l > 0; l--)
    for (int j = 0; j <= res(l); j++)
      for (int i = 0; i <= res(l); i++) {
        if (kind(l, i, j) != NodeKind::Ghost) continue;
        const GridNode& g = node(l, i, j);
        if (g.m == 0) continue;
        int pi[2], pj[2];
        real wi[2], wj[2];
        const int ni = parents1D(i, pi, wi), nj = parents1D(j, pj, wj);
        for (int b = 0; b < nj; b++)
          for (int a = 0; a < ni; a++) {
            GridNode& p = node(l - 1, pi[a], pj[b]);
            const real w = wi[a] * wj[b];
            p.m += w * g.m;
            p.mv += w * g.mv;
            p.f += w * g.f;
          }
      }
}

void AdaptiveGrid::prolongToGhosts() {
  // Coarsest to finest, so every ghost's parents are already known.
  for (int l = 1; l <= finestLevel(); l++)
    for (int j = 0; j <= res(l); j++)
      for (int i = 0; i <= res(l); i++) {
        if (kind(l, i, j) != NodeKind::Ghost) continue;
        GridNode& g = node(l, i, j);
        int pi[2], pj[2];
        real wi[2], wj[2];
        const int ni = parents1D(i, pi, wi), nj = parents1D(j, pj, wj);
        g.v = g.vNew = Vec2();
        for (int b = 0; b < nj; b++)
          for (int a = 0; a < ni; a++) {
            const GridNode& p = node(l - 1, pi[a], pj[b]);
            const real w = wi[a] * wj[b];
            g.v += w * p.v;
            g.vNew += w * p.vNew;
          }
      }
}
