// Four-center and RI transformations into a single triple's TNOs, followed
// by the simultaneous occupied/virtual permutations for the T0 numerators.
#include "triples.hpp"

#include <cmath>
#include <omp.h>

namespace tscf::detail {
namespace {

// Rows enumerate (i,a) for the three positions and one virtual tile.
// Each row stores (ia|xy), x in [i,j,k,TNOs], y in [neighbors,TNOs].
Matrix transform(const Matrix& occ, const Matrix& part, const Matrix& x, const Matrix& y,
                 const AoPairSource& source) {
  const Index m = x.cols(), n = y.cols();
  Matrix g(3 * part.cols(), m * n);
  const Matrix half = source.half_transform(occ, part, 1);
  Matrix ao(x.rows(), x.rows());
  for (Index u = 0; u < half.cols(); ++u) {
    for (Index z = 0; z < half.rows(); ++z) {
      const auto [mu, nu] = source.ao_pairs()[z];
      ao(mu, nu) = half(z, u);
    }
    Eigen::Map<Matrix>(g.row(u).data(), m, n) = transform_ao_pair(ao, x, y);
  }
  return g;
}

// Extracts only the selected LMO/PAO blocks for a triple. Apply W^T W
// to the narrow (ia) leg so the large (xy) block needs no whitening.
Matrix project_ri(const Triple& p, const std::vector<OrbitalBlock>& cache, const Matrix& w) {
  const Index r = p.energies.size(), n = p.neighbors.size(), aux = w.cols();
  Matrix left(aux, 3 * r), right(aux, (3 + r) * (n + r));
  const auto& t = p.rotation;
  Matrix vv(t.rows(), t.rows()), half(t.rows(), r);
  Indices cols(t.rows());
  Index q = 0;
  // select() concatenates shells in fitting-atom order. Preserve that order
  // exactly when gathering the right-hand side of the metric solve.
  for (auto atom : p.fit) {
    const auto& data = cache[atom];
    for (size_t i = 0; i < cols.size(); ++i) {
      cols[i] = data.pao_column[p.paos[i]];
      if (cols[i] < 0) throw std::logic_error("Missing triples PAO cache column");
    }
    for (Index j = 0; j < data.rows.rows(); ++j, ++q) {
      Eigen::Map<const Matrix> raw(data.rows.row(j).data(), data.width, data.width);
      Eigen::Map<Matrix> block(right.row(q).data(), 3 + r, n + r);
      block.topLeftCorner(3, n) = raw(p.key, p.neighbors);
      block.topRightCorner(3, r).noalias() = raw(p.key, cols) * t;
      Eigen::Map<Matrix>(left.row(q).data(), 3, r) = block.topRightCorner(3, r);
      block.bottomLeftCorner(r, n).noalias() = t.transpose() * raw(cols, p.neighbors);
      vv = raw(cols, cols);
      half.noalias() = vv * t;
      block.bottomRightCorner(r, r).noalias() = t.transpose() * half;
    }
  }
  if (q != aux) throw std::logic_error("Inconsistent triples fitting domain");
  const Matrix whitened = w * left;
  left.noalias() = w.transpose() * whitened;
  return left.transpose() * right;
}

// Returns projected final doubles in the requested occupied orientation.
Matrix doubles(const PairGraph& graph, const DlpnoCcsdResult& cc, const Triple& p, Index i,
               Index j) {
  const auto& q = graph.get(i, j);
  return project_pair(p.coefficients, q.coefficients, cc.doubles[q.id], i > j);
}

// Adds (ia|bd) T(jd,kc) - (ia|jm) T(mb,kc) and the disconnected
// (ia|jb) T(kc) / 2. The converged RHF occupied-virtual Fock block is zero.
// Both orientations of ij occur in the permutation sum.
void add_terms(const Triple& p, const Matrix& g, Index first, Index i, Index j, Index k,
               const Eigen::Map<const Matrix>& tjk, const Matrix& tmk, const Vector& tk, Matrix& w, Matrix& v) {
  const Index r = tk.size(), n = p.neighbors.size(), width = g.rows() / 3;
  const TripleKey stride{r * r, r, 1};
  Matrix connected(r, r);
  for (Index a = 0; a < width; ++a) {
    const Eigen::Map<const Matrix> row(g.row(i * width + a).data(), 3 + r, n + r);
    connected.noalias() = row.bottomRightCorner(r, r) * tjk;
    Eigen::Map<Eigen::RowVectorXd>(connected.data(), r * r).noalias() -= row.row(j).head(n) * tmk;
    for (Index b = 0; b < r; ++b)
      for (Index c = 0; c < r; ++c) {
        const Index z = (first + a) * stride[i] + b * stride[j] + c * stride[k];
        w.data()[z] += connected(b, c);
        v.data()[z] += connected(b, c) + 0.5 * row(j, n + b) * tk[c];
      }
  }
}

}  // namespace

double triple_energy(const TripleKey& key, const Matrix& t, const Matrix& v) {
  const Index r = t.rows();
  double sum = 0;
  // Spin traces for identity, cycles and transpositions are 8, 2 and -4.
  // Grouping the six ordered occupied tuples cancels the 1/6 prefactor,
  // except for a twofold stabilizer when two occupied indices coincide.
  for (Index a = 0; a < r; ++a)
    for (Index b = 0; b < r; ++b)
      for (Index c = 0; c < r; ++c) {
        const double spin = 8 * v(a, b * r + c) + 2 * (v(b, c * r + a) + v(c, a * r + b)) -
                            4 * (v(a, c * r + b) + v(b, a * r + c) + v(c, b * r + a));
        sum += t(a, b * r + c) * spin;
      }
  if (!std::isfinite(sum)) throw std::runtime_error("Nonfinite local triples energy");
  return (key[0] == key[1] || key[1] == key[2]) ? 0.5 * sum : sum;
}

void build_triple(Triple& p, const PairGraph& graph, const DlpnoCcsdResult& cc,
                  const Matrix& occupied, const Matrix& virtuals, const AoPairSource* source,
                  const std::vector<OrbitalBlock>& cache, const Matrix& whitening,
                  TriplesProfile& profile, Index tile, TripleStore& store,
                  bool reuse, TripleState* state) {
  const Index r = p.energies.size(), n = p.neighbors.size(), a = occupied.rows();
  const double start = omp_get_wtime();
  Matrix x, y;
  if (source) {
    x.resize(a, 3 + r);
    y.resize(a, n + r);
    for (int u = 0; u < 3; ++u) x.col(u) = occupied.col(p.key[u]);
    for (Index u = 0; u < n; ++u) y.col(u) = occupied.col(p.neighbors[u]);
    x.rightCols(r).noalias() = virtuals * p.coefficients;
    y.rightCols(r) = x.rightCols(r);
  } else if (tile < r) {
    throw std::logic_error("RI triples require a complete integral block");
  }
  double transforms = omp_get_wtime() - start;
  Matrix w = Matrix::Zero(r, r * r), v = w;
  std::array<Vector, 3> singles;
  std::array<Matrix, 3> panels;
  for (int k = 0; k < 3; ++k) {
    const auto l = p.key[k];
    singles[k] = p.coefficients.transpose() * graph.get(l, l).coefficients * cc.singles[l];
  }
  for (Index first = 0; first < r; first += tile) {
    const auto width = std::min(tile, r - first);
    const double begin = omp_get_wtime();
    const Matrix g = source ? transform(x.leftCols(3), y.middleCols(n + first, width), x, y, *source)
                            : project_ri(p, cache, whitening);
    transforms += omp_get_wtime() - begin;
    for (int k = 0; k < 3; ++k) {
      const auto l = p.key[k];
      auto& tmk = panels[reuse ? k : 0];
      if (!reuse || !first) {
        tmk.resize(n, r * r);
        for (Index m = 0; m < n; ++m) {
          const Matrix t = doubles(graph, cc, p, p.neighbors[m], l);
          tmk.row(m) = Eigen::Map<const Eigen::RowVectorXd>(t.data(), r * r);
        }
      }
      // Every occupied edge of this triangle belongs to the neighborhood.
      // Borrow the corresponding oriented doubles from the packed panel.
      for (int j = 0; j < 3; ++j) {
        if (j == k) continue;
        const auto it = std::find(p.neighbors.begin(), p.neighbors.end(), p.key[j]);
        if (it == p.neighbors.end()) throw std::logic_error("Missing triangle edge");
        const Eigen::Map<const Matrix> tjk(tmk.row(it - p.neighbors.begin()).data(), r, r);
        add_terms(p, g, first, 3 - j - k, j, k, tjk, tmk, singles[k], w, v);
      }
    }
  }
  profile.transform_worker_seconds += transforms;
  for (auto& panel : panels) panel.resize(0, 0);
  Matrix t(r, r * r);
  const auto& e = p.energies;
  for (Index u = 0; u < r; ++u)
    for (Index b = 0; b < r; ++b)
      for (Index c = 0; c < r; ++c)
        t(u, b * r + c) = w(u, b * r + c) / (p.occupied_sum - e[u] - e[b] - e[c]);
  p.energy = triple_energy(p.key, t, v);
  if (state) {
    store.put(state->w, std::move(w));
    store.put(state->v, std::move(v));
    store.put(state->amplitudes[0], std::move(t));
  }
  profile.contraction_worker_seconds += omp_get_wtime() - start - transforms;
}

}  // namespace tscf::detail
