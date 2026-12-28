// Four-center and RI transformations into a single triple's TNOs, followed
// by the simultaneous occupied/virtual permutations for the T0 numerators.
#include "triples.hpp"
#include "common/step.hpp"

#include <algorithm>
#include <cmath>

namespace tscf::detail {
namespace {

// Rows enumerate (i,a) for the three positions and one virtual tile.
// Use the RI layout: three occupied rows followed by a dense TNO square.
Matrix transform(const Matrix& occ, const Matrix& part, const Matrix& x, const Matrix& y,
                 const AoPairSource& source) {
  const Index r = x.cols() - 3, n = y.cols();
  Matrix g(3 * part.cols(), 3 * n + r * r);
  const Matrix half = source.half_transform(occ, part, 1);
  Matrix ao(x.rows(), x.rows());
  for (Index u = 0; u < half.cols(); ++u) {
    for (Index z = 0; z < half.rows(); ++z) {
      const auto [mu, nu] = source.ao_pairs()[z];
      ao(mu, nu) = half(z, u);
    }
    const Matrix projected = ao.selfadjointView<Eigen::Lower>() * x;
    auto* dst = g.row(u).data();
    Eigen::Map<Matrix>(dst, 3, n).noalias() = projected.leftCols(3).transpose() * y;
    Eigen::Map<Matrix>(dst + 3 * n, r, r).noalias() =
        projected.rightCols(r).transpose() * y.rightCols(r);
  }
  return g;
}

}  // namespace

// Stack consecutive auxiliary rows to share the right-hand rotation.
// Keep the narrow (ia) side for whitening even with rank-deficient metrics.
Matrix project_ri(const Triple& p, const std::vector<OrbitalBlock>& cache, const Matrix& w,
                  RiPanels& panels) {
  const Index r = p.energies.size(), n = p.neighbors.size(), aux = w.cols();
  const auto& t = p.rotation;
  const Index m = t.rows(), height = m + 3;
  // The contraction reads (ia|jm), (ia|jb) and (ia|bd) only. Omit the
  // unused (ia|bm) rectangle and contract one triangle of the symmetric
  // TNO block. Each raw slice uses the same frame on both orbital legs.
  const Index prefix = 3 * (n + r), width = prefix + triangular_size(r);
  Matrix left(aux, 3 * r), right(aux, width), vv(r, r);
  const auto rows = checked_product(panels.rows, height);
  // Reserve explicitly to avoid geometric vector growth beyond the planned tile.
  panels.packed.reserve(checked_product(rows, m));
  panels.half.reserve(checked_product(rows, r));
  if (panels.packed.size() < checked_product(rows, m)) panels.packed.resize(rows * m);
  if (panels.half.size() < checked_product(rows, r)) panels.half.resize(rows * r);
  Indices cols(m), lengths;
  Index q = 0;
  for (auto atom : p.fit) {
    const auto& data = cache[atom];
    // Atom-complete PAO selections normally consist of just a few runs.
    // Compute contiguous copy lengths once for the whole fitting atom.
    lengths.clear();
    for (Index i = 0; i < m; ++i) {
      cols[i] = data.pao_column[p.paos[i]];
      if (cols[i] < 0) throw std::logic_error("Missing triples PAO cache column");
      if (!i || cols[i] != cols[i - 1] + 1) lengths.push_back(0);
      ++lengths.back();
    }
    // A contiguous PAO block can go directly to GEMM without a gather.
    const bool direct = lengths.size() == 1;
    const Index gather = direct ? 3 : height;
    for (Index first = 0; first < data.rows.rows();) {
      const Index count = std::min<Index>(panels.rows, data.rows.rows() - first);
      Eigen::Map<Matrix> packed(panels.packed.data(), count * height, m);
      Eigen::Map<Matrix> half(panels.half.data(), count * height, r);
      for (Index b = 0; b < count; ++b) {
        Eigen::Map<const Matrix> raw(data.rows.row(first + b).data(), data.width, data.width);
        for (Index i = 0; i < gather; ++i) {
          const auto* src = raw.row(i < 3 ? p.key[i] : cols[i - 3]).data();
          auto* dst = packed.row(b * gather + i).data();
          Index offset = 0;
          for (auto length : lengths) {
            std::copy_n(src + cols[offset], length, dst + offset);
            offset += length;
          }
        }
      }
      const Index gathered = count * gather;
      half.topRows(gathered).noalias() = packed.topRows(gathered) * t;
      for (Index b = 0; b < count; ++b, ++q) {
        Eigen::Map<const Matrix> raw(data.rows.row(first + b).data(), data.width, data.width);
        auto* dst = right.row(q).data();
        Eigen::Map<Matrix> top(dst, 3, n + r);
        top.leftCols(n) = raw(p.key, p.neighbors);
        top.rightCols(r) = half.middleRows(b * gather, 3);
        Eigen::Map<Matrix>(left.row(q).data(), 3, r) = top.rightCols(r);
        auto rotated = half.middleRows(direct ? gathered : b * height + 3, m);
        if (direct) rotated.noalias() = raw.block(cols[0], cols[0], m, m) * t;
        vv.noalias() = t.transpose() * rotated;
        dst += prefix;
        for (Index i = 0; i < r; ++i) {
          std::copy_n(vv.row(i).data(), i + 1, dst);
          dst += i + 1;
        }
      }
      first += count;
    }
  }
  if (q != aux) throw std::logic_error("Inconsistent triples fitting domain");
  const Matrix whitened = w * left;
  left.noalias() = w.transpose() * whitened;
  // Expand after contraction when only 3r rows remain. Copy backwards
  // before mirroring so the packed source and full destination may overlap.
  Matrix g(3 * r, prefix + r * r);
  g.leftCols(width).noalias() = left.transpose() * right;
  for (Index u = 0; u < g.rows(); ++u) {
    auto* data = g.row(u).data() + prefix;
    Index end = width - prefix;
    for (Index i = r - 1; i > 0; --i) {
      end -= i + 1;
      if (end != i * r)
        std::copy_backward(data + end, data + end + i + 1, data + i * r + i + 1);
    }
    for (Index i = 1; i < r; ++i)
      for (Index j = 0; j < i; ++j) data[j * r + i] = data[i * r + j];
  }
  return g;
}

namespace {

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
  const Index batch = std::min(width, triples_contraction_batch);
  Matrix virtual_integrals(batch * r, r), occupied_integrals(batch, n), connected(batch, r * r);
  for (Index begin = 0; begin < width; begin += batch) {
    const Index count = std::min(batch, width - begin);
    for (Index a = 0; a < count; ++a) {
      const auto* ptr = g.row(i * width + begin + a).data();
      const Eigen::Map<const Matrix> row(ptr, 3, n + r);
      virtual_integrals.middleRows(a * r, r) = Eigen::Map<const Matrix>(ptr + row.size(), r, r);
      occupied_integrals.row(a) = row.row(j).head(n);
    }
    Eigen::Map<Matrix>(connected.data(), count * r, r).noalias() =
        virtual_integrals.topRows(count * r) * tjk;
    connected.topRows(count).noalias() -= occupied_integrals.topRows(count) * tmk;
    for (Index a = 0; a < count; ++a) {
      const auto* ptr = g.row(i * width + begin + a).data();
      const Eigen::Map<const Matrix> row(ptr, 3, n + r);
      const Eigen::Map<const Matrix> numerator(connected.row(a).data(), r, r);
      for (Index b = 0; b < r; ++b)
        for (Index c = 0; c < r; ++c) {
          const Index z = (first + begin + a) * stride[i] + b * stride[j] + c * stride[k];
          w.data()[z] += numerator(b, c);
          v.data()[z] += numerator(b, c) + 0.5 * row(j, n + b) * tk[c];
        }
    }
  }
}

// Contracts spin permutations against stored amplitudes or T0 denominators.
template<class Amplitude>
double contract_energy(const TripleKey& key, const Matrix& v, Amplitude amplitude) {
  const Index r = v.rows();
  double sum = 0;
  // Spin traces for identity, cycles and transpositions are 8, 2 and -4.
  // Grouping the six ordered occupied tuples cancels the 1/6 prefactor,
  // except for a twofold stabilizer when two occupied indices coincide.
  for (Index a = 0; a < r; ++a)
    for (Index b = 0; b < r; ++b)
      for (Index c = 0; c < r; ++c) {
        const double spin = 8 * v(a, b * r + c) + 2 * (v(b, c * r + a) + v(c, a * r + b)) -
                            4 * (v(a, c * r + b) + v(b, a * r + c) + v(c, b * r + a));
        sum += amplitude(a, b, c) * spin;
      }
  if (!std::isfinite(sum)) throw std::runtime_error("Nonfinite local triples energy");
  return (key[0] == key[1] || key[1] == key[2]) ? 0.5 * sum : sum;
}

}  // namespace

double triple_energy(const TripleKey& key, const Matrix& t, const Matrix& v) {
  return contract_energy(key, v, [&](Index a, Index b, Index c) { return t(a, b * t.rows() + c); });
}

void build_triple(Triple& p, const PairGraph& graph, const DlpnoCcsdResult& cc,
                  const Matrix& occupied, const Matrix& virtuals, const AoPairSource* source,
                  const std::vector<OrbitalBlock>& cache, const Matrix& whitening,
                  TriplesProfile& profile, RiPanels& scratch, Index tile, TripleStore& store,
                  bool reuse, TripleState* state) {
  const Index r = p.energies.size(), n = p.neighbors.size(), a = occupied.rows();
  const double start = steady_seconds();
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
  double transforms = steady_seconds() - start;
  Matrix w = Matrix::Zero(r, r * r), v = w;
  std::array<Vector, 3> singles;
  std::array<Matrix, 3> panels;
  for (int k = 0; k < 3; ++k) {
    const auto l = p.key[k];
    singles[k] = p.coefficients.transpose() * graph.singles(l).coefficients * cc.singles[l];
  }
  for (Index first = 0; first < r; first += tile) {
    const auto width = std::min(tile, r - first);
    const double begin = steady_seconds();
    const Matrix g = source ? transform(x.leftCols(3), y.middleCols(n + first, width), x, y, *source)
                            : project_ri(p, cache, whitening, scratch);
    transforms += steady_seconds() - begin;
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
  const auto& e = p.energies;
  const auto amplitude = [&](Index u, Index b, Index c) {
    return w(u, b * r + c) / (p.occupied_sum - e[u] - e[b] - e[c]);
  };
  if (state) {
    Matrix t(r, r * r);
    for (Index u = 0; u < r; ++u)
      for (Index b = 0; b < r; ++b)
        for (Index c = 0; c < r; ++c)
          t(u, b * r + c) = amplitude(u, b, c);
    p.energy = triple_energy(p.key, t, v);
    store.put(state->w, std::move(w));
    store.put(state->v, std::move(v));
    store.put(state->amplitudes[0], std::move(t));
  } else p.energy = contract_energy(p.key, v, amplitude);
  profile.contraction_worker_seconds += steady_seconds() - start - transforms;
}

}  // namespace tscf::detail
