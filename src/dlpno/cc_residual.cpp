// Jiang et al. (2024), Eqs. 75-101, in spatial-orbital, chemists' notation.
// Pair-local T1 transformations precede a barrier. A second pass gathers
// R1 in ii and R2 in ij without concurrent updates to a shared residual.
#include "cc.hpp"
#include "runtime/dynamic.hpp"

namespace tscf::detail {
namespace {

// Returns the local occupied row of a known common neighbor.
Index row(const Pair& p, Index i) {
  return std::lower_bound(p.neighbors.begin(), p.neighbors.end(), i) - p.neighbors.begin();
}

// Returns the oriented matrix, exchanging virtual labels when necessary.
Matrix ordered(const Matrix& t, Index i, Index j) {
  if (i > j) return t.transpose();
  return t;
}

// Forms closed-shell exchange-adapted doubles or integrals.
Matrix spin(const Matrix& t) { return 2 * t - t.transpose(); }

// Quantities specific to one orientation (i,k) of a unique pair.
struct Directed {
  Matrix gamma, delta;  // gamma_ki and delta_ik, without bare J,K.
  Vector a;            // Singles A_i from u_ki.
  Matrix b;            // Rows of (i m|k c) for singles B_m.
  double foo = 0;      // Partially dressed F_ik.
};

struct Dressed {
  Directed side[2];
  Matrix singles, beta, fvv, fov, ladder;
  Vector fai;  // Only for a diagonal pair.
};

// Provides projections and oriented views for the current immutable state.
struct Sweep {
  const PairGraph& g;
  const DlpnoCcsdResult& state;
  std::vector<Dressed> data;

  // Projects T_i from ii to p.
  Vector single(const Pair& p, Index i) const {
    return g.overlap(p, g.get(i, i)) * state.singles[i];
  }

  // Returns the doubles block for either orientation.
  Matrix t(Index i, Index j) const {
    return ordered(state.doubles[g.get(i, j).id], i, j);
  }

  // Returns the (ia|jb) block from the rebuilt space.
  Matrix integral(Index i, Index j) const {
    return ordered(g.get(i, j).integrals, i, j);
  }

  // Borrows the transformed terms of one ordered pair.
  const Directed& side(Index i, Index j) const {
    return data[g.get(i, j).id].side[i > j];
  }

  // Adds the remaining gamma and delta diagrams through the triangle
  // ik, il, kl. Contract the internal d directly between il and kl.
  void triangle(const Pair& p, Index i, Index k, Directed& d) const {
    for (auto l : p.neighbors) {
      const auto& il = g.get(i, l);
      const auto& kl = g.get(k, l);
      const auto& left = g.overlap(p, il);
      const auto& bridge = g.overlap(il, kl);
      const auto& right = g.overlap(kl, p);
      const Matrix kkl = integral(k, l), llk = spin(kkl.transpose());
      const Matrix product = single(p, l) * single(kl, i).transpose();
      d.gamma.noalias() -= (product + 0.5 * left * t(l, i) * bridge) * kkl * right;
      d.delta.noalias() += (0.5 * left * spin(t(i, l)) * bridge - product) * llk * right;
    }
  }

  // Accumulates the occupied and virtual Fock dressing and local ladders.
  // For each factor row the transformed virtual bra is a - sum_k t_k^a k,
  // and the transformed occupied ket is i + sum_b t_i^b b.
  void dress(const Pair& p, const LocalStore& store, std::vector<double>& buffer) {
    auto& z = data[p.id];
    const Index r = p.energies.size(), n = p.neighbors.size(), m = n + r;
    const Index u = row(p, p.i), v = row(p, p.j);
    const auto& t2 = state.doubles[p.id];
    auto& s = z.singles;
    s.resize(n, r);
    for (Index k = 0; k < n; ++k) s.row(k) = single(p, p.neighbors[k]).transpose();
    z.beta = Matrix::Zero(n, n);
    z.fvv = p.energies.asDiagonal();
    z.fov = Matrix::Zero(n, r);
    z.ladder = Matrix::Zero(r, r);
    z.fai = Vector::Zero(r);
    for (auto& d : z.side) {
      d.gamma = d.delta = Matrix::Zero(r, r);
      d.a = Vector::Zero(r);
      d.b = Matrix::Zero(n, r);
    }
    const Matrix uik = spin(t2);
    // Shapes are fixed for this pair. Keep the dressing scratch across
    // rows and borrow both RI legs directly from the same whitened row.
    Matrix bra, sx(r, r), xs(n, n), correction(r, r), lvv, rvv;
    Matrix expanded;
    if (!store.ri()) {
      bra.resize(m, m);
      expanded.resize(m, m);
    }
    Vector li, rj, ai, bj;
    store.rows(p, buffer, [&](Index first, Index count, const double* data) {
      for (Index q = 0; q < count; ++q) {
        if (!store.ri()) {
          store.bra(p, first + q, bra);
          const auto* packed = data + q * upper_start(m, m);
          for (Index i = 0; i < m; ++i) {
            std::copy_n(packed + upper_start(i, m), m - i, &expanded(i, i));
            for (Index j = 0; j < i; ++j) expanded(i, j) = expanded(j, i);
          }
        }
        const Eigen::Map<const Matrix> right(store.ri() ? data + q * m * m : expanded.data(), m, m);
        const Eigen::Map<const Matrix> left(store.ri() ? right.data() : bra.data(), m, m);
        const auto lo = left.topLeftCorner(n, n);
        const auto ro = right.topLeftCorner(n, n);
        const auto lx = left.topRightCorner(n, r);
        const auto rx = right.topRightCorner(n, r);
        const auto lv = left.bottomRightCorner(r, r);
        const auto rv = right.bottomRightCorner(r, r);
        const double charge = rx.cwiseProduct(s).sum();
        sx.noalias() = s.transpose() * rx;
        xs.noalias() = lx * s.transpose();
        if (!p.weak) {
          lvv.noalias() = lv - s.transpose() * lx;
          rvv = rv - sx;
          li = lo.col(u) + xs.col(u);
          rj = ro.col(v) + rx * s.row(v).transpose();
          ai = lx.row(u).transpose() + lv * s.row(u).transpose() - s.transpose() * li;
          bj = rx.row(v).transpose() + rv * s.row(v).transpose() - s.transpose() * rj;
          z.ladder.noalias() += ai * bj.transpose();
          z.ladder.noalias() += lvv * t2 * rvv.transpose();
          z.beta.noalias() += li * rj.transpose();
          z.beta.noalias() += lx * t2 * rx.transpose();
          z.fov.noalias() += 2 * charge * lx - xs * rx;
          z.fvv.noalias() += 2 * charge * lv - lv * sx;
          if (u == v)
            z.fai.noalias() += 2 * charge * lx.row(u).transpose() - lv * (s.transpose() * ro.col(u));
        }
        for (int rev = 0; rev <= (u != v); ++rev) {
          auto& d = z.side[rev];
          const Index i = rev ? v : u, k = rev ? u : v;
          d.foo += 2 * charge * lo(i, k) - xs.row(i).dot(ro.col(k));
          correction = xs(k, i) * rv - lo(i, k) * sx;
          d.gamma += correction;
          d.delta -= correction;
          d.delta.noalias() += 2 * (lv * s.row(i).transpose() - s.transpose() * lo.col(i)) * rx.row(k);
          d.b.noalias() += lo.col(i) * rx.row(k);
          if (rev) d.a.noalias() += rv * (uik.transpose() * lx.row(k).transpose());
          else d.a.noalias() += rv * (uik * lx.row(k).transpose());
        }
      }
    });
    // Singles already subtract T1 * Fov * T1 through occupied(). Use the
    // partially dressed virtual block here to count this term exactly once.
    if (u == v) z.fai.noalias() += z.fvv * s.row(u).transpose();
    z.fvv.noalias() -= s.transpose() * z.fov;
    triangle(p, p.i, p.j, z.side[0]);
    if (u != v) triangle(p, p.j, p.i, z.side[1]);
  }

  // Completes the occupied Fock matrix with the diagonal-space T1 dressing
  // and the u_lj K_li term. The latter also enters singles with opposite sign.
  double occupied(Index i, Index j) const {
    const auto& jj = g.get(j, j);
    double f = state.mp2.occupied_fock(i, j) + side(i, j).foo +
               data[jj.id].fov.row(row(jj, i)).dot(state.singles[j]);
    for (auto l : g.get(i, j).neighbors) {
      const auto& o = g.overlap(g.get(l, i), g.get(l, j));
      f += (o * spin(t(l, j)) * o.transpose()).cwiseProduct(integral(l, i)).sum();
    }
    return f;
  }

  // Gathers A, B and C in ii. Using the fully dressed occupied matrix
  // includes both the T1 Fock term and the negative A projection correction.
  Vector singles(const Pair& ii, const Matrix& foo) const {
    const Index i = ii.i;
    Vector r = data[ii.id].fai;
    for (auto k : ii.neighbors) {
      const auto& ik = g.get(i, k);
      r -= foo(k, i) * single(ii, k);
      Vector f = Vector::Zero(ik.energies.size());
      for (auto l : ik.neighbors) {
        const auto& kl = g.get(k, l);
        const Matrix b = integral(k, l);
        f.noalias() += g.overlap(ik, kl) * (spin(b) * single(kl, l));
        const Vector h = side(k, l).b.row(row(kl, i)).transpose() + b.transpose() * single(kl, i);
        r.noalias() -= g.overlap(ii, kl) * (spin(t(k, l)) * h);
      }
      r.noalias() += g.overlap(ii, ik) * (side(i, k).a + spin(t(i, k)) * f);
    }
    return r;
  }

  // Evaluates C, D and G for one ordering. Bare J,K connect p to jk
  // directly. Only the correlated gamma,delta terms pass through ik.
  Matrix particle_hole(const Pair& p, Index i, Index j, const Matrix& cross,
                       Index& col, const Matrix& foo) const {
    const Index r = p.energies.size();
    Matrix c = Matrix::Zero(r, r), out = c;
    for (auto k : p.neighbors) {
      const auto& ik = g.get(i, k);
      const auto& jk = g.get(j, k);
      const auto& d = side(i, k);
      const Index w = jk.energies.size();
      const auto direct = cross.middleCols(col, w);
      const auto exchange = cross.middleCols(col + w, w);
      col += 2 * w;
      const auto& left = g.overlap(p, ik);
      const auto& right = g.overlap(ik, jk);
      const auto& back = g.overlap(jk, p);
      const Matrix tjk = t(j, k);
      c.noalias() -= (direct + left * d.gamma * right) * tjk * back;
      out.noalias() += 0.5 * (2 * exchange - direct + left * d.delta * right) *
                       spin(tjk).transpose() * back;
      out.noalias() -= foo(k, j) * left * t(i, k) * left.transpose();
    }
    return out + 0.5 * c + c.transpose();
  }

  // Completes beta and the modified virtual Fock ladder with projected
  // neighboring doubles and then adds both simultaneous permutations.
  Matrix doubles(const Pair& p, const Matrix& foo, const Matrix& cross) const {
    const auto& z = data[p.id];
    Matrix r = z.ladder, f = z.fvv;
    for (auto k : p.neighbors)
      for (auto l : p.neighbors) {
        const auto* kl = g.find(k, l);
        if (!kl) continue;
        const auto& o = g.overlap(p, *kl);
        const Matrix b = t(k, l);
        r.noalias() += z.beta(row(p, k), row(p, l)) * o * b * o.transpose();
        f.noalias() -= o * (spin(b) * integral(k, l).transpose()) * o.transpose();
      }
    const auto& b = state.doubles[p.id];
    r.noalias() += f * b + b * f.transpose();
    Index col = 0;
    r += particle_hole(p, p.i, p.j, cross, col, foo);
    r += particle_hole(p, p.j, p.i, cross, col, foo).transpose();
    if (p.i == p.j) r = (0.5 * (r + r.transpose())).eval();
    return r;
  }
};

}  // namespace

LocalResidual cc_residual(const PairGraph& graph, const LocalStore& store,
                          const DlpnoCcsdResult& state, int workers) {
  const size_t count = graph.pairs.size();
  Sweep sweep{graph, state, std::vector<Dressed>(count)};
  Matrix foo = state.mp2.occupied_fock;
  LocalResidual result;
  result.singles.resize(foo.rows());
  result.doubles.resize(count);
  parallel_queue(count, workers, [&](int, auto next) {
    std::vector<double> buffer;
    for (auto task = next(); task < count; task = next())
      sweep.dress(graph.pairs[store.scheduled_pair(task)], store, buffer);
  });
  // Each unordered pair owns both entries. Finish all of foo before R1/R2.
  parallel_dynamic(count, workers, [&](size_t task, int) {
    const auto& p = graph.pairs[store.scheduled_pair(task)];
    foo(p.i, p.j) = sweep.occupied(p.i, p.j);
    if (p.i != p.j) foo(p.j, p.i) = sweep.occupied(p.j, p.i);
  });
  parallel_dynamic(count, workers, [&](size_t task, int) {
    const auto id = store.scheduled_pair(task);
    const auto& p = graph.pairs[id];
    if (p.i == p.j) result.singles[p.i] = sweep.singles(p, foo);
    if (!p.weak) result.doubles[id] = sweep.doubles(p, foo, store.cross(p));
  });
  return result;
}

}  // namespace tscf::detail
