// Jiang et al. (2024), Eqs. 75-101, in spatial-orbital, chemists' notation.
// Pair-local T1 transformations precede a barrier. A second pass gathers
// R1 in ii and R2 in ij without concurrent updates to a shared residual.
#include "cc.hpp"
#include "runtime/dynamic.hpp"

namespace tscf::detail {
namespace {

// Returns the local occupied row of an occupied neighbor.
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

  // Projects T_i from its own basis to p.
  Vector single(const Pair& p, Index i) const {
    return g.single_overlap(p, i) * state.singles[i];
  }

  // Returns the doubles block for either orientation.
  Matrix t(Index i, Index j) const {
    const auto& p = g.get(i, j);
    const auto& block = state.doubles[p.id];
    if (!g.use_doubles(p)) return Matrix::Zero(block.rows(), block.cols());
    return ordered(block, i, j);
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
      const auto* kl = g.find(k, l);
      if (!kl) continue;
      const auto& right = g.overlap(*kl, p);
      const Matrix kkl = integral(k, l), llk = spin(kkl.transpose());
      // A disconnected T1 product needs no il doubles frame.
      const Matrix product = single(p, l) * single(*kl, i).transpose();
      if (const auto* il = g.find(i, l)) {
        const auto& left = g.overlap(p, *il);
        const auto& bridge = g.overlap(*il, *kl);
        d.gamma.noalias() -= (product + 0.5 * left * t(l, i) * bridge) * kkl * right;
        d.delta.noalias() += (0.5 * left * spin(t(i, l)) * bridge - product) * llk * right;
      } else {
        d.gamma.noalias() -= product * kkl * right;
        d.delta.noalias() -= product * llk * right;
      }
    }
  }

  // Accumulates the occupied and virtual Fock dressing and local ladders.
  // For each factor row the transformed virtual bra is a - sum_k t_k^a k,
  // and the transformed occupied ket is i + sum_b t_i^b b.
  void dress(const Pair& p, const LocalStore& store, std::vector<double>& buffer,
             double* unpack_seconds, double* read_seconds) {
    auto& z = data[p.id];
    const Index r = p.energies.size(), n = p.neighbors.size(), m = n + r;
    const Index u = row(p, p.i), v = row(p, p.j);
    const bool singles_only = p.id >= g.pairs.size();
    const bool build_single = p.i == p.j && g.singles(p.i).id == p.id;
    const bool projected_single = build_single && !g.pair_singles_fock &&
                                  !store.singles_linear(p).size();
    const Matrix* t2 = singles_only ? nullptr : &state.doubles[p.id];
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
    Matrix uik;
    if (!singles_only) {
      if (g.use_doubles(p)) uik = spin(*t2);
      else uik = Matrix::Zero(r, r);
    }
    // Shapes are fixed for this pair. Keep the dressing scratch across
    // rows and borrow both RI legs directly from the same whitened row.
    Matrix bra, sx(r, r), xs(n, n), correction(r, r), lvv, rvv;
    Matrix expanded;
    const bool compact = store.compact(p);
    if (!store.ri()) {
      bra.resize(m, m);
      expanded.resize(m, m);
    } else if (compact) {
      expanded = Matrix::Zero(m, m);
    }
    Vector li, rj, ai, bj;
    store.rows(p, buffer, [&](Index first, Index count, const double* data) {
      for (Index q = 0; q < count; ++q) {
        if (compact) {
          const auto unpack_start = unpack_seconds ? steady_seconds() : 0.0;
          const Index columns = n * (2 + r) + triangular_size(r);
          const double* packed = data + q * columns;
          expanded.col(u).head(n) = Eigen::Map<const Vector>(packed, n);
          expanded.col(v).head(n) = Eigen::Map<const Vector>(packed + n, n);
          expanded.topRightCorner(n, r) = Eigen::Map<const Matrix>(packed + 2 * n, n, r);
          packed += n * (2 + r);
          auto vv = expanded.bottomRightCorner(r, r);
          for (Index i = 0; i < r; ++i) {
            std::copy_n(packed, i + 1, vv.row(i).data());
            vv.col(i).head(i) = vv.row(i).head(i).transpose();
            packed += i + 1;
          }
          if (unpack_seconds) *unpack_seconds += steady_seconds() - unpack_start;
        } else if (!store.ri()) {
          store.bra(p, first + q, bra);
          const auto* packed = data + q * upper_start(m, m);
          for (Index i = 0; i < m; ++i) {
            std::copy_n(packed + upper_start(i, m), m - i, &expanded(i, i));
            for (Index j = 0; j < i; ++j) expanded(i, j) = expanded(j, i);
          }
        }
        const Eigen::Map<const Matrix> right(store.ri() && !compact ? data + q * m * m
                                                                  : expanded.data(), m, m);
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
          z.fov.noalias() += 2 * charge * lx - xs * rx;
          z.fvv.noalias() += 2 * charge * lv - lv * sx;
          if (projected_single)
            z.fai.noalias() += 2 * charge * lx.row(u).transpose() - lv * (s.transpose() * ro.col(u));
        }
        if (singles_only) continue;
        if (!p.weak) {
          lvv.noalias() = lv - s.transpose() * lx;
          rvv = rv - sx;
          li = lo.col(u) + xs.col(u);
          rj = ro.col(v) + rx * s.row(v).transpose();
          ai = lx.row(u).transpose() + lv * s.row(u).transpose() - s.transpose() * li;
          bj = rx.row(v).transpose() + rv * s.row(v).transpose() - s.transpose() * rj;
          z.ladder.noalias() += ai * bj.transpose();
          z.ladder.noalias() += lvv * *t2 * rvv.transpose();
          z.beta.noalias() += li * rj.transpose();
          z.beta.noalias() += lx * *t2 * rx.transpose();
        }
        for (int rev = 0; rev <= (u != v); ++rev) {
          auto& d = z.side[rev];
          const Index i = rev ? v : u, k = rev ? u : v;
          // Both virtual legs of 2(ia|kc) - (ik|ac) use the strong ik
          // space. Its return projection is shared with the singles A term.
          if (g.pair_singles_fock)
            d.a.noalias() += 2 * rx.row(k).dot(s.row(k)) * lx.row(i).transpose()
                             - lo(i, k) * (rv * s.row(k).transpose());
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
    }, compact ? read_seconds : nullptr);
    // Singles already subtract T1 * Fov * T1 through occupied(). Use the
    // partially dressed virtual block here to count this term exactly once.
    if (build_single) z.fai.noalias() += z.fvv * s.row(u).transpose();
    if (singles_only) return;
    if (g.diagonal_pair_dressing && p.i == p.j) {
      // Only the two-electron part of Fvv acts through the ii projector.
      // The bare virtual energies act once in the independent T1 space.
      z.fai.noalias() = z.fvv * s.row(u).transpose();
      z.fai -= p.energies.cwiseProduct(s.row(u).transpose());
    }
    z.fvv.noalias() -= s.transpose() * z.fov;
    triangle(p, p.i, p.j, z.side[0]);
    if (u != v) triangle(p, p.j, p.i, z.side[1]);
  }

  // Completes the occupied Fock matrix with the diagonal-space T1 dressing
  // and the u_lj K_li term. The latter also enters singles with opposite sign.
  double occupied(Index i, Index j) const {
    const auto& jj = g.diagonal_pair_dressing ? g.get(j, j) : g.singles(j);
    const auto fov = data[jj.id].fov.row(row(jj, i));
    double f = state.mp2.occupied_fock(i, j) + side(i, j).foo +
               (g.diagonal_pair_dressing ? fov.dot(data[jj.id].singles.row(row(jj, j)))
                                         : fov.dot(state.singles[j]));
    for (auto l : g.get(i, j).neighbors) {
      const auto* li = g.find(l, i);
      const auto* lj = g.find(l, j);
      if (!li || !lj) continue;
      const auto& o = g.overlap(*li, *lj);
      f += (o * spin(t(l, j)) * o.transpose()).cwiseProduct(integral(l, i)).sum();
    }
    return f;
  }

  // Gathers A, B and C in the singles basis. The dressed occupied matrix
  // includes both the T1 Fock term and the negative A projection correction.
  Vector singles(const Pair& ii, const Matrix& foo, const Matrix& linear) const {
    const Index i = ii.i;
    Vector r;
    if (g.diagonal_pair_dressing) {
      const auto& p = g.get(i, i);
      r = ii.energies.cwiseProduct(state.singles[i]);
      r.noalias() += g.single_overlap(p, i).transpose() * data[p.id].fai;
    } else {
      r = data[ii.id].fai;
    }
    Index col = 0;
    for (auto k : ii.neighbors) {
      const auto* ik = g.find(i, k);
      if (linear.size()) {
        const auto& t1 = state.singles[k];
        r.noalias() += linear.middleCols(col, t1.size()) * t1;
        col += t1.size();
      }
      r -= foo(k, i) * single(ii, k);
      // B needs only kl and the target single i. The A and C terms
      // require a strong ik frame as well in the energy-only model.
      Vector f = Vector::Zero(ik ? ik->energies.size() : 0);
      for (auto l : ik ? ik->neighbors : ii.neighbors) {
        if (!g.find(k, l)) continue;
        const auto& kl = g.get(k, l);
        const Matrix b = integral(k, l);
        if (ik) f.noalias() += g.overlap(*ik, kl) * (spin(b) * single(kl, l));
        const Vector h = side(k, l).b.row(row(kl, i)).transpose() + b.transpose() * single(kl, i);
        r.noalias() -= g.single_overlap(kl, i).transpose() * (spin(t(k, l)) * h);
      }
      if (ik)
        r.noalias() += g.single_overlap(*ik, i).transpose() * (side(i, k).a + spin(t(i, k)) * f);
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
      const auto* ik = g.find(i, k);
      if (!ik) continue;
      // F_kj is defined for every occupied pair. For a missing kj edge
      // it is the bare occupied Fock element. J,K require both edges.
      const auto& left = g.overlap(p, *ik);
      out.noalias() -= foo(k, j) * left * t(i, k) * left.transpose();
      if (!g.find(j, k)) continue;
      const auto& jk = g.get(j, k);
      const auto& d = side(i, k);
      const Index w = jk.energies.size();
      const auto direct = cross.middleCols(col, w);
      const auto exchange = cross.middleCols(col + w, w);
      col += 2 * w;
      const auto& right = g.overlap(*ik, jk);
      const auto& back = g.overlap(jk, p);
      const Matrix tjk = t(j, k);
      c.noalias() -= (direct + left * d.gamma * right) * tjk * back;
      out.noalias() += 0.5 * (2 * exchange - direct + left * d.delta * right) *
                       spin(tjk).transpose() * back;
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
                          const DlpnoCcsdResult& state, int workers, DlpnoCcProfile* profile) {
  const size_t count = graph.pairs.size();
  const size_t tasks = store.tasks();
  Sweep sweep{graph, state, std::vector<Dressed>(graph.frame_count())};
  Matrix foo = state.mp2.occupied_fock;
  LocalResidual result;
  result.singles.resize(foo.rows());
  result.doubles.resize(count);
  std::vector<double> unpack(profile ? workers : 0), read(profile ? workers : 0);
  parallel_queue(tasks, workers, [&](int worker, auto next) {
    std::vector<double> buffer;
    // Keep per-row updates off cache lines shared by other workers.
    double unpack_time = 0, read_time = 0;
    for (auto task = next(); task < tasks; task = next())
      sweep.dress(graph.frame(store.scheduled_pair(task)), store, buffer,
                  profile ? &unpack_time : nullptr, profile ? &read_time : nullptr);
    if (profile) {
      unpack[worker] = unpack_time;
      read[worker] = read_time;
    }
  });
  if (profile)
    for (int worker = 0; worker < workers; ++worker) {
      profile->compact_unpack_worker_seconds += unpack[worker];
      profile->compact_read_worker_seconds += read[worker];
    }
  // Each unordered pair owns both entries. Finish all of foo before R1/R2.
  parallel_dynamic(tasks, workers, [&](size_t task, int) {
    const auto id = store.scheduled_pair(task);
    if (id >= count) return;
    const auto& p = graph.pairs[id];
    foo(p.i, p.j) = sweep.occupied(p.i, p.j);
    if (p.i != p.j) foo(p.j, p.i) = sweep.occupied(p.j, p.i);
  });
  parallel_dynamic(tasks, workers, [&](size_t task, int) {
    const auto id = store.scheduled_pair(task);
    const auto& p = graph.frame(id);
    if (p.i == p.j && (graph.diagonal_pair_dressing || graph.singles(p.i).id == id))
      result.singles[p.i] = sweep.singles(graph.singles(p.i), foo, store.singles_linear(p));
    if (id < count && !p.weak) result.doubles[id] = sweep.doubles(p, foo, store.cross(p));
  });
  return result;
}

}  // namespace tscf::detail
