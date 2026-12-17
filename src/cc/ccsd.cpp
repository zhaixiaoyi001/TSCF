// Solves the closed-shell CCSD amplitude equations and drives optional triples.

#include "common/workspace.hpp"
#include "tscf/ccsd.hpp"

#include "ccsd_integrals.hpp"
#include "ccsd_triples.hpp"

#include "common/array_size.hpp"
#include "correlation/correlation_space.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/execution.hpp"

#include <cassert>  // Required by libint2/diis.h.
#include <libint2/diis.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tscf::detail {
namespace {

using Index = Eigen::Index;
using Clock = std::chrono::steady_clock;

constexpr unsigned diis_history = 6;

// Dressed Fock blocks in active occupied, virtual, and occupied-virtual order.
struct FockIntermediates {
  Matrix occupied;
  Matrix virtuals;
  Matrix mixed;
};

// Forms tau by adding the outer product of flattened singles to the doubles.
Matrix make_tau(const Matrix& t1, const Matrix& t2) {
  const Eigen::Map<const Eigen::VectorXd> singles(t1.data(), t1.size());
  Matrix tau = t2;
  tau.noalias() += singles * singles.transpose();
  return tau;
}

// Builds the F intermediates using the trial doubles as scratch. The F, L,
// and W intermediates follow Hirata et al., J. Chem. Phys. 120, 2581 (2004),
// Eqs. 35–45.
FockIntermediates build_fock_intermediates(const Matrix& fock, const Matrix& t1,
                                           const Matrix& tau, const CcsdIntegrals& g,
                                           Matrix& interaction, int threads) {
  const Index o = t1.rows(), v = t1.cols();
  FockIntermediates f{fock.topLeftCorner(o, o), fock.bottomRightCorner(v, v),
                     fock.topRightCorner(o, v)};
  f.occupied.diagonal().setZero();
  f.virtuals.diagonal().setZero();
  // Pack the spin-adapted interaction once. Both contractions now read
  // contiguous (l,d) rows, with a single owner for each output element.
  const Eigen::Map<const Eigen::VectorXd> singles(t1.data(), o * v);
  interaction.resize(o * v, o * v);
  parallel_ranges(o * v, threads, [&](Index begin, Index end, int) {
    for (Index kc = begin; kc < end; ++kc) {
      const Index k = kc / v, c = kc % v;
      for (Index l = 0; l < o; ++l)
        for (Index d = 0; d < v; ++d)
          interaction(kc, l * v + d) = 2 * g.mixed(k, o + c, l, o + d) -
                                           g.mixed(k, o + d, l, o + c);
      f.mixed(k, c) += interaction.row(kc).dot(singles);
    }
  });
  parallel_ranges(o + v, threads, [&](Index begin, Index end, int) {
    for (Index row = begin; row < end; ++row) {
      if (row < o) {
        for (Index i = 0; i < o; ++i)
          for (Index c = 0; c < v; ++c)
            f.occupied(row, i) += interaction.row(row * v + c).dot(tau.row(i * v + c));
      } else {
        const Index a = row - o;
        for (Index k = 0; k < o; ++k)
          for (Index c = 0; c < v; ++c)
            f.virtuals(a, c) -= interaction.row(k * v + c).dot(tau.row(k * v + a));
      }
    }
  });
  return f;
}

// Overwrites `next` with the singles numerator, using up to `threads` workers
// for the independent occupied-virtual sums.
void update_singles(const Matrix& fock_ov, const Matrix& t1, const Matrix& t2,
                    const Matrix& tau, const FockIntermediates& f, const CcsdIntegrals& g,
                    Matrix& next, int threads) {
  const Index o = t1.rows(), v = t1.cols();
  next = fock_ov;
  next.noalias() += t1 * f.virtuals.transpose();
  next.noalias() -= f.occupied.transpose() * t1;
  const Matrix dressed_occupied = t1 * (f.mixed - 2 * fock_ov).transpose();
  next.noalias() += dressed_occupied * t1;

  parallel_ranges(t1.size(), threads, [&](Index begin, Index end, int) {
    for (Index ia = begin; ia < end; ++ia) {
      const Index i = ia / v, a = ia % v;
      double value = 0.0;
      for (Index k = 0; k < o; ++k) {
        for (Index c = 0; c < v; ++c) {
          value += f.mixed(k, c) * (2 * t2(k * v + c, i * v + a) - t2(i * v + c, k * v + a));
          value += t1(k, c) * (2 * g.mixed(k, o + c, o + a, i) - g.mixed(k, i, o + a, o + c));
          for (Index d = 0; d < v; ++d)
            value += (2 * g.ovvv(k, d, a, c) - g.ovvv(k, c, a, d)) *
                      tau(i * v + c, k * v + d);
          for (Index l = 0; l < o; ++l)
            value += (g.mixed(k, o + c, l, i) - 2 * g.mixed(l, o + c, k, i)) *
                      tau(k * v + a, l * v + c);
        }
      }
      next(i, a) += value;
    }
  });
}

// Initializes `sym` with the L-intermediate and singles contributions to one
// ordering of the doubles numerator. Workers own disjoint output blocks or
// rows. The caller adds the exchanged ordering.
void add_fock_and_singles_terms(const Matrix& fock_ov, const Matrix& t1, const Matrix& t2,
                                const FockIntermediates& f, const CcsdIntegrals& g,
                                Matrix& sym, int threads) {
  const Index o = t1.rows(), v = t1.cols();
  Matrix l_oo = f.occupied;
  l_oo.noalias() += fock_ov * t1.transpose();
  parallel_ranges(o, threads, [&](Index begin, Index end, int) {
    for (Index k = begin; k < end; ++k)
      for (Index i = 0; i < o; ++i)
        for (Index l = 0; l < o; ++l)
          for (Index c = 0; c < v; ++c)
            l_oo(k, i) += (2 * g.mixed(l, o + c, k, i) - g.mixed(k, o + c, l, i)) * t1(l, c);
  });
  Matrix l_vv = f.virtuals;
  l_vv.noalias() -= t1.transpose() * fock_ov;
  parallel_ranges(v, threads, [&](Index begin, Index end, int) {
    for (Index a = begin; a < end; ++a)
      for (Index c = 0; c < v; ++c)
        for (Index k = 0; k < o; ++k)
          for (Index d = 0; d < v; ++d)
            l_vv(a, c) += (2 * g.ovvv(k, d, a, c) - g.ovvv(k, c, a, d)) * t1(k, d);
  });

  parallel_ranges(o * o, threads, [&](Index begin, Index end, int) {
    for (Index ij = begin; ij < end; ++ij) {
      const Index i = ij / o, j = ij % o;
      auto block = sym.block(i * v, j * v, v, v);
      block.noalias() = l_vv * t2.block(i * v, j * v, v, v);
      for (Index k = 0; k < o; ++k) block -= l_oo(k, i) * t2.block(k * v, j * v, v, v);
    }
  });

  parallel_ranges(t1.size(), threads, [&](Index begin, Index end, int) {
    Matrix one_occupied(v, v), three_occupied(o, o), singles(o, v);
    for (Index ia = begin; ia < end; ++ia) {
      const Index i = ia / v, a = ia % v;
      for (Index b = 0; b < v; ++b) {
        for (Index c = 0; c < v; ++c) {
          double value = g.ovvv(i, a, b, c);
          for (Index k = 0; k < o; ++k) value -= g.mixed(k, i, o + b, o + c) * t1(k, a);
          one_occupied(b, c) = value;
        }
      }
      for (Index j = 0; j < o; ++j) {
        for (Index k = 0; k < o; ++k) {
          double value = g.mixed(i, o + a, j, k);
          for (Index c = 0; c < v; ++c) value += g.mixed(k, o + c, o + a, i) * t1(j, c);
          three_occupied(j, k) = value;
        }
      }
      singles.noalias() = t1 * one_occupied.transpose();
      singles.noalias() -= three_occupied * t1;
      sym.row(ia) += Eigen::Map<const Eigen::RowVectorXd>(singles.data(), t1.size());
    }
  });
}

// Accumulates direct and exchange particle-hole contractions into `sym` in
// occupied-virtual pair order. Fills intermediate rows in parallel before
// multiplying the complete matrices.
void add_particle_hole_terms(const Matrix& t1, const Matrix& t2, const CcsdIntegrals& g,
                             Matrix& sym, int threads) {
  const Index o = t1.rows(), v = t1.cols(), ov = t1.size();
  Matrix voov(ov, ov), vovo(ov, ov), exchanged_t2(ov, ov);
  {
    Matrix direct(ov, ov), exchange(ov, ov), exchange_dressed(ov, ov);
    parallel_ranges(ov, threads, [&](Index begin, Index end, int) {
      for (Index ia = begin; ia < end; ++ia) {
        const Index i = ia / v, a = ia % v;
        for (Index k = 0; k < o; ++k) {
          for (Index c = 0; c < v; ++c) {
            const auto kc = k * v + c;
            double wvoov = g.mixed(k, o + c, o + a, i);
            double wvovo = g.mixed(k, i, o + a, o + c);
            for (Index d = 0; d < v; ++d) {
              wvoov += g.ovvv(k, c, a, d) * t1(i, d);
              wvovo += g.ovvv(k, d, a, c) * t1(i, d);
            }
            for (Index l = 0; l < o; ++l) {
              wvoov -= g.mixed(k, o + c, l, i) * t1(l, a);
              wvovo -= g.mixed(l, o + c, k, i) * t1(l, a);
            }
            voov(ia, kc) = wvoov;
            vovo(ia, kc) = wvovo;
            direct(ia, kc) = g.mixed(i, o + a, k, o + c);
            exchange(ia, kc) = g.mixed(i, o + c, k, o + a);
            exchanged_t2(ia, kc) = t2(i * v + c, k * v + a);
            exchange_dressed(ia, kc) = .5 * exchanged_t2(ia, kc) + t1(i, c) * t1(k, a);
          }
        }
      }
    });
    Matrix coupled = t2 - exchange_dressed;
    voov.noalias() += coupled * direct.transpose();
    voov.noalias() -= .5 * t2 * exchange.transpose();
    vovo.noalias() -= exchange_dressed * exchange.transpose();
  }

  sym.noalias() += 2 * voov * t2;
  sym.noalias() -= vovo * t2;
  sym.noalias() -= voov * exchanged_t2;
  const Matrix crossed = vovo * exchanged_t2;
  for (Index i = 0; i < o; ++i)
    for (Index j = 0; j < o; ++j)
      sym.block(i * v, j * v, v, v) -= crossed.block(i * v, j * v, v, v).transpose();
}

// Adds the packed virtual-integral contraction to `particles`. Each worker
// owns whole virtual column groups. The caller reads one block at a time and
// keeps it valid until all workers have finished using it.
void add_virtual_ladder(const Matrix& tau_ij, Index v, CcsdIntegrals& g,
                        Matrix& particles, int threads) {
  const auto workers = static_cast<int>(std::min<Index>(threads, v));
  std::vector<Matrix> virtual_rows(workers);
  std::vector<double> buffer(g.virtual_read_buffer_size());
  Index first_a = 0;
  for (const auto& block : g.virtual_blocks()) {
    const double* packed = g.read_virtual_block(block, buffer.data());
    while (triangular_size(first_a + 1) <= block.begin) ++first_a;
    const Index first_c = block.begin - triangular_size(first_a);

    auto contract = [&](int id, int team) {
      auto& virtual_row = virtual_rows[id];
      virtual_row.resize(v, v);
      const double* values = packed;
      Index a = first_a, c = first_c;
      for (auto p = block.begin; p < block.end; ++p) {
        const bool own_a = team == 1 || a % team == id;
        const bool own_c = a != c && (team == 1 || c % team == id);
        // A pair can update two column groups. Decode it on both owners if
        // needed so that every output group keeps the original summation order.
        if (own_a || own_c) {
          auto square = virtual_row.topLeftCorner(a + 1, a + 1);
          square.setZero();
          // Use the lower triangle of the unordered-pair matrix. The missing
          // pair exchange is restored by the coupled (i,a) <-> (j,b) permutation.
          const double* input = values;
          for (Index b = 0; b <= a; ++b) {
            const Index last = b == a ? c : b;
            for (Index d = 0; d <= last; ++d) {
              const double value = *input++;
              square(b, d) = square(d, b) = b == a && d == c ? .5 * value : value;
            }
          }
          if (own_a)
            particles.middleCols(a * v, a + 1).noalias() +=
                tau_ij.middleCols(c * v, a + 1) * square;
          if (own_c)
            particles.middleCols(c * v, a + 1).noalias() +=
                tau_ij.middleCols(a * v, a + 1) * square;
        }
        values += p + 1;
        if (++c > a) {
          ++a;
          c = 0;
        }
      }
    };
    // Small blocks can use Eigen's top-level matrix products without paying
    // for a separate OpenMP team on every read.
    if (workers > 1 && block.end - block.begin >= 2 * static_cast<std::size_t>(workers)) {
      parallel_do(workers, contract);
    } else {
      contract(0, 1);
    }
  }
}

// Adds hole-hole and particle-particle ladder terms to the doubles numerator.
// Reads virtual integrals one packed block at a time.
void add_pair_ladders(const Matrix& t1, const Matrix& tau, CcsdIntegrals& g,
                      Matrix& next, int threads) {
  const Index o = t1.rows(), v = t1.cols();
  // Group occupied and virtual indices separately for the ladder contractions.
  Matrix tau_ij(o * o, v * v);
  {
    Matrix w_oooo(o * o, o * o), ovov(o * o, v * v);
    // One occupied pair owns two packed rows and one column of W.
    parallel_ranges(o * o, threads, [&](Index begin, Index end, int) {
      for (Index kl = begin; kl < end; ++kl) {
        const Index k = kl / o, l = kl % o;
        for (Index c = 0; c < v; ++c) {
          tau_ij.block(kl, c * v, 1, v) = tau.block(k * v + c, l * v, 1, v);
          for (Index d = 0; d < v; ++d)
            ovov(kl, c * v + d) = g.mixed(k, o + c, l, o + d);
        }
        for (Index i = 0; i < o; ++i) {
          for (Index j = 0; j < o; ++j) {
            double value = g.mixed(k, i, l, j);
            for (Index c = 0; c < v; ++c)
              value += g.mixed(l, o + c, k, i) * t1(j, c) + g.mixed(k, o + c, l, j) * t1(i, c);
            w_oooo(i * o + j, kl) = value;
          }
        }
      }
    });
    w_oooo.noalias() += tau_ij * ovov.transpose();
    const Matrix holes = w_oooo * tau_ij;
    for (Index i = 0; i < o; ++i)
      for (Index j = 0; j < o; ++j)
        for (Index a = 0; a < v; ++a)
          next.block(i * v + a, j * v, 1, v) += holes.block(i * o + j, a * v, 1, v);
  }

  Matrix particles = Matrix::Zero(o * o, v * v);
  add_virtual_ladder(tau_ij, v, g, particles, threads);

  // The two T1 corrections to the particle ladder are a coupled permutation.
  Matrix ovvv(v * v, o), contracted(o * o, o);
  for (Index a = 0; a < v; ++a) {
    for (Index c = 0; c < v; ++c)
      for (Index d = 0; d < v; ++d)
        for (Index k = 0; k < o; ++k)
          ovvv(c * v + d, k) = g.ovvv(k, d, a, c);
    contracted.noalias() = tau_ij * ovvv;
    particles.middleCols(a * v, v).noalias() -= contracted * t1;
  }
  for (Index i = 0; i < o; ++i)
    for (Index j = 0; j < o; ++j)
      for (Index a = 0; a < v; ++a)
        for (Index b = 0; b < v; ++b)
          next(i * v + a, j * v + b) +=
              particles(i * o + j, a * v + b) + particles(j * o + i, b * v + a);
}

// Contracts the current amplitudes with the active Fock and MO integrals to
// obtain the closed-shell correlation energy in hartree.
double correlation_energy(const Matrix& fock, const Matrix& t1, const Matrix& t2,
                           const CcsdIntegrals& g) {
  const Index o = t1.rows(), v = t1.cols();
  double energy = 2 * fock.topRightCorner(o, v).cwiseProduct(t1).sum();
  for (Index i = 0; i < o; ++i)
    for (Index j = 0; j < o; ++j)
      for (Index a = 0; a < v; ++a)
        for (Index b = 0; b < v; ++b)
          energy += (2 * g.mixed(i, o + a, j, o + b) - g.mixed(i, o + b, j, o + a)) *
                    (t2(i * v + a, j * v + b) + t1(i, a) * t1(j, b));
  return energy;
}

// Returns each occupied minus virtual Fock diagonal element in (i,a) order.
Matrix denominators(const Matrix& fock, Index occupied, Index virtuals) {
  Matrix result(occupied, virtuals);
  for (Index i = 0; i < occupied; ++i)
    for (Index a = 0; a < virtuals; ++a)
      result(i, a) = fock(i, i) - fock(occupied + a, occupied + a);
  return result;
}

// Initializes the result amplitudes from the OV Fock block and first-order
// doubles using the active orbital denominators.
void initialize_amplitudes(const Matrix& fock, const CcsdIntegrals& g, CcsdResult& result) {
  const auto o = result.occupied, v = result.virtuals;
  const Matrix gaps = denominators(fock, o, v);
  result.t1 = fock.topRightCorner(o, v).cwiseQuotient(gaps);
  result.t2.resize(result.t1.size(), result.t1.size());
  for (Index i = 0; i < o; ++i)
    for (Index j = 0; j < o; ++j)
      for (Index a = 0; a < v; ++a)
        for (Index b = 0; b < v; ++b)
          result.t2(i * v + a, j * v + b) = g.mixed(i, o + a, j, o + b) /
                                               (gaps(i, a) + gaps(j, b));
}

// Flattens singles followed by the lower triangle of doubles for DIIS.
Eigen::VectorXd pack_amplitudes(const Matrix& t1, const Matrix& t2) {
  const auto ov = t1.size();
  Eigen::VectorXd packed(ov + triangular_size(ov));
  packed.head(ov) = Eigen::Map<const Eigen::VectorXd>(t1.data(), ov);
  Index offset = ov;
  for (Index i = 0; i < ov; ++i) {
    packed.segment(offset, i + 1) = t2.row(i).head(i + 1).transpose();
    offset += i + 1;
  }
  return packed;
}

// Overwrites the pre-sized amplitude matrices and restores
// doubles pair symmetry.
void unpack_amplitudes(const Eigen::VectorXd& packed, Matrix& t1, Matrix& t2) {
  const auto ov = t1.size();
  Eigen::Map<Eigen::VectorXd>(t1.data(), ov) = packed.head(ov);
  Index offset = ov;
  for (Index i = 0; i < ov; ++i) {
    t2.row(i).head(i + 1) = packed.segment(offset, i + 1).transpose();
    t2.col(i).head(i) = packed.segment(offset, i);
    offset += i + 1;
  }
}

// Estimates the serial iteration workspace (including DIIS) and the extra
// scratch needed by each worker. Small active spaces use the serial loops.
CcsdIterationWorkspace iteration_workspace(std::size_t o, std::size_t v, int threads) {
  const auto ov = checked_product(o, v);
  const auto ov_square = checked_product(ov, ov);
  const auto oo = checked_product(o, o);
  const auto vv = checked_product(v, v);
  const auto packed = checked_sum(ov, triangular_size(ov));
  // Current/trial amplitudes and the largest simultaneous tensor intermediates.
  const auto doubles = checked_product(11, ov_square);
  const auto intermediates = checked_sum(checked_product(oo, oo),
      checked_sum(checked_product(ov, checked_sum(o, v)),
                  checked_product(8, checked_sum(oo, checked_sum(ov, vv)))));
  const auto diis_vectors = checked_product(2 * diis_history + 3, packed);
  const auto serial = array_bytes<double>(checked_sum(checked_sum(doubles, intermediates),
                                                       diis_vectors));
  const auto workers = ov >= 128 ? static_cast<int>(std::min<std::size_t>(ov, threads)) : 1;
  // The singles intermediates use three private matrices. Reserve room for
  // packing both operands of a worker's largest matrix product as well.
  const auto matrices = checked_sum(vv, checked_sum(oo, ov));
  const auto worker = checked_sum(array_bytes<double>(checked_product(3, matrices)),
                                  sizeof(Matrix) + sizeof(std::exception_ptr));
  return {serial, worker, workers};
}

}  // namespace

void ccsd_update_amplitudes(const Matrix& fock, const Matrix& t1, const Matrix& t2,
                            CcsdIntegrals& g, Matrix& next_t1, Matrix& next_t2,
                            int threads) {
  const Index o = t1.rows(), v = t1.cols(), ov = t1.size();
  const Matrix tau = make_tau(t1, t2);
  const auto f = build_fock_intermediates(fock, t1, tau, g, next_t2, threads);
  const Matrix fock_ov = fock.topRightCorner(o, v);
  update_singles(fock_ov, t1, t2, tau, f, g, next_t1, threads);

  parallel_ranges(ov, threads, [&](Index begin, Index end, int) {
    for (Index ia = begin; ia < end; ++ia)
      for (Index j = 0; j < o; ++j)
        for (Index b = 0; b < v; ++b)
          next_t2(ia, j * v + b) = g.mixed(ia / v, o + ia % v, j, o + b);
  });
  {
    Matrix sym(ov, ov);
    add_fock_and_singles_terms(fock_ov, t1, t2, f, g, sym, threads);
    add_particle_hole_terms(t1, t2, g, sym, threads);
    next_t2 += sym + sym.transpose();
  }
  add_pair_ladders(t1, tau, g, next_t2, threads);

  const Matrix gaps = denominators(fock, o, v);
  next_t1.array() /= gaps.array();
  // Cyclic rows balance the triangle. Each task owns both orientations.
  parallel_do(threads, [&](int id, int team) {
    for (Index ia = id; ia < ov; ia += team) {
      for (Index jb = 0; jb <= ia; ++jb) {
        const double value = (.5 * next_t2(ia, jb) + .5 * next_t2(jb, ia)) /
                             (gaps.data()[ia] + gaps.data()[jb]);
        next_t2(ia, jb) = next_t2(jb, ia) = value;
      }
    }
  });
}

namespace {

// Initializes and iterates the amplitudes in `result`, recording the current
// energy and convergence status before extrapolating the next trial. Uses
// the team reserved before selecting the integral storage layout.
void iterate_ccsd(const Matrix& fock, CcsdIntegrals& g, CcsdResult& result,
                   const CcsdOptions& options, const ProgressCallback& progress, int threads) {
  initialize_amplitudes(fock, g, result);
  std::optional<libint2::DIIS<Eigen::VectorXd>> diis(std::in_place, 1, diis_history);
  auto packed = pack_amplitudes(result.t1, result.t2);
  double previous_energy = correlation_energy(fock, result.t1, result.t2, g);
  Matrix next_t1, next_t2;
  while (result.iterations < options.max_iterations) {
    const auto start = Clock::now();
    const auto io_before = g.virtual_io();
    ++result.iterations;
    ccsd_update_amplitudes(fock, result.t1, result.t2, g, next_t1, next_t2, threads);
    result.energy = correlation_energy(fock, result.t1, result.t2, g);
    const double energy_change = std::abs(result.energy - previous_energy);
    auto trial = pack_amplitudes(next_t1, next_t2);
    Eigen::VectorXd residual = trial - packed;
    const double norm = residual.stableNorm();
    if (!std::isfinite(result.energy) || !std::isfinite(energy_change) || !std::isfinite(norm))
      throw std::runtime_error("CCSD produced a non-finite energy or amplitude residual");
    // Time the whole iteration, including any DIIS update to the next trial.
    const auto complete = [&] {
      if (!progress) return;
      const auto io_after = g.virtual_io();
      progress(CcsdIteration{result.iterations, result.energy, energy_change, norm,
          io_after.bytes_read - io_before.bytes_read, io_after.seconds - io_before.seconds,
          std::chrono::duration<double>(Clock::now() - start).count()});
    };
    if (energy_change <= options.energy_convergence && norm <= options.amplitude_convergence) {
      result.converged = true;
      complete();
      break;
    }
    if (result.iterations == options.max_iterations) {
      complete();
      break;
    }
    previous_energy = result.energy;

    try {
      diis->extrapolate(trial, residual);
    } catch (const std::domain_error&) {
      trial.setConstant(std::numeric_limits<double>::quiet_NaN());
    }
    // If extrapolation fails, discard the history and advance with
    // the raw update.
    if (!trial.allFinite()) {
      diis.emplace(1, diis_history);
      trial = pack_amplitudes(next_t1, next_t2);
    }
    packed.swap(trial);
    unpack_amplitudes(packed, result.t1, result.t2);
    complete();
  }
}

struct CoupledClusterResult {
  CcsdResult ccsd;
  std::optional<double> triples_energy;
};

// Validates the reference, prepares the active Fock and integral blocks, and
// runs CCSD and any requested triples correction with the given storage limits.
CoupledClusterResult run_coupled_cluster(const AoIntegrals& integrals, const RhfResult& reference,
                                         const CcsdOptions& options, const ProgressCallback& progress,
                                         CcsdStorageLimits limits, bool with_triples) {
  if (!reference.converged)
    throw std::invalid_argument("CCSD requires a converged RHF reference");
  if (options.max_iterations < 1 || !std::isfinite(options.energy_convergence) ||
      !std::isfinite(options.amplitude_convergence) ||
      options.energy_convergence <= 0 || options.amplitude_convergence <= 0)
    throw std::invalid_argument("CCSD requires positive iteration and convergence limits");
  const auto n_mo = reference.coefficients.cols();
  if (integrals.molecule().multiplicity != 1 || integrals.electron_count() % 2 != 0 ||
      reference.coefficients.rows() != integrals.overlap().rows() ||
      reference.orbital_energies.size() != n_mo ||
      reference.occupied != integrals.electron_count() / 2 || reference.occupied > n_mo ||
      !reference.coefficients.allFinite() || !reference.orbital_energies.allFinite() ||
      !std::isfinite(reference.energy))
    throw std::invalid_argument("CCSD reference does not match the AO basis and electron count");

  CoupledClusterResult job;
  auto& result = job.ccsd;
  if (options.frozen_core)
    result.frozen = count_frozen_core_orbitals(integrals);
  if (result.frozen > reference.occupied)
    throw std::invalid_argument("Frozen core count exceeds the number of occupied orbitals");
  result.occupied = reference.occupied - result.frozen;
  result.virtuals = n_mo - reference.occupied;
  const auto retained = progress ? rhf_reference_bytes(integrals, reference) : 0;
  if (result.occupied == 0 || result.virtuals == 0) {
    if (progress) progress(MemoryEstimate{MemoryStage::ccsd, retained, 0});
    result.converged = true;
    if (with_triples) job.triples_energy = 0.0;
    return job;
  }

  const ScopedThreads scope(integrals.threads());
  const int triples_threads = with_triples && result.occupied >= 2 && result.virtuals >= 2
      ? std::min<Index>(integrals.threads(), result.virtuals - 1) : 0;
  const auto iteration = iteration_workspace(result.occupied, result.virtuals, omp_get_max_threads());
  const auto triples_workspace = triples_threads
      ? triples_workspace_bytes(result.occupied, result.virtuals, triples_threads) : 0;
  const std::size_t n_ao = integrals.overlap().rows();
  const std::size_t n_active = n_mo - result.frozen;
  const auto ao_square = checked_product(n_ao, n_ao);
  const auto active_coefficients = checked_product(n_ao, n_active);
  const auto fock_workspace = checked_product(sizeof(double), std::max(
      checked_sum(active_coefficients, checked_product(ao_square, integrals.threads() + 3)),
      checked_sum(checked_sum(checked_product(2, ao_square), checked_product(2, active_coefficients)),
                  checked_product(n_active, n_active))));
  const bool fitted = reference.integral_mode != ScfIntegralMode::four_center;
  const auto orbital_workspace = fitted
      ? checked_sum(matrix_bytes(n_ao, n_active), matrix_bytes(n_active, n_active))
      : triples_threads ? std::max(fock_workspace, semicanonical_workspace_bytes(n_ao, n_active))
                        : fock_workspace;
  const auto minimum_workspace = std::max({checked_sum(iteration.serial_bytes,
      checked_product(iteration.max_workers - 1, iteration.extra_worker_bytes)),
      triples_workspace, orbital_workspace});
  if (minimum_workspace > options.memory_bytes)
    insufficient_memory(with_triples ? "CCSD(T)" : "CCSD", integrals.threads(), options.memory_bytes,
                        minimum_workspace, "memory", "Fock and amplitude workspace");
  auto storage = plan_ccsd_integrals(integrals, n_active, result.occupied, options.memory_bytes,
                                    iteration, triples_workspace, limits, bool(progress));
  if (progress) progress(MemoryEstimate{MemoryStage::ccsd, retained, std::max(
      checked_sum(orbital_workspace, storage.metadata_bytes()), storage.peak_workspace_bytes),
      storage.peak_disk_bytes});

  const auto order = correlation_order(integrals, reference, result.frozen, progress);
  const auto active = order.tail(n_active);
  Matrix coefficients = reference.coefficients(Eigen::placeholders::all, active);
  Matrix fock;
  if (fitted) {
    // A four-center rebuild would change the fitted reference Hamiltonian.
    fock = reference.orbital_energies(active).asDiagonal();
  } else {
    const auto occupied = reference.coefficients.leftCols(reference.occupied);
    const Matrix density = occupied * occupied.transpose();
    Matrix fock_ao = integrals.rhf_fock_contribution(density);
    fock_ao += integrals.core_hamiltonian();
    const Matrix transformed = fock_ao * coefficients;
    fock.noalias() = coefficients.transpose() * transformed;
  }
  // Rotate before transforming integrals so the converged amplitudes
  // and (T) denominators use the same orbital basis.
  if (!fitted && triples_threads && fock.allFinite())
    semicanonicalize(coefficients, fock, result.occupied);
  if (!fock.allFinite() || fock.diagonal().tail(result.virtuals).minCoeff() -
                           fock.diagonal().head(result.occupied).maxCoeff() <= 1e-12)
    throw std::runtime_error("CCSD requires a finite Fock matrix and positive occupied–virtual gap");

  const auto iteration_workers = storage.iteration_workers;
  auto g = make_ccsd_integrals(integrals, coefficients, result.occupied, options,
                               std::move(storage), progress);
  const auto iteration_start = progress ? Clock::now() : Clock::time_point{};
  iterate_ccsd(fock, g, result, options, progress, iteration_workers);
  if (progress) progress(CcsdIterationsTiming{
      std::chrono::duration<double>(Clock::now() - iteration_start).count()});
  if (with_triples && result.converged) {
    job.triples_energy = 0.0;
    if (triples_threads) {
      g.release_virtual_storage();
      job.triples_energy = ccsd_triples_energy(fock, result.t1, result.t2, g, triples_threads,
          progress, progress ? checked_sum(retained, array_bytes<double>(coefficients.size())) : 0);
    }
  }
  return job;
}

}  // namespace

CcsdResult run_ccsd_with_storage(const AoIntegrals& integrals, const RhfResult& reference,
                                 const CcsdOptions& options, const ProgressCallback& progress,
                                 CcsdStorageLimits limits) {
  const auto start = progress ? Clock::now() : Clock::time_point{};
  auto result = run_coupled_cluster(integrals, reference, options, progress, limits, false).ccsd;
  if (progress && result.iterations > 0) progress(CcsdTiming{
      false, std::chrono::duration<double>(Clock::now() - start).count()});
  return result;
}

CcsdTResult run_ccsd_t_with_storage(const AoIntegrals& integrals, const RhfResult& reference,
                                    const CcsdOptions& options, const ProgressCallback& progress,
                                    CcsdStorageLimits limits) {
  const auto start = progress ? Clock::now() : Clock::time_point{};
  CcsdTResult result;
  {
    const auto job = run_coupled_cluster(integrals, reference, options, progress, limits, true);
    const auto& cc = job.ccsd;
    result = {cc.energy, job.triples_energy, cc.frozen, cc.occupied, cc.virtuals, cc.iterations};
  }
  if (progress && result.iterations > 0) progress(CcsdTiming{
      true, std::chrono::duration<double>(Clock::now() - start).count()});
  return result;
}

}  // namespace tscf::detail

namespace tscf {

CcsdResult run_ccsd(const AoIntegrals& integrals, const RhfResult& reference,
                    const CcsdOptions& options, const ProgressCallback& progress) {
  return detail::run_ccsd_with_storage(integrals, reference, options, progress, {});
}

CcsdTResult run_ccsd_t(const AoIntegrals& integrals, const RhfResult& reference,
                       const CcsdOptions& options, const ProgressCallback& progress) {
  return detail::run_ccsd_t_with_storage(integrals, reference, options, progress, {});
}

}  // namespace tscf
