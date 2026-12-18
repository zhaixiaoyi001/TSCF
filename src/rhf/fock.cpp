// Builds RHF Coulomb and exchange matrices from packed three-center rows.
// RI-J stores raw integrals. RI-JK stores metric-orthonormalized factors.
#include "common/workspace.hpp"
#include "fock.hpp"
#include "common/array_size.hpp"
#include "integrals/ri_integrals.hpp"
#include "runtime/execution.hpp"

namespace tscf::detail {
namespace {

// Reserves the metric, solver, contraction workspaces and disk metadata.
// Generation and iteration reuse the remaining budget at different times.
ScfFitPlan plan_cache(size_t budget, size_t fixed, size_t n, size_t aux, size_t rows,
                      size_t pairs, int threads, bool jk, size_t response_bytes,
                      bool& cache_response, size_t& peak) {
  // Each worker reduces J in packed order and holds its own exchange
  // accumulator. JK also needs an expanded factor and a half transform.
  const auto row = array_bytes<double>(pairs);
  const auto column = array_bytes<double>(jk ? checked_sum(aux, rows) : aux);
  const auto cache = matrix_bytes(rows, pairs);
  const auto per_worker = checked_sum(row, checked_product(jk ? 4 : 1, matrix_bytes(n, n)));
  const auto metadata = array_bytes<ScratchBlock>(rows);
  const auto minimum = checked_sum(metadata, std::max(row, column));
  // Reserve the whole team before choosing RAM or scratch.
  const int workers = threads;
  const auto team = checked_sum(fixed, checked_product(workers, per_worker));
  const auto ram = checked_sum(cache, column);
  const bool disk = checked_sum(team, ram) > budget;
  const auto required = checked_sum(team, disk ? minimum : ram);
  if (required > budget)
    insufficient_memory("SCF RI", threads, budget, required, disk ? "disk" : "memory",
                        "J/K accumulators and cache panel");
  const auto reserved = checked_sum(team, disk ? metadata : cache);
  const auto remaining = budget - reserved;
  // Cap the short-lived transformation panel even for an unlimited budget.
  const auto width = std::min({pairs, remaining / column,
                               std::max<size_t>(1, scratch_io_block_bytes / column)});
  const auto count = disk ? std::min({rows, remaining / row,
      std::max<size_t>(1, scratch_io_block_bytes / row)}) : rows;
  // Generation panels are gone when Davidson starts. A disk-backed
  // build still needs its read buffer alongside any occupied transforms.
  const auto read_buffer = disk ? checked_product(count, row) : 0;
  cache_response = response_bytes && response_bytes <= remaining - read_buffer;
  const auto iteration = read_buffer + (cache_response ? response_bytes : 0);
  peak = std::max(peak, checked_sum(reserved, std::max(checked_product(width, column), iteration)));
  return {disk, workers, cache, width, count, 0};
}

// Expands a symmetric lower triangle without applying density weights.
void unpack(const double* packed, Matrix& result) {
  const auto n = result.rows();
  for (Eigen::Index i = 0; i < n; ++i)
    for (Eigen::Index j = 0; j <= i; ++j)
      result(i, j) = result(j, i) = *packed++;
}

}  // namespace

RhfFock::RhfFock(const AoIntegrals& ao, const RhfOptions& options, size_t base,
                 const ProgressCallback& progress) : ao_(ao), mode_(options.integrals.mode) {
  const auto start = omp_get_wtime();
  const auto names = resolve_scf_auxiliary_basis(ao.molecule(), options.integrals);
  if (progress) progress(mode_);
  if (mode_ == ScfIntegralMode::four_center) return;

  fit_ = std::make_unique<RiIntegrals>(ao, names, options.integrals.metric_cutoff, progress);
  const size_t n = ao.overlap().rows(), aux = fit_->dimension();
  pairs_ = triangular_size(n);
  const bool jk = mode_ == ScfIntegralMode::ri_jk;
  const auto common = checked_sum(base, fit_->shell_bytes());
  size_t peak = checked_sum(common, checked_product(5, matrix_bytes(aux, aux)));
  if (peak > options.memory_bytes)
    insufficient_memory("SCF RI", ao.threads(), options.memory_bytes, peak, "memory", "Coulomb metric");
  const auto info = fit_->factor(ao.threads(), progress);
  rows_ = jk ? info.rank : aux;
  const auto contractions = checked_sum(array_bytes<double>(checked_product(3, aux)),
                                   checked_product(4, matrix_bytes(n, n)));
  const auto fixed = checked_sum(common, checked_sum(matrix_bytes(info.rank, aux), contractions));
  const auto response_bytes = jk && options.optimizer != ScfOptimizer::diis
      ? matrix_bytes(checked_product(checked_sum(rows_, 1), n), ao.electron_count() / 2) : 0;
  plan_ = plan_cache(options.memory_bytes, fixed, n, aux, rows_, pairs_, ao.threads(), jk,
                     response_bytes, cache_response_, peak);
  if (progress) progress(MemoryEstimate{MemoryStage::rhf, ao.retained_memory_bytes(), peak,
                                        plan_.disk ? plan_.cache_bytes : 0});

  if (plan_.disk) {
    directory_ = std::make_unique<ScratchDirectory>(options.scratch_directory, plan_.cache_bytes);
    files_ = std::make_unique<ScratchVolumes>(*directory_, "scf");
    ScratchLayout layout(scratch_volume_bytes);
    blocks_.reserve(1 + (rows_ - 1) / plan_.factor_rows);
    for (size_t r = 0; r < rows_; r += plan_.factor_rows)
      blocks_.push_back(layout.append(matrix_bytes(std::min(rows_ - r, plan_.factor_rows), pairs_)));
  } else {
    cache_.resize(rows_, pairs_);
  }
  const ScopedThreads scope(plan_.workers);
  for (size_t first = 0; first < pairs_; first += plan_.pair_columns) {
    const auto width = std::min(plan_.pair_columns, pairs_ - first);
    Matrix panel = fit_->packed(first, width, plan_.workers);
    if (jk) panel = (fit_->inverse_root() * panel).eval();
    if (!panel.allFinite()) throw std::runtime_error("Nonfinite SCF RI factors");
    if (!files_) {
      cache_.middleCols(first, width) = panel;
    } else {
      // Write each column panel directly into its final row-major location.
      for (size_t r = 0; r < rows_; ++r) {
        const auto block = blocks_[r / plan_.factor_rows];
        const auto offset = (r % plan_.factor_rows) * pairs_ + first;
        files_->write(block, array_bytes<double>(offset), panel.row(r).data(), width);
      }
    }
  }
  if (jk) fit_.reset();
  work_.resize(plan_.workers);
  plan_.setup_seconds = omp_get_wtime() - start;
  if (progress) progress(plan_);
}

RhfFock::~RhfFock() = default;

template<class Work>
void RhfFock::visit(Work work) {
  if (!files_) {
    work(0, cache_);
    return;
  }
  if (!cache_.size()) cache_.resize(plan_.factor_rows, pairs_);
  size_t first = 0;
  for (const auto& block : blocks_) {
    files_->read(block, cache_.data());
    const auto count = std::min(plan_.factor_rows, rows_ - first);
    work(first, cache_.topRows(count));
    first += count;
  }
}

std::pair<Matrix, Matrix> RhfFock::fitted_terms(const Matrix& d, const Matrix& occ, double precision,
                                                const ProgressCallback& progress,
                                                const Matrix* tangent) {
  const auto n = ao_.overlap().rows();
  if ((tangent && (tangent->rows() != n || tangent->cols() != occ.cols())) ||
      mode_ == ScfIntegralMode::four_center || d.rows() != n || d.cols() != n || !d.allFinite() ||
      (occ.size() && (occ.rows() != n || occ.cols() > n || !occ.allFinite())))
    throw std::invalid_argument("Invalid fitted RHF density or orbitals");
  const bool cache = tangent && cache_response_ && occ.cols() == ao_.electron_count() / 2;
  const bool reuse = cache && response_frame_.cols() == occ.cols() && response_frame_ == occ;
  if (cache && !reuse) {
    // Commit the key only after all parallel work and scratch reads succeed.
    response_frame_.resize(0, 0);
    half_transforms_.resize(rows_ * n, occ.cols());
  }
  const ScopedThreads scope(plan_.workers);
  const bool jk = mode_ == ScfIntegralMode::ri_jk;
  Eigen::VectorXd packed(pairs_);
  size_t col = 0;
  for (Eigen::Index i = 0; i < n; ++i)
    for (Eigen::Index j = 0; j <= i; ++j)
      packed[col++] = i == j ? d(i, i) : d(i, j) + d(j, i);

  Eigen::VectorXd charges(rows_);
  if (!jk) {
    // Raw rows require two passes since the inverse metric couples all rows.
    visit([&](size_t first, const auto& block) {
      parallel_ranges(block.rows(), plan_.workers, [&](auto begin, auto end, int) {
        charges.segment(first + begin, end - begin).noalias() =
            block.middleRows(begin, end - begin) * packed;
      });
    });
    const auto& w = fit_->inverse_root();
    const Eigen::VectorXd projected = w * charges;
    charges.noalias() = w.transpose() * projected;
  }
  for (auto& w : work_) {
    w.coulomb.setZero(pairs_);
    if (jk) {
      w.exchange.setZero(n, n);
      w.factor.resize(n, n);
    }
  }
  visit([&](size_t first, const auto& block) {
    parallel_ranges(block.rows(), plan_.workers, [&](auto begin, auto end, int worker) {
      auto& w = work_[worker];
      const auto panel = block.middleRows(begin, end - begin);
      auto q = charges.segment(first + begin, end - begin);
      if (jk) q.noalias() = panel * packed;
      w.coulomb.noalias() += panel.transpose() * q;
      if (!jk) return;
      for (auto r = begin; r < end; ++r) {
        unpack(block.row(r).data(), w.factor);
        if (occ.size()) {
          if (!reuse) w.transformed.noalias() = w.factor * occ;
          if (tangent) {
            // Accumulate one cross term. Symmetrization supplies its transpose.
            w.derivative.noalias() = w.factor * *tangent;
            if (cache) {
              auto half = half_transforms_.middleRows((first + r) * n, n);
              if (!reuse) half = w.transformed;
              w.exchange.noalias() += half * w.derivative.transpose();
            } else {
              w.exchange.noalias() += w.transformed * w.derivative.transpose();
            }
          } else {
            w.exchange.noalias() += w.transformed * w.transformed.transpose();
          }
        } else {
          // The atomic SAD sum can have fractional occupations.
          w.transformed.noalias() = w.factor * d;
          w.exchange.noalias() += w.transformed * w.factor.transpose();
        }
      }
    });
  });
  if (cache && !reuse) response_frame_ = occ;
  auto& sum = work_.front();
  for (size_t i = 1; i < work_.size(); ++i) {
    sum.coulomb += work_[i].coulomb;
    if (jk) sum.exchange += work_[i].exchange;
  }
  Matrix j(n, n), k;
  unpack(sum.coulomb.data(), j);
  if (jk) {
    k = (tangent ? 1. : .5) * (sum.exchange + sum.exchange.transpose());
  } else {
    k = ao_.rhf_exchange_contribution(d, precision, plan_.workers, progress);
    k *= -1;
  }
  return {std::move(j), std::move(k)};
}

Matrix RhfFock::contribution(const Matrix& d, const Matrix& occ, double precision,
                             const ProgressCallback& progress, const Matrix* tangent) {
  const auto start = omp_get_wtime();
  Matrix result;
  if (mode_ == ScfIntegralMode::four_center) {
    result = ao_.rhf_fock_contribution(d, precision, progress);
  } else {
    const auto [j, k] = fitted_terms(d, occ, precision, progress, tangent);
    result = 2 * j - k;
  }
  seconds_ += omp_get_wtime() - start;
  return result;
}

ScfFockTiming RhfFock::timing() const {
  const auto io = files_ ? files_->io() : ScratchIo{};
  return {io.bytes_read, io.bytes_written, io.seconds, seconds_};
}

}  // namespace tscf::detail
