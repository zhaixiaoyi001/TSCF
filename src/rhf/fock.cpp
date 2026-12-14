// Builds RHF Coulomb and exchange matrices from packed three-center rows.
// RI-J stores raw integrals. RI-JK stores metric-orthonormalized factors.
#include "fock.hpp"
#include "common/array_size.hpp"
#include "integrals/ri_integrals.hpp"
#include "runtime/execution.hpp"

namespace tscf::detail {
namespace {

// Reports the minimum payload before requesting an unworkable allocation.
void require_memory(size_t budget, size_t bytes) {
  if (budget < bytes)
    throw std::runtime_error("SCF RI memory budget too small (requires " +
                             std::to_string(bytes) + " bytes)");
}

// Reserves the metric, solver, contraction workspaces and disk metadata.
// Generation and iteration reuse the remaining budget at different times.
ScfFitPlan plan_cache(size_t budget, size_t fixed, size_t n, size_t aux, size_t rows,
                      size_t pairs, int threads, bool jk, size_t& peak) {
  // Each worker reduces J in packed order and holds its own exchange
  // accumulator. JK also needs an expanded factor and a half transform.
  const auto row = array_bytes<double>(pairs);
  const auto column = array_bytes<double>(jk ? checked_sum(aux, rows) : aux);
  const auto cache = matrix_bytes(rows, pairs);
  const auto per_worker = checked_sum(row, checked_product(jk ? 4 : 1, matrix_bytes(n, n)));
  const auto metadata = array_bytes<ScratchBlock>(rows);
  const auto minimum = checked_sum(metadata, std::max(row, column));
  // Prefer a resident cache if one worker and at least one AO pair fit.
  const auto ram = checked_sum(cache, column);
  const bool disk = checked_sum(fixed, checked_sum(per_worker, ram)) > budget;
  const auto store = disk ? metadata : cache;
  require_memory(budget, checked_sum(fixed, checked_sum(per_worker, disk ? minimum : ram)));
  const auto available = budget - fixed - store;
  const int workers = std::min<size_t>(threads,
      (available - (disk ? std::max(row, column) : column)) / per_worker);
  const auto reserved = checked_sum(checked_sum(fixed, store), checked_product(workers, per_worker));
  const auto remaining = budget - reserved;
  // Cap the short-lived transformation panel even for an unlimited budget.
  const auto width = std::min({pairs, remaining / column,
                               std::max<size_t>(1, scratch_io_block_bytes / column)});
  const auto count = disk ? std::min({rows, remaining / row,
      std::max<size_t>(1, scratch_io_block_bytes / row)}) : rows;
  peak = std::max(peak, checked_sum(reserved, std::max(checked_product(width, column),
                                                      disk ? checked_product(count, row) : 0)));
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
  require_memory(options.memory_bytes, peak);
  const auto info = fit_->factor(ao.threads(), progress);
  rows_ = jk ? info.rank : aux;
  const auto contractions = checked_sum(array_bytes<double>(checked_product(3, aux)),
                                   checked_product(4, matrix_bytes(n, n)));
  const auto fixed = checked_sum(common, checked_sum(matrix_bytes(info.rank, aux), contractions));
  plan_ = plan_cache(options.memory_bytes, fixed, n, aux, rows_, pairs_, ao.threads(), jk, peak);
  if (progress) progress(MemoryEstimate{MemoryStage::rhf, ao.retained_memory_bytes(), peak});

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
                                                const ProgressCallback& progress) {
  const auto n = ao_.overlap().rows();
  if (mode_ == ScfIntegralMode::four_center || d.rows() != n || d.cols() != n || !d.allFinite() ||
      (occ.size() && (occ.rows() != n || occ.cols() > n || !occ.allFinite())))
    throw std::invalid_argument("Invalid fitted RHF density or orbitals");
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
          w.transformed.noalias() = w.factor * occ;
          w.exchange.noalias() += w.transformed * w.transformed.transpose();
        } else {
          // The atomic SAD sum can have fractional occupations.
          w.transformed.noalias() = w.factor * d;
          w.exchange.noalias() += w.transformed * w.factor.transpose();
        }
      }
    });
  });
  auto& sum = work_.front();
  for (size_t i = 1; i < work_.size(); ++i) {
    sum.coulomb += work_[i].coulomb;
    if (jk) sum.exchange += work_[i].exchange;
  }
  Matrix j(n, n), k;
  unpack(sum.coulomb.data(), j);
  if (jk) {
    k = 0.5 * (sum.exchange + sum.exchange.transpose());
  } else {
    k = ao_.rhf_exchange_contribution(d, precision, plan_.workers, progress);
    k *= -1;
  }
  return {std::move(j), std::move(k)};
}

Matrix RhfFock::contribution(const Matrix& d, const Matrix& occ, double precision,
                             const ProgressCallback& progress) {
  const auto start = omp_get_wtime();
  Matrix result;
  if (mode_ == ScfIntegralMode::four_center) {
    result = ao_.rhf_fock_contribution(d, precision, progress);
  } else {
    const auto [j, k] = fitted_terms(d, occ, precision, progress);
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
