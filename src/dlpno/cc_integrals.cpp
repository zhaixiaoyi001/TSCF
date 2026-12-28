// Static integrals for the T1-transformed local equations. An exact row is
// (mu nu|xy) times the symmetric AO product on the other leg. An RI row
// stores whitened factors in the pair frame. Neither requires a vvvv array.
#include "common/step.hpp"
#include "common/workspace.hpp"
#include "pass_progress.hpp"
#include "cc.hpp"
#include "domains.hpp"
#include "integrals/ri_tiles.hpp"
#include "rhf/rhf_memory.hpp"
#include "runtime/dynamic.hpp"
#include "tscf/correlation_integrals.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tscf::detail {

PairGraph::PairGraph(const DlpnoMp2Result& mp2, DlpnoWeakPairMode weak)
    : pairs(mp2.cc_pairs), slots(triangular_size(mp2.occupied_fock.rows()), pairs.size()),
      overlaps(pairs.size()), weak_mode(weak) {
  for (const auto& p : pairs)
    if (active(p)) slots[pair_slot(p.i, p.j)] = p.id;
  singles_frames.reserve(mp2.cc_singles.size());
  for (Index i = 0; i < Index(mp2.cc_singles.size()); ++i) {
    const auto& d = get(i, i);
    const auto& s = mp2.cc_singles[i];
    singles_frames.push_back({i, i, false, s.coefficients, {}, {}, s.energies,
        pairs.size() + size_t(i), {}, d.fitting_atoms, d.neighbors});
  }
  if (!singles_frames.empty()) single_overlaps.resize(frame_count());
}

const Pair* PairGraph::find(Index i, Index j) const {
  const auto id = slots[pair_slot(i, j)];
  return id == pairs.size() ? nullptr : &pairs[id];
}

namespace {

constexpr Eigen::Index dressing_row_batch = 4;
using RawView = Eigen::Map<const Matrix, Eigen::Unaligned,
                           Eigen::OuterStride<Eigen::Dynamic>>;

// RI dressing reads only the two endpoint columns of OO, the occupied-virtual
// rectangle and the symmetric virtual block.
size_t dressing_columns(size_t occupied, size_t virtuals) {
  return checked_sum(checked_product(occupied, 2 + virtuals), triangular_size(virtuals));
}

// Maps one pair endpoint into its shared occupied neighborhood.
Index occupied_row(const Pair& p, Index i) {
  return std::lower_bound(p.neighbors.begin(), p.neighbors.end(), i) - p.neighbors.begin();
}

// Pack a symmetric pair-frame row after all mixed-domain terms have used
// its full occupied block. Dressing accesses OO only through columns i,j.
void pack_dressing_row(const Eigen::Ref<const Matrix>& row, Index n, Index i, Index j, double* out) {
  const Index r = row.cols() - n;
  Eigen::Map<Vector>(out, n) = row.col(i).head(n);
  Eigen::Map<Vector>(out + n, n) = row.col(j).head(n);
  Eigen::Map<Matrix>(out + 2 * n, n, r) = row.topRightCorner(n, r);
  out += n * (2 + r);
  for (Index z = 0; z < r; ++z) {
    std::copy_n(row.row(n + z).data() + n, z + 1, out);
    out += z + 1;
  }
}

// Transforms bounded RI row batches directly into their compact dressing layout.
void pack_dressing_factors(const Pair& p, const RawView& raw, const Matrix& frame, Matrix& packed,
                       int workers) {
  const Index n = p.neighbors.size(), m = frame.cols();
  const Index i = occupied_row(p, p.i), j = occupied_row(p, p.j);
  if (raw.outerStride() != raw.cols()) {
    parallel_ranges(packed.rows(), workers, [&](Index first, Index end, int) {
      Matrix transformed(m, m);
      for (Index q = first; q < end; ++q) {
        const Eigen::Map<const Matrix> half(raw.row(q).data(), m, frame.rows());
        transformed.noalias() = half * frame;
        pack_dressing_row(transformed, n, i, j, packed.row(q).data());
      }
    });
    return;
  }
  const Index batch = std::min(dressing_row_batch, packed.rows());
  Matrix transformed(batch * m, m);
  for (Index first = 0; first < packed.rows(); first += batch) {
    const Index count = std::min(batch, packed.rows() - first);
    const Eigen::Map<const Matrix> half(raw.row(first).data(), count * m, frame.rows());
    transformed.topRows(count * m).noalias() = half * frame;
    for (Index q = 0; q < count; ++q)
      pack_dressing_row(transformed.middleRows(q * m, m), n, i, j, packed.row(first + q).data());
  }
}

// Rotates the second AO leg without copying a borrowed batch panel. Owned
// contiguous rows retain the single large GEMM; strided rows are independent.
void transform_frame(const RawView& raw, const Matrix& frame, Matrix& transformed, int workers) {
  const Index m = frame.cols(), a = frame.rows();
  if (raw.outerStride() == raw.cols()) {
    Eigen::Map<Matrix>(transformed.data(), raw.rows() * m, m).noalias() =
        Eigen::Map<const Matrix>(raw.data(), raw.rows() * m, a) * frame;
    return;
  }
  parallel_ranges(raw.rows(), workers, [&](Index begin, Index end, int) {
    for (Index q = begin; q < end; ++q) {
      const Eigen::Map<const Matrix> half(raw.row(q).data(), m, a);
      Eigen::Map<Matrix>(transformed.row(q).data(), m, m).noalias() = half * frame;
    }
  });
}

// Enumerates exactly the retained kl edges within the common neighborhood.
// This includes all diagonal and triangle edges used by the singles terms.
template<class Visit>
void edges(const PairGraph& graph, const Pair& p, Visit visit) {
  for (auto k : p.neighbors)
    for (auto l : p.neighbors)
      if (k <= l)
        if (auto q = graph.find(k, l)) visit(*q);
}

// Estimates simultaneously live numerical payloads, including a private
// factor read buffer on disk. Shrink metric batches and tiles, retaining the team.
bool plan(const AoIntegrals& ao, const DlpnoCcsdOptions& o, const PairGraph& graph,
          CorrelationIntegrals& fit, bool disk, bool compact_ri, size_t metric_batch,
          DlpnoCcsdTiming& t, size_t retained_bytes, size_t projection_bytes,
          bool expanded_rows, bool full_tile,
          std::string& limiting, size_t& iteration_bytes, size_t& base_bytes,
          size_t& actual_metric_batch) {
  const size_t a = ao.overlap().rows(), aa = matrix_bytes(a, a);
  size_t base = checked_sum(retained_bytes, checked_product(12, aa)), packed = 0, total = 0, largest = 0;
  size_t max_m = 0, max_rows = 0, max_fit = 0, metadata = 0, compact_staging = 0;
  const Pair* biggest = nullptr;
  for (size_t id = 0; id < graph.frame_count(); ++id) {
    const auto& p = graph.frame(id);
    if (!graph.active(p)) {
      base = checked_sum(base, checked_sum(1024, checked_sum(matrix_bytes(a, p.energies.size()),
          checked_product(3, matrix_bytes(p.energies.size(), p.energies.size())))));
      continue;
    }
    const bool singles_only = id >= graph.pairs.size();
    const size_t r = p.energies.size(), n = p.neighbors.size(), m = n + r;
    if (singles_only && graph.diagonal_pair_dressing) {
      // These coordinates still own T1 amplitudes and overlaps. The ii
      // doubles task supplies all two-electron contributions to R1.
      packed = checked_sum(packed, array_bytes<double>(r));
      base = checked_sum(base, checked_sum(1024, checked_product(2, matrix_bytes(a, m))));
      for (auto i : p.neighbors)
        base = checked_sum(base, checked_sum(96, matrix_bytes(r, graph.singles(i).energies.size())));
      continue;
    }
    const size_t aux = fit.select(p.fitting_atoms);
    const size_t rows = aux ? aux : triangular_size(a);
    if (aux > max_fit) {
      biggest = &p;
      max_fit = aux;
    }
    max_rows = std::max(max_rows, rows);
    max_m = std::max(max_m, m);
    const auto cols = aux ? (p.weak || compact_ri ? dressing_columns(n, r) : checked_product(m, m))
                          : triangular_size(m);
    if (aux && compact_ri && !p.weak)
      compact_staging = std::max(compact_staging, matrix_bytes(rows, cols));
    const auto bytes = matrix_bytes(rows, cols);
    total = checked_sum(total, bytes);
    if (bytes > largest) {
      largest = bytes;
      limiting = " for pair (" + std::to_string(p.i) + "," + std::to_string(p.j) +
                 "), factors " + std::to_string(rows) + " x " + std::to_string(cols);
    }
    if (disk) {
      const auto chunk = std::min(o.volume_bytes, scratch_io_block_bytes) / sizeof(double);
      metadata = checked_sum(metadata, checked_product(128, 1 + bytes / sizeof(double) / chunk));
    }
    // Input pair, projected amplitudes, T1-dressed intermediates, residuals,
    // AO coefficients, neighbor lists and block descriptors.
    base = checked_sum(base, checked_sum(1024, checked_product(16, matrix_bytes(m, m))));
    base = checked_sum(base, checked_product(aux ? 2 : 3, matrix_bytes(a, m)));
    if (singles_only || (p.i == p.j && graph.singles_frames.empty()))
      packed = checked_sum(packed, array_bytes<double>(r));
    if (!graph.singles_frames.empty()) {
      if (singles_only) base = checked_sum(base, matrix_bytes(a, r));
      for (auto i : p.neighbors)
        base = checked_sum(base, checked_sum(96, matrix_bytes(r, graph.singles(i).energies.size())));
    }
    if (o.mixed_singles_integrals && p.i == p.j && graph.singles(p.i).id == id)
      for (auto i : p.neighbors)
        base = checked_sum(base, matrix_bytes(r, graph.singles(i).energies.size()));
    if (singles_only) continue;
    if (!p.weak) packed = checked_sum(packed, matrix_bytes(r, r));
    edges(graph, p, [&](const Pair& q) {
      base = checked_sum(base, checked_sum(96, matrix_bytes(r, q.energies.size())));
    });
    if (!p.weak)
      for (auto k : p.neighbors)
        for (auto j : {p.j, p.i})
          if (graph.find(p.i, k) && graph.find(p.j, k))
            base = checked_sum(base, checked_product(2, matrix_bytes(r, graph.get(j, k).energies.size())));
  }
  if (biggest) fit.select(biggest->fitting_atoms);
  const size_t h = std::min(o.diis_history, o.max_iterations);
  const auto history = checked_sum(checked_product(6 + 2 * h, packed),
                                   checked_product(8, matrix_bytes(h + 1, h + 1)));
  base = checked_sum(base, disk ? metadata : total);
  base = checked_sum(base, projection_bytes);
  base_bytes = base;
  t.projection_bytes = projection_bytes;
  const auto row = matrix_bytes(max_m, max_m);
  if (biggest) base = checked_sum(base, matrix_bytes(a, max_m));
  const auto block = std::min(scratch_io_block_bytes, o.volume_bytes);
  const auto target = std::min(max_rows, std::max<size_t>(1, block / row));
  // Metric eigensolvers finish before pair transformation. Only their
  // rectangular outputs remain live with the raw panels and read buffers.
  size_t batch = metric_batch;
  t.integral_bytes = total;
  t.workers = std::min<size_t>(ao.threads(), graph.pairs.size());
  t.tile = max_m;
  t.factors.block_rows = disk ? target : 0;
  for (;;) {
    const auto solvers = checked_product(batch - 1,
        checked_sum(matrix_bytes(max_fit, max_fit), metric_scratch_bytes(max_fit)));
    const auto outputs = checked_product(batch, matrix_bytes(max_fit, max_fit));
    const auto staging = checked_sum(outputs, std::max(compact_staging, disk ? largest : 0));
    const auto iteration = checked_sum(history, checked_product(t.workers,
        checked_product(36 + t.factors.block_rows, row)));
    const auto factorization = checked_sum(fit.fit_bytes(t.workers), checked_sum(solvers, outputs));
    const auto ao_fit = fit.fit_bytes(t.workers) - matrix_bytes(max_fit, max_fit) -
                        metric_scratch_bytes(max_fit);
    const auto tile_copies = projection_bytes ? (expanded_rows ? 0 : 1) : 2;
    const auto transform = biggest ?
        checked_sum(ao_fit, checked_sum(matrix_bytes(max_rows, checked_product(max_m, a)),
            checked_sum(checked_product(tile_copies, matrix_bytes(max_rows, checked_product(t.tile, a))),
                        checked_product(dressing_row_batch, row)))) :
        ovov_workspace_bytes(ao, t.tile, max_m, max_m, t.workers);
    const auto transforming = checked_sum(transform, staging);
    iteration_bytes = checked_sum(base - projection_bytes, iteration);
    t.workspace_bytes = checked_sum(base, std::max({iteration, factorization, transforming}));
    actual_metric_batch = batch;
    if (t.workspace_bytes <= o.mp2.memory_bytes && (!full_tile || t.tile == max_m)) return true;
    if (t.factors.block_rows > 1 && iteration > std::max(factorization, transforming))
      t.factors.block_rows = (t.factors.block_rows + 1) / 2;
    else if ((full_tile || t.tile == 1) && batch > 1) batch = (batch + 1) / 2;
    else if (!full_tile && t.tile > 1) t.tile = (t.tile + 1) / 2;
    else return false;
  }
}

// Bounds the shared raw panel, a possible whitened slice, frame copies and
// the private AO half transforms used during a shared projection.
size_t projection_column_bytes(size_t aos, size_t aux, int workers) {
  return matrix_bytes(aos, checked_sum(checked_product(2, aux), 2 + workers));
}

// Keep expanded AO slices and (Q|i mu) once per fitting atom. All pair
// frames use the same occupied orbitals but select different neighbors.
struct SharedRows {
  Matrix ao, occupied;
};

// Selects auxiliary rows in provider order, gathering occupied columns and
// transforming only the pair-specific PNO columns. The AO slices are symmetric.
Matrix project_frame(const std::vector<SharedRows>& cache, const Pair& p, const Matrix& x,
                     const CorrelationIntegrals& fit, size_t aux, int workers) {
  const Index a = x.rows(), n = p.neighbors.size(), r = x.cols() - n;
  Matrix raw(aux, x.cols() * a);
  std::vector<std::pair<Index, Index>> rows;
  rows.reserve(aux);
  for (auto atom : p.fitting_atoms)
    for (Index q = 0; q < cache[atom].occupied.rows(); ++q) rows.emplace_back(atom, q);
  if (rows.size() != aux) throw std::logic_error("Inconsistent CC fitting domain");
  Matrix virtuals;
  if (!cache[p.fitting_atoms.front()].ao.size())
    virtuals = fit.three_center(x.rightCols(r), Matrix::Identity(a, a), workers);
  parallel_ranges(aux, workers, [&](size_t begin, size_t end, int) {
    for (auto z = begin; z < end; ++z) {
      const auto [atom, q] = rows[z];
      const auto& block = cache[atom];
      Eigen::Map<Matrix> out(raw.row(z).data(), x.cols(), a);
      for (Index k = 0; k < n; ++k)
        out.row(k) = block.occupied.row(q).segment(p.neighbors[k] * a, a);
      if (virtuals.size())
        out.bottomRows(r) = Eigen::Map<const Matrix>(virtuals.row(z).data(), r, a);
      else
        out.bottomRows(r).noalias() =
            x.rightCols(r).transpose() * Eigen::Map<const Matrix>(block.ao.row(q).data(), a, a);
    }
  });
  return raw;
}

struct BatchSlice {
  size_t id;
  Index offset, virtual_offset, neighbors, virtuals;
};

// Builds one joint raw panel for frames sharing a fitting domain. Occupied
// segments come from SharedRows::occupied. Virtual columns use cached AO rows
// when present and one joined three-center transform otherwise. Each pair
// borrows a RawView with row stride width * a from the returned panel.
Matrix project_batch(const std::vector<SharedRows>& cache, const PairGraph& graph,
                     const std::vector<Matrix>& frames,
                     const std::vector<BatchSlice>& slices, size_t aux,
                     const CorrelationIntegrals& fit, int workers) {
  const Index a = frames[slices.front().id].rows();
  Index width = 0, virtual_width = 0;
  struct Part {
    const std::vector<Index>* neighbors;
    Index offset, virtual_offset, n, r;
  };
  std::vector<Part> parts;
  parts.reserve(slices.size());
  for (const auto& s : slices) {
    parts.push_back({&graph.frame(s.id).neighbors, s.offset, s.virtual_offset, s.neighbors, s.virtuals});
    width = checked_sum(width, checked_sum(s.neighbors, s.virtuals));
    virtual_width = checked_sum(virtual_width, s.virtuals);
  }
  Matrix merged(a, virtual_width);
  for (const auto& s : slices)
    if (s.virtuals)
      merged.middleCols(s.virtual_offset, s.virtuals) = frames[s.id].rightCols(s.virtuals);
  const auto first_atom = graph.frame(slices.front().id).fitting_atoms.front();
  const bool expanded_rows = cache[first_atom].ao.size() != 0;
  Matrix virtual_raw = !expanded_rows && virtual_width ?
      fit.three_center(merged, Matrix::Identity(a, a), workers) : Matrix();
  std::vector<std::pair<Index, Index>> rows;
  rows.reserve(aux);
  for (auto atom : graph.frame(slices.front().id).fitting_atoms)
    for (Index q = 0; q < cache[atom].occupied.rows(); ++q) rows.emplace_back(atom, q);
  if (rows.size() != aux) throw std::logic_error("Inconsistent CC fitting domain");
  Matrix joint(aux, width * a);
  parallel_ranges(aux, workers, [&](size_t begin, size_t end, int) {
    Matrix rotated;
    for (auto z = begin; z < end; ++z) {
      const auto [atom, q] = rows[z];
      const auto& block = cache[atom];
      const double* occ_row = block.occupied.row(q).data();
      if (expanded_rows && virtual_width)
        rotated.noalias() = merged.transpose() *
            Eigen::Map<const Matrix>(block.ao.row(q).data(), a, a);
      const double* virtual_row = expanded_rows ? rotated.data() :
          virtual_raw.size() ? virtual_raw.row(z).data() : nullptr;
      double* out = joint.row(z).data();
      for (const auto& part : parts) {
        for (Index k = 0; k < part.n; ++k)
          std::copy_n(occ_row + (*part.neighbors)[k] * a, a, out + (part.offset + k) * a);
        if (part.r)
          std::copy_n(virtual_row + part.virtual_offset * a, part.r * a,
                      out + (part.offset + part.n) * a);
      }
    }
  });
  return joint;
}

// Forms (ik|a μ) and (ia|k μ) with a in the target frame and μ in the AO basis.
// The caller can contract either leg against a different pair or singles basis.
void mixed_coulomb_exchange(const Pair& p, const Matrix& x, const Matrix& factors,
                            const RawView& raw, const AoPairSource* source, Index u, Index k,
                            bool compact_layout, Matrix& direct, Matrix& exchange) {
  const Index a = x.rows(), m = x.cols(), n = p.neighbors.size(), r = m - n;
  if (source) {
    direct.setZero();
    exchange.setZero();
    for (Index z = 0; z < factors.rows(); ++z) {
      const auto* row = factors.row(z).data();
      const double uk = row[upper_start(std::min(u, k), m) + std::abs(u - k)];
      const Eigen::Map<const Vector> uv(row + upper_start(u, m) + n - u, r);
      const auto [mu, nu] = source->ao_pairs()[z];
      direct.col(nu) += uk * x.row(mu).tail(r).transpose();
      exchange.col(nu) += x(mu, k) * uv;
      if (mu != nu) {
        direct.col(mu) += uk * x.row(nu).tail(r).transpose();
        exchange.col(mu) += x(nu, k) * uv;
      }
    }
  } else {
    Index oo = u * m + k, ov = u * m + n;
    if (compact_layout) {
      const Index endpoint = u == occupied_row(p, p.i) ? 0 : 1;
      oo = endpoint * n + k;
      ov = 2 * n + u * r;
    }
    // Collapse the auxiliary index before transforming the other leg.
    Eigen::Map<Eigen::RowVectorXd>(direct.data(), r * a).noalias() =
        factors.col(oo).transpose() * raw.rightCols(r * a);
    exchange.noalias() = factors.middleCols(ov, r).transpose() * raw.middleCols(k * a, a);
  }
}

// Retains the complementary-space part of the particle-hole interaction
// by contracting the AO index directly against the neighboring PNOs.
Matrix mixed_terms(const PairGraph& graph, const Pair& p, const Matrix& x,
                   const Matrix& factors, const RawView& raw, const AoPairSource* source,
                   const std::vector<Matrix>& frames, bool batch_ri, bool compact_layout) {
  const Index n = p.neighbors.size(), m = x.cols(), r = m - n, a = x.rows();
  Index width = 0;
  for (auto j : {p.j, p.i})
    for (auto k : p.neighbors)
      if (graph.find(p.i, k) && graph.find(p.j, k)) width += 2 * graph.get(j, k).energies.size();
  Matrix cross(r, width);
  Matrix direct(r, a), exchange(r, a);
  Index col = 0;
  for (auto j : {p.j, p.i}) {
    const auto i = j == p.j ? p.i : p.j;
    const Index u = occupied_row(p, i);
    // A separate matrix-vector product per k streams the whole (a,mu)
    // panel n times. Contract all neighbors together when both result
    // panels fit in the allowance for one auxiliary-by-(m,mu) tile.
    Matrix coulomb, exchange_all;
    if (batch_ri) {
      Index oo = u * m, ov = u * m + n;
      if (compact_layout) {
        oo = (u == occupied_row(p, p.i) ? 0 : n);
        ov = 2 * n + u * r;
      }
      coulomb.noalias() = factors.middleCols(oo, n).transpose() * raw.rightCols(r * a);
      exchange_all.noalias() = factors.middleCols(ov, r).transpose() * raw.leftCols(n * a);
    }
    for (Index k = 0; k < n; ++k) {
      if (!graph.find(i, p.neighbors[k]) || !graph.find(j, p.neighbors[k])) continue;
      const auto& q = graph.get(j, p.neighbors[k]);
      const auto other = frames[q.id].rightCols(q.energies.size());
      if (batch_ri) {
        cross.middleCols(col, other.cols()).noalias() =
            Eigen::Map<const Matrix>(coulomb.row(k).data(), r, a) * other;
        cross.middleCols(col + other.cols(), other.cols()).noalias() =
            exchange_all.middleCols(k * a, a) * other;
      } else {
        mixed_coulomb_exchange(p, x, factors, raw, source, u, k, compact_layout, direct, exchange);
        cross.middleCols(col, other.cols()).noalias() = direct * other;
        cross.middleCols(col + other.cols(), other.cols()).noalias() = exchange * other;
      }
      col += 2 * other.cols();
    }
    // Both orientations of a diagonal pair have identical neighbors.
    if (p.i == p.j) {
      cross.rightCols(col) = cross.leftCols(col);
      break;
    }
  }
  return cross;
}

// Builds 2(ia|kc) - (ik|ac), with a in singles i and c in singles k.
// Use the same fitting domain as the target frame's projected R1 operator.
Matrix mixed_singles(const PairGraph& graph, const Pair& p, const Matrix& x,
                     const Matrix& factors, const RawView& raw, const AoPairSource* source,
                     const std::vector<Matrix>& frames, bool compact_layout) {
  const Index r = p.energies.size(), n = p.neighbors.size(), u = occupied_row(p, p.i);
  Index width = 0;
  for (auto k : p.neighbors) width += graph.singles(k).energies.size();
  Matrix terms(r, width), direct(r, x.rows()), exchange(r, x.rows());
  Index col = 0;
  for (Index k = 0; k < n; ++k) {
    const auto& q = graph.singles(p.neighbors[k]);
    const auto other = frames[q.id].rightCols(q.energies.size());
    mixed_coulomb_exchange(p, x, factors, raw, source, u, k, compact_layout, direct, exchange);
    exchange = 2 * exchange - direct;
    terms.middleCols(col, other.cols()).noalias() = exchange * other;
    col += other.cols();
  }
  return terms;
}

}  // namespace

LocalStore::LocalStore(const AoIntegrals& ao, const RhfResult& ref, const DlpnoCcsdOptions& o,
                       PairGraph& graph, DlpnoCcsdResult& result, const ProgressCallback& progress,
                       size_t retained_bytes, CorrelationIntegrals* shared, MetricCache* metrics,
                       bool batch_projection, Index tile_limit)
    : blocks_(graph.frame_count()), coefficients_(graph.frame_count()) {
  std::unique_ptr<CorrelationIntegrals> owned;
  if (!shared) owned = std::make_unique<CorrelationIntegrals>(ao, o.mp2.integrals);
  auto& fit = shared ? *shared : *owned;
  auto& t = result.timing;
  const auto profile_begin = [&] { return o.mp2.detailed_profile ? steady_seconds() : 0.0; };
  const auto profile_add = [&](double& field, double start) {
    if (o.mp2.detailed_profile) field += steady_seconds() - start;
  };
  t.factors = {};
  t.projection_bytes = 0;
  const auto mode = o.storage_mode();
  std::multimap<Indices, size_t> order;
  for (size_t id = 0; id < graph.frame_count(); ++id) {
    const auto& p = graph.frame(id);
    if (graph.diagonal_pair_dressing && id >= graph.pairs.size()) continue;
    if (graph.active(p)) order.emplace(p.fitting_atoms, p.id);
  }
  size_t domains = 0;
  if (shared && o.mp2.integrals.ri)
    for (auto it = order.begin(); it != order.end(); it = order.upper_bound(it->first)) ++domains;
  size_t metric_batch = std::max<size_t>(1, std::min<size_t>(
      domains, std::min<size_t>(ao.threads(), graph.pairs.size())));
  const Index a = ref.coefficients.rows();
  std::vector<bool> used(ao.molecule().atoms.size());
  const bool shareable = domains > 1 && std::all_of(order.begin(), order.end(), [&](const auto& item) {
    return !graph.frame(item.second).fitting_atoms.empty();
  });
  if (shareable) {
    for (const auto& item : order)
      for (auto atom : item.first) used[atom] = true;
  }
  size_t shared_rows = 0;
  for (Index atom = 0; atom < Index(used.size()); ++atom)
    if (used[atom]) shared_rows = checked_sum(shared_rows, fit.select({atom}));
  const auto occupied_projection = shareable ? checked_sum(
      matrix_bytes(shared_rows, checked_product(a, result.mp2.active_indices.size())),
      checked_sum(array_bytes<SharedRows>(used.size()),
                  array_bytes<std::pair<Index, Index>>(shared_rows))) : 0;
  const auto expanded_projection = shareable ? checked_sum(occupied_projection,
      matrix_bytes(shared_rows, checked_product(a, a))) : 0;

  struct Candidate {
    bool disk = false, compact = false, migrated = false, expanded = false;
    int shared_class = 0, workers = 0;
    size_t metric_batch = 0, ao_bytes = 0, projection = 0, tile = 0, integral = 0;
    size_t workspace = 0, iteration = 0, base = 0;
    DlpnoStorageStats factors;
  };
  std::optional<Candidate> best;
  size_t required = std::numeric_limits<size_t>::max();
  std::string limiting;
  bool compact_ri = false;
  size_t planned_base = 0;
  const auto record_plan = [&](bool disk, bool accepted, size_t ao_bytes, std::string reason) {
    t.plans.push_back({o.mp2.memory_bytes, t.workspace_bytes, planned_base, iteration_bytes_,
                       ao_bytes, metrics ? metrics->bytes() : 0, t.projection_bytes,
                       t.integral_bytes, disk, compact_ri, accepted, std::move(reason)});
  };
  const auto retained = rhf_reference_bytes(ao, ref);
  const auto shrink = [&] {
    return fit.shrink_ao(progress, checked_sum(retained, checked_sum(retained_bytes, fit.cache_bytes())));
  };
  const auto evaluate = [&](bool disk, bool compact, size_t ao_bytes, bool migrated,
                            size_t projection, bool expanded, int shared_class) {
    compact_ri = compact;
    size_t evaluated_metric_batch = 0;
    const bool accepted = plan(ao, o, graph, fit, disk, compact, metric_batch, t,
        checked_sum(retained_bytes, ao_bytes), projection, expanded, projection != 0,
        limiting, iteration_bytes_, planned_base, evaluated_metric_batch);
    record_plan(disk, accepted, ao_bytes, std::string(disk ? "disk" : "memory") +
        (migrated ? ", migrated AO" : ", current AO") +
        (shared_class == 2 ? ", expanded projection" :
         shared_class == 1 ? ", occupied projection" : ", no projection") +
        ", metric batch " + std::to_string(evaluated_metric_batch));
    required = std::min(required, t.workspace_bytes);
    if (!accepted) return;
    Candidate candidate{disk, compact, migrated, expanded, shared_class, t.workers,
        evaluated_metric_batch, ao_bytes, projection, t.tile, t.integral_bytes, t.workspace_bytes,
        iteration_bytes_, planned_base, t.factors};
    if (!best) {
      best = candidate;
      return;
    }
    const auto better = [&] {
      if (candidate.disk != best->disk) return !candidate.disk;
      if (candidate.shared_class != best->shared_class)
        return candidate.shared_class > best->shared_class;
      if (candidate.tile != best->tile) return candidate.tile > best->tile;
      if (candidate.migrated != best->migrated) return !candidate.migrated;
      if (candidate.compact != best->compact)
        return candidate.disk ? candidate.compact : !candidate.compact;
      return candidate.workspace < best->workspace;
    };
    if (better()) best = candidate;
  };
  auto current_ao = fit.cache_bytes();
  auto migrated_ao = mode == DlpnoStorageMode::automatic ?
      fit.migrated_ao_cache_bytes() : current_ao;
  const auto evaluate_layout = [&](bool disk, bool compact) {
    for (bool migrate : {false, true}) {
      const size_t ao_bytes = migrate ? migrated_ao : current_ao;
      if (migrate && ao_bytes >= current_ao) continue;
      if (expanded_projection) evaluate(disk, compact, ao_bytes, migrate,
                                        expanded_projection, true, 2);
      if (occupied_projection) evaluate(disk, compact, ao_bytes, migrate,
                                        occupied_projection, false, 1);
      evaluate(disk, compact, ao_bytes, migrate, 0, false, 0);
    }
  };
  std::vector<bool> layouts;
  if (!o.mp2.integrals.ri || o.factor_layout != DlpnoCcFactorLayout::compact)
    layouts.push_back(false);
  if (o.mp2.integrals.ri && o.factor_layout != DlpnoCcFactorLayout::dense &&
      (mode != DlpnoStorageMode::disk || o.factor_layout == DlpnoCcFactorLayout::compact))
    layouts.push_back(true);
  if (o.mp2.integrals.ri && mode == DlpnoStorageMode::disk &&
      o.factor_layout == DlpnoCcFactorLayout::automatic) {
    layouts.clear();
    layouts.push_back(true);
  }
  if (mode != DlpnoStorageMode::disk)
    for (bool compact : layouts) evaluate_layout(false, compact);
  if (mode != DlpnoStorageMode::memory)
    for (bool compact : layouts) evaluate_layout(true, compact);
  // Preserve the small-budget fallback for AO caches already on disk. Auto
  // keeps shrinking until it finds resident factors, even if disk already fits.
  while (mode != DlpnoStorageMode::memory &&
         (!best || (mode == DlpnoStorageMode::automatic && best->disk)) && shrink()) {
    current_ao = fit.cache_bytes();
    migrated_ao = fit.migrated_ao_cache_bytes();
    if (mode != DlpnoStorageMode::disk)
      for (bool compact : layouts) evaluate_layout(false, compact);
    for (bool compact : layouts) evaluate_layout(true, compact);
  }
  if (!best)
    insufficient_memory("DLPNO-CCSD", ao.threads(), o.mp2.memory_bytes, required,
                        mode == DlpnoStorageMode::memory ? "memory" : "disk",
                        "CC workspace" + limiting);
  if (best->ao_bytes < fit.cache_bytes()) {
    if (!shrink() || fit.cache_bytes() != best->ao_bytes)
      throw std::logic_error("Inconsistent CC AO cache migration");
  }
  compact_ri = best->compact;
  const bool memory = !best->disk;
  const bool expanded = best->expanded;
  metric_batch = best->metric_batch;
  t.workers = best->workers;
  t.tile = best->tile;
  if (tile_limit < 0 || (tile_limit > 0 && best->projection))
    throw std::invalid_argument("A CC tile limit requires the uncached projection path");
  if (tile_limit > 0) t.tile = std::min(t.tile, size_t(tile_limit));
  t.integral_bytes = best->integral;
  t.workspace_bytes = best->workspace;
  t.projection_bytes = best->projection;
  t.factors = best->factors;
  iteration_bytes_ = best->iteration;
  planned_base = best->base;
  if (!memory) {
    block_rows_ = t.factors.block_rows;
    t.factors.disk = true;
    t.factors.automatic = mode == DlpnoStorageMode::automatic;
    directory_ = std::make_unique<ScratchDirectory>(o.scratch_directory, t.integral_bytes);
    volumes_ = std::make_unique<ScratchVolumes>(*directory_, "local");
  }
  const auto ao_stats = fit.ao_stats();
  auto slack = o.mp2.memory_bytes - t.workspace_bytes;
  if (domains) {
    if (metrics) {
      metrics->retain([&](const Indices& atoms) { return order.find(atoms) != order.end(); });
      MetricCache::Weights weights;
      for (const auto& item : order) ++weights[item.first];
      metrics->trim(slack, weights);
      t.workspace_bytes += metrics->bytes();
      slack -= metrics->bytes();
    }
  }
  size_t batch_bytes = 0;
  if (batch_projection && o.mp2.integrals.ri) {
    for (auto first = order.begin(); first != order.end();) {
      const auto last = order.upper_bound(first->first);
      if (std::next(first) != last) {
        size_t columns = 0;
        for (auto it = first; it != last; ++it) {
          const auto& p = graph.frame(it->second);
          columns = checked_sum(columns, p.neighbors.size() + p.energies.size());
        }
        const auto bytes = projection_column_bytes(ao.overlap().rows(), fit.select(first->first),
                                                    t.workers);
        batch_bytes = std::max(batch_bytes, std::min(columns, slack / 2 / bytes) * bytes);
      }
      first = last;
    }
  }
  // Expanded rows consume each packed atom just once. A panel suffices
  // here and leaves the rest of the budget available for resident factors.
  const auto panel = checked_product(2 * size_t(t.workers), array_bytes<double>(triangular_size(a)));
  const auto surplus = slack - batch_bytes;
  const auto growth = fit.grow_ao(expanded ? std::min(panel, surplus) : surplus);
  t.workspace_bytes += batch_bytes + growth;
  iteration_bytes_ = checked_sum(iteration_bytes_, growth);
  const auto disk = checked_sum(disk_bytes(ao_stats), memory ? 0 : t.integral_bytes);
  const auto eri = o.mp2.integrals.ri ? 0 : eri_cache_bytes(ao.overlap().rows(),
      o.mp2.memory_bytes - t.workspace_bytes);
  t.workspace_bytes += eri;
  size_t factor_budget = 0;
  if (!memory && mode == DlpnoStorageMode::automatic) {
    factor_budget = std::min(t.integral_bytes, o.mp2.memory_bytes - t.workspace_bytes);
    t.workspace_bytes += factor_budget;
  }
  record_plan(!memory, true, fit.cache_bytes(), "final");
  const auto peak = checked_sum(retained, t.workspace_bytes);
  if (progress) progress(MemoryEstimate{MemoryStage::dlpno_ccsd, retained, t.workspace_bytes, disk});
  Step setup(progress, "Local CC pair overlaps", peak, disk);
  const ScopedThreads team(t.workers);
  ScratchLayout layout(o.volume_bytes);
  // The preflight uses the untruncated auxiliary dimension as an upper bound.
  // Report the actual factor payload after numerical rank selection.
  t.integral_bytes = 0;
  const Matrix occ = ref.coefficients(Eigen::placeholders::all, result.mp2.active_indices) *
                     result.mp2.occupied_rotation;
  const Matrix virt = ref.coefficients.rightCols(ref.coefficients.cols() - ref.occupied);
  if (!o.mp2.integrals.ri) {
    source_ = std::make_unique<AoPairSource>(ao);
    source_->cache_quartets(eri, t.workers);
  }
  schedule_.reserve(order.size());
  for (const auto& item : order) {
    const auto id = item.second;
    schedule_.push_back(id);
    if (id < graph.pairs.size())
      edges(graph, graph.frame(id), [&](const Pair& q) { graph.overlaps[id].try_emplace(q.id); });
  }
  // Freeze map structure before the team starts. The lower ID owns both
  // orientations of a reciprocal edge. One-way edges own their sole matrix.
  parallel_dynamic(graph.frame_count(), t.workers, [&](size_t id, int) {
    const auto& p = graph.frame(id);
    if (!graph.active(p)) return;
    if (id < graph.pairs.size())
      for (auto& [other, overlap] : graph.overlaps[id]) {
        auto& reverse = graph.overlaps[other];
        const auto found = reverse.find(id);
        if (other < id && found != reverse.end()) continue;
        overlap.noalias() = p.coefficients.transpose() * graph.pairs[other].coefficients;
        if (other != id && found != reverse.end()) found->second = overlap.transpose();
      }
    if (!graph.single_overlaps.empty())
      for (auto i : p.neighbors)
        graph.single_overlaps[id][i].noalias() = p.coefficients.transpose() * graph.singles(i).coefficients;
    if (graph.diagonal_pair_dressing && id >= graph.pairs.size()) return;
    // All AO frames must be ready before mixed_terms borrows neighbor columns.
    auto& x = coefficients_[p.id];
    const Index n = p.neighbors.size(), m = n + p.energies.size();
    x.resize(a, m);
    for (Index k = 0; k < n; ++k) x.col(k) = occ.col(p.neighbors[k]);
    x.rightCols(m - n).noalias() = virt * p.coefficients;
  });
  Matrix projected, joint_raw, whitening, write_buffer;
  std::vector<Index> joint_col(graph.frame_count(), -1);
  size_t joint_left = 0;
  std::vector<Matrix> factors;
  size_t next_factor = 0;
  Index offset = 0;
  setup.finish();
  std::vector<SharedRows> cache;
  if (t.projection_bytes) {
    const auto profile_start = profile_begin();
    Step projection(progress, "CC shared AO and occupied projection", peak, disk);
    cache.resize(ao.molecule().atoms.size());
    const Matrix identity = Matrix::Identity(a, a);
    for (Index atom = 0; atom < Index(cache.size()); ++atom) {
      if (!used[atom]) continue;
      auto& block = cache[atom];
      const auto rows = fit.select({atom});
      if (!expanded) {
        block.occupied = fit.three_center(occ, identity, t.workers);
        continue;
      }
      block.ao = fit.three_center(identity, identity, t.workers);
      block.occupied.resize(rows, occ.cols() * a);
      parallel_ranges(rows, t.workers, [&](size_t begin, size_t end, int) {
        for (auto q = begin; q < end; ++q)
          Eigen::Map<Matrix>(block.occupied.row(q).data(), occ.cols(), a).noalias() =
              occ.transpose() * Eigen::Map<const Matrix>(block.ao.row(q).data(), a, a);
      });
    }
    projection.finish();
    profile_add(t.profile.shared_projection_seconds, profile_start);
  }
  size_t pair = 0, domain = 0;
  std::optional<Step> domain_step;
  PassProgress status(progress, DlpnoProgress::Stage::cc_integrals, order.size());
  for (auto it = order.begin(); it != order.end(); ++it) {
    if (!source_ && !domain_step)
      domain_step.emplace(progress, "CC fitting domain " + std::to_string(++domain), peak, disk);
    Step transform(progress, "CC integral pair " + std::to_string(++pair) +
                   " / " + std::to_string(order.size()), peak, disk);
    const auto& [atoms, id] = *it;
    const auto& p = graph.frame(id);
    auto& b = blocks_[id];
    auto& x = coefficients_[id];
    if (!source_ && !whitening.size()) {
      if (next_factor == factors.size()) {
        std::vector<const Indices*> fits;
        for (auto k = it; k != order.end() && fits.size() < metric_batch; k = order.upper_bound(k->first))
          fits.push_back(&k->first);
        const auto profile_start = profile_begin();
        factors = factor_domains(fit, fits, o.mp2.integrals.metric_cutoff, t.workers, progress,
                                 metrics, &t.metric_hits);
        profile_add(t.profile.metric_seconds, profile_start);
        next_factor = 0;
      }
      whitening = std::move(factors[next_factor++]);
    }
    const auto aux = fit.select(atoms);
    if (cache.empty() && !projected.size() && batch_bytes) {
      // Bound both raw and whitened panels, frame copies and private
      // half transforms. Fall back to the planned single-pair tile.
      const auto per_column = projection_column_bytes(a, aux, t.workers);
      const auto limit = batch_bytes / per_column;
      size_t width = x.cols();
      auto end = std::next(it);
      for (; end != order.end() && end->first == atoms; ++end) {
        const auto& q = graph.frame(end->second);
        const auto next = checked_sum(width, q.neighbors.size() + q.energies.size());
        if (next > limit) break;
        width = next;
      }
      if (width > size_t(x.cols())) {
        Step batch(progress, "CC shared projection batch from pair " +
                   std::to_string(pair), peak, disk);
        Matrix joined(a, width);
        Index col = 0;
        for (auto k = it; k != end; ++k) {
          const auto& part = coefficients_[k->second];
          joined.middleCols(col, part.cols()) = part;
          col += part.cols();
        }
        const auto profile_start = profile_begin();
        projected = fit.three_center(joined, Matrix::Identity(a, a), t.workers);
        profile_add(t.profile.raw_transform_seconds, profile_start);
        offset = 0;
        batch.finish();
      }
    }
    if (!cache.empty() && !joint_raw.size() && batch_bytes) {
      // Bound the joint raw panel, virtual panel and merged virtual frame by
      // batch_bytes. Single pairs and domains exceeding the allowance fall
      // back to project_frame below.
      const auto per_column = projection_column_bytes(a, aux, t.workers);
      const auto limit = batch_bytes / per_column;
      Index width = x.cols();
      auto end = std::next(it);
      for (; end != order.end() && end->first == atoms; ++end) {
        const auto& q = graph.frame(end->second);
        const auto next = checked_sum(width, q.neighbors.size() + q.energies.size());
        if (next > limit) break;
        width = next;
      }
      if (end != std::next(it)) {
        Step batch(progress, "CC shared projection batch from pair " +
                   std::to_string(pair), peak, disk);
        std::vector<BatchSlice> slices;
        Index col = 0, virtual_col = 0;
        for (auto k = it; k != end; ++k) {
          const Index n = graph.frame(k->second).neighbors.size();
          const Index count = coefficients_[k->second].cols() - n;
          slices.push_back({k->second, col, virtual_col, n, count});
          col += n + count;
          virtual_col += count;
        }
        const auto profile_start = profile_begin();
        joint_raw = project_batch(cache, graph, coefficients_, slices, aux, fit, t.workers);
        profile_add(t.profile.raw_transform_seconds, profile_start);
        for (const auto& s : slices) joint_col[s.id] = s.offset;
        joint_left = slices.size();
        batch.finish();
      }
    }
    const Index m = x.cols();
    b.rows = source_ ? source_->ao_pairs().size() : whitening.rows();
    const Index n = p.neighbors.size();
    b.cols = source_ ? triangular_size(m) : (p.weak || compact_ri) ? dressing_columns(n, m - n) : m * m;
    b.compact = !source_ && (p.weak || compact_ri);
    b.factors.swap(write_buffer);
    b.factors.resize(b.rows, b.cols);
    // When the full tile fits, rotate the second AO leg before whitening.
    // Each of the two temporary tiles can hold an aux x m² matrix since
    // occupied and virtual frame columns together span at most a AOs.
    const bool compact = !source_ && m <= Index(t.tile);
    Matrix raw;
    const double* borrowed_data = nullptr;
    Index borrowed_stride = 0;
    if (!cache.empty()) {
      const Index col = joint_col[id];
      if (col >= 0) {
        joint_col[id] = -1;
        borrowed_data = joint_raw.data() + col * a;
        borrowed_stride = joint_raw.outerStride();
        ++t.profile.borrowed_panels;
        t.profile.borrowed_bytes += matrix_bytes(aux, m * a);
      } else {
        const auto profile_start = profile_begin();
        raw = project_frame(cache, p, x, fit, aux, t.workers);
        profile_add(t.profile.raw_transform_seconds, profile_start);
      }
    } else if (projected.size()) {
      if (compact) {
        borrowed_data = projected.data() + offset;
        borrowed_stride = projected.outerStride();
        ++t.profile.borrowed_panels;
        t.profile.borrowed_bytes += matrix_bytes(aux, m * a);
      } else {
        const auto profile_start = profile_begin();
        raw.noalias() = whitening * projected.middleCols(offset, m * a);
        profile_add(t.profile.whitening_seconds, profile_start);
      }
      offset += m * a;
    } else {
      if (!source_ && !compact) raw.resize(b.rows, m * a);
      for (Index first = 0; first < m; first += t.tile) {
        Step tile(progress, "CC transform tile " + std::to_string(first / t.tile + 1),
                  peak, disk);
        const Index count = std::min<Index>(t.tile, m - first);
        const Matrix part = x.middleCols(first, count);
        if (source_) {
          // Earlier tiles already supplied the transposed rectangle.
          const Matrix tile = source_->half_transform(part, x.rightCols(m - first), t.workers);
          for (Index i = 0; i < count; ++i)
            b.factors.middleCols(upper_start(first + i, m), m - first - i) =
                tile.middleCols(i * (m - first) + i, m - first - i);
        } else if (compact) {
          const auto profile_start = profile_begin();
          raw = fit.three_center(part, Matrix::Identity(a, a), t.workers);
          profile_add(t.profile.raw_transform_seconds, profile_start);
        } else {
          const auto profile_start = profile_begin();
          const Matrix raw_tile = fit.three_center(part, Matrix::Identity(a, a), t.workers);
          profile_add(t.profile.raw_transform_seconds, profile_start);
          const auto whiten_start = profile_begin();
          raw.middleCols(first * a, count * a).noalias() = whitening * raw_tile;
          profile_add(t.profile.whitening_seconds, whiten_start);
        }
        tile.finish();
      }
    }
    // A borrowed view keeps the batch alive through mixed terms and packing.
    const bool borrowed = borrowed_data != nullptr;
    const double* raw_data = borrowed ? borrowed_data : raw.size() ? raw.data() : x.data();
    const Index raw_rows = borrowed ? aux : raw.rows();
    const Index raw_cols = borrowed ? m * a : raw.cols();
    const Index raw_stride = borrowed ? borrowed_stride : raw.outerStride();
    const RawView raw_view(raw_data, raw_rows, raw_cols, Eigen::OuterStride<>(raw_stride));
    Matrix local;
    if (compact) local.resize(aux, b.cols);
    auto& transformed = compact ? local : b.factors;
    if (!source_ && b.compact) {
      const auto profile_start = profile_begin();
      pack_dressing_factors(p, raw_view, x, transformed, t.workers);
      profile_add(t.profile.packing_seconds, profile_start);
    } else if (!source_) {
      const auto profile_start = profile_begin();
      transform_frame(raw_view, x, transformed, t.workers);
      profile_add(t.profile.frame_transform_seconds, profile_start);
    }
    if (compact) {
      const auto profile_start = profile_begin();
      b.factors.noalias() = whitening * local;
      profile_add(t.profile.whitening_seconds, profile_start);
      // Mixed integrals use (W B)ᵀ (W A) = (Wᵀ W B)ᵀ A. Apply Wᵀ to
      // the smaller pair frame, leaving the much wider AO panel untouched.
      // The identity also holds for a rectangular rank-truncated W.
      if (!p.weak) {
        const Index r = m - n;
        for (auto i : {p.i, p.j}) {
          const Index u = occupied_row(p, i);
          if (b.compact) {
            const Index endpoint = i == p.i ? 0 : 1;
            local.middleCols(endpoint * n, n).noalias() =
                whitening.transpose() * b.factors.middleCols(endpoint * n, n);
            local.middleCols(2 * n + u * r, r).noalias() =
                whitening.transpose() * b.factors.middleCols(2 * n + u * r, r);
          } else {
            local.middleCols(u * m, m).noalias() =
                whitening.transpose() * b.factors.middleCols(u * m, m);
          }
          if (p.i == p.j) break;
        }
      }
    }
    if (!p.weak && id < graph.pairs.size()) {
      const auto profile_start = profile_begin();
      b.cross = mixed_terms(graph, p, x, transformed, raw_view, source_.get(), coefficients_,
                            compact && 2 * n <= raw_view.rows(), b.compact);
      profile_add(t.profile.mixed_seconds, profile_start);
    }
    if (o.mixed_singles_integrals && p.i == p.j && graph.singles(p.i).id == id) {
      const auto profile_start = profile_begin();
      b.singles_linear = mixed_singles(graph, p, x, transformed, raw_view, source_.get(),
                                       coefficients_, b.compact);
      profile_add(t.profile.mixed_seconds, profile_start);
    }
    if (b.compact && !p.weak) {
      local.resize(0, 0);
      raw.resize(0, 0);
    }
    const auto bytes = matrix_bytes(b.rows, b.cols);
    t.integral_bytes = checked_sum(t.integral_bytes, bytes);
    if (volumes_ && bytes > factor_budget) {
      const auto profile_start = profile_begin();
      const size_t chunk = std::min(o.volume_bytes, scratch_io_block_bytes) / sizeof(double);
      for (size_t pos = 0; pos < size_t(b.factors.size()); pos += chunk) {
        const auto count = std::min(chunk, b.factors.size() - pos);
        b.locations.push_back(layout.append(array_bytes<double>(count)));
        volumes_->write(b.locations.back(), 0, b.factors.data() + pos, count);
      }
      profile_add(t.profile.factor_write_seconds, profile_start);
      write_buffer = std::move(b.factors);
    } else if (volumes_) {
      factor_budget -= bytes;
      t.factors.resident += bytes;
      iteration_bytes_ += bytes;
    }
    if (projected.size() && offset == projected.cols()) projected.resize(0, 0);
    if (joint_left && --joint_left == 0) joint_raw.resize(0, 0);
    transform.finish();
    if (domain_step && (std::next(it) == order.end() || std::next(it)->first != atoms)) {
      whitening.resize(0, 0);
      domain_step->finish();
      domain_step.reset();
    }
    status.advance();
  }
  write_buffer.resize(0, 0);
  if (source_) source_->release_cache();
  else coefficients_.clear();
  // Estimate dressing cost once per solve. Weak pairs skip the cubic
  // virtual ladder but still read and dress every factor row.
  const auto cost = [&](size_t id) {
    const auto& p = graph.frame(id);
    const double n = p.neighbors.size(), r = p.energies.size();
    return blocks_[id].rows * r * (n + r) * (p.weak ? n : n + r);
  };
  if (t.workers > 1)
    std::sort(schedule_.begin(), schedule_.end(),
              [&](size_t i, size_t j) { return cost(i) > cost(j); });
  t.volumes = layout.volume_sizes().size();
  t.factors.logical = t.integral_bytes;
  if (!volumes_) t.factors.resident = t.integral_bytes;
  if (ao_stats.disk) {
    const auto before = fit.cache_bytes();
    while (fit.shrink_ao()) {}
    iteration_bytes_ -= before - fit.cache_bytes();
  }
  t.ao = fit.ao_stats();
  report(t);
}

size_t LocalStore::cache_factors(size_t spare, DlpnoCcsdTiming& timing) {
  if (!volumes_ || !timing.factors.automatic) return 0;
  size_t added = 0;
  // Dressing scans each block once per iteration. Prefer costly pairs at
  // the front of the schedule so they can start computing immediately.
  for (auto id : schedule_) {
    auto& b = blocks_[id];
    if (b.factors.size()) continue;
    const auto bytes = matrix_bytes(b.rows, b.cols);
    if (bytes > spare - added) continue;
    b.factors.resize(b.rows, b.cols);
    double* dst = b.factors.data();
    for (const auto& part : b.locations) {
      volumes_->read(part, dst);
      dst += part.size / sizeof(double);
    }
    added += bytes;
  }
  timing.factors.resident += added;
  return added;
}

void LocalStore::read(const LocalBlock& b, size_t& location, size_t& offset,
                      std::vector<double>& buffer) const {
  auto* dst = buffer.data();
  size_t remaining = array_bytes<double>(buffer.size());
  while (remaining) {
    const auto part = b.locations.at(location);
    const auto bytes = std::min(remaining, part.size - offset);
    volumes_->read({part.volume, part.offset + offset, bytes}, dst);
    dst += bytes / sizeof(double);
    remaining -= bytes;
    offset += bytes;
    if (offset == part.size) {
      ++location;
      offset = 0;
    }
  }
}

void LocalStore::bra(const Pair& p, Index row, Matrix& left) const {
  const auto [mu, nu] = source_->ao_pairs()[row];
  const auto& x = coefficients_[p.id];
  left.noalias() = x.row(mu).transpose() * x.row(nu);
  if (mu != nu) left.noalias() += x.row(nu).transpose() * x.row(mu);
}

void LocalStore::report(DlpnoCcsdTiming& timing) const {
  if (!volumes_) return;
  const auto& stats = volumes_->io();
  timing.bytes_read = stats.bytes_read;
  timing.bytes_written = stats.bytes_written;
  timing.io_seconds = stats.seconds;
  timing.factors.read = stats.bytes_read;
  timing.factors.written = stats.bytes_written;
  timing.factors.seconds = stats.seconds;
}

}  // namespace tscf::detail
