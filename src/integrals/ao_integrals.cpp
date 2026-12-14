// Prepares and owns shared AO integral data and dispatches
// RHF integral operations.

#include "tscf/integrals.hpp"

#include "basis_data.hpp"
#include "integral_kernels.hpp"
#include "integral_memory.hpp"

#include "common/array_size.hpp"
#include "common/progress_report.hpp"
#include "runtime/execution.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace tscf {
namespace detail {

std::size_t orbital_shell_bytes(const BasisSet& basis) {
  auto bytes = array_bytes<Shell>(basis.shells().capacity());
  for (const auto& shell : basis) {
    bytes = checked_sum(bytes, array_bytes<double>(
        checked_sum(shell.alpha.size(), shell.max_ln_coeff.size())));
    bytes = checked_sum(bytes, array_bytes<Shell::Contraction>(shell.contr.size()));
    for (const auto& contraction : shell.contr)
      bytes = checked_sum(bytes, array_bytes<double>(contraction.coeff.size()));
  }
  return bytes;
}

std::size_t shell_screening_bytes(std::size_t shells, std::size_t primitive_pairs) {
  constexpr auto shell_row_bytes = sizeof(shellpair_list_t::value_type) +
                                 2 * sizeof(shellpair_data_t::value_type) + 2 * sizeof(void*);
  // The partner and primitive vectors grow as screening finds more entries.
  // Allow spare capacity for geometric growth when estimating all pairs.
  constexpr auto shell_pair_bytes = sizeof(libint2::ShellPair) + 2 * sizeof(std::size_t) +
                                  2 * sizeof(shellpair_data_t::value_type::value_type);
  return checked_sum(checked_product(shells, shell_row_bytes), checked_sum(
      checked_product(triangular_size(shells), shell_pair_bytes),
      array_bytes<libint2::ShellPair::PrimPairData>(checked_product(2, primitive_pairs))));
}

}  // namespace detail
namespace {

using detail::array_bytes;
using detail::checked_product;
using detail::checked_sum;
using detail::matrix_bytes;

// Estimates the geometry, basis, effective charges, and ECPs owned by `system`.
std::size_t molecular_system_bytes(const detail::MolecularSystem& system) {
  const auto& basis = system.basis;
  const auto& ecp = basis.ecp;
  auto bytes = detail::orbital_shell_bytes(basis.orbitals);
  bytes = checked_sum(bytes, array_bytes<std::size_t>(basis.orbitals.shell2bf().capacity()));
  bytes = checked_sum(bytes, array_bytes<detail::Atom>(system.molecule.atoms.capacity()));
  bytes = checked_sum(bytes, array_bytes<detail::PointCharges::value_type>(system.point_charges.capacity()));
  bytes = checked_sum(bytes, array_bytes<int>(ecp.core_electrons.capacity()));
  bytes = checked_sum(bytes, array_bytes<std::string>(basis.element_names.capacity()));
  for (const auto& name : basis.element_names) bytes = checked_sum(bytes, name.size());
  bytes = checked_sum(bytes, system.basis_name.size());
  for (int i = 0; i < ecp.potentials.getN(); ++i) {
    bytes = checked_sum(bytes, sizeof(libecpint::ECP) + sizeof(int));
    bytes = checked_sum(bytes, array_bytes<libecpint::GaussianECP>(ecp.potentials.getECP(i).getN()));
  }
  return bytes;
}

// Estimates AO preparation before screening, when every shell pair may survive.
std::size_t ao_preparation_bytes(const detail::MolecularSystem& system) {
  const auto& basis = system.basis.orbitals;
  std::size_t primitives = 0;
  std::size_t primitive_pairs = 0;
  for (const auto& shell : basis) {
    primitives = checked_sum(primitives, shell.nprim());
    primitive_pairs = checked_sum(primitive_pairs, checked_product(primitives, shell.nprim()));
  }
  const auto ao_matrix = matrix_bytes(basis.nbf(), basis.nbf());
  // The one-electron kernels can hold both their result and a returned copy.
  const auto one_electron = checked_product(4, ao_matrix);
  const auto schwarz = checked_sum(checked_product(2, ao_matrix), matrix_bytes(basis.size(), basis.size()));
  auto matrices = std::max(one_electron, schwarz);
  if (system.basis.ecp.potentials.getN() != 0) {
    const auto cartesian = detail::triangular_size(basis.max_l() + 1);
    matrices = std::max(matrices, checked_sum(checked_product(3, ao_matrix),
                        checked_product(3, matrix_bytes(cartesian, cartesian))));
  }
  return checked_sum(molecular_system_bytes(system),
      checked_sum(detail::shell_screening_bytes(basis.size(), primitive_pairs), matrices));
}

}  // namespace

// Keeps engine-specific basis and shell screening data behind
// the public interface.
struct AoIntegrals::Impl {
  detail::MolecularSystem system;
  int threads;
  detail::shellpair_list_t shellpairs;
  detail::shellpair_data_t shellpair_data;
  Matrix overlap;
  Matrix hamiltonian;
  Matrix schwarz;
};

AoIntegrals::AoIntegrals(Molecule molecule, BasisOptions options, int threads,
                         const ProgressCallback& progress) {
  detail::validate_threads(threads);
  detail::initialize_libint();
  const detail::ScopedThreads scope(threads);
  impl_ = std::make_unique<Impl>();
  impl_->system = detail::prepare_molecule(std::move(molecule), options);
  impl_->threads = threads;

  if (progress) progress(MemoryEstimate{MemoryStage::ao_integrals, 0,
      checked_sum(sizeof(Impl), ao_preparation_bytes(impl_->system))});
  const auto& basis = impl_->system.basis;
  std::tie(impl_->shellpairs, impl_->shellpair_data) =
      detail::compute_shellpairs(basis.orbitals, threads, progress);
  impl_->overlap = detail::compute_overlap(basis.orbitals, impl_->shellpairs, threads);
  impl_->hamiltonian = detail::compute_kinetic(basis.orbitals, impl_->shellpairs, threads);
  impl_->hamiltonian += detail::compute_nuclear(basis.orbitals, impl_->shellpairs,
                                                  impl_->system.point_charges, threads);
  if (basis.ecp.potentials.getN() != 0)
    impl_->hamiltonian += detail::compute_ecp_integrals(basis.orbitals, basis.ecp.potentials);
  impl_->schwarz = detail::compute_schwarz(basis.orbitals, threads, progress);
}

AoIntegrals::AoIntegrals(Molecule molecule, BasisOptions basis, int threads, std::ostream* log)
    : AoIntegrals(std::move(molecule), std::move(basis), threads, detail::stream_progress(log)) {}

AoIntegrals::~AoIntegrals() = default;
AoIntegrals::AoIntegrals(AoIntegrals&&) noexcept = default;
AoIntegrals& AoIntegrals::operator=(AoIntegrals&&) noexcept = default;

const Molecule& AoIntegrals::molecule() const { return impl_->system.molecule; }
const std::string& AoIntegrals::basis_name() const { return impl_->system.basis_name; }
const std::string& AoIntegrals::basis_name(int atomic_number) const {
  const auto& names = impl_->system.basis.element_names;
  if (atomic_number <= 0 || static_cast<size_t>(atomic_number) >= names.size() ||
      names[atomic_number].empty())
    throw std::invalid_argument("No basis assigned to atomic number " + std::to_string(atomic_number));
  return names[atomic_number];
}
const libint2::BasisSet& AoIntegrals::basis() const { return impl_->system.basis.orbitals; }
const std::vector<int>& AoIntegrals::ecp_core_electrons() const {
  return impl_->system.basis.ecp.core_electrons;
}
int AoIntegrals::electron_count() const { return impl_->system.electron_count; }
double AoIntegrals::nuclear_repulsion() const { return impl_->system.nuclear_repulsion; }
int AoIntegrals::threads() const { return impl_->threads; }

std::size_t AoIntegrals::retained_memory_bytes() const {
  auto bytes = checked_sum(sizeof(Impl), molecular_system_bytes(impl_->system));
  bytes = checked_sum(bytes, array_bytes<double>(checked_sum(impl_->overlap.size(),
      checked_sum(impl_->hamiltonian.size(), impl_->schwarz.size()))));
  bytes = checked_sum(bytes, array_bytes<void*>(impl_->shellpairs.bucket_count()));
  for (const auto& row : impl_->shellpairs) {
    bytes = checked_sum(bytes, sizeof(row) + sizeof(void*));
    bytes = checked_sum(bytes, array_bytes<std::size_t>(row.second.capacity()));
  }
  using PairRow = detail::shellpair_data_t::value_type;
  bytes = checked_sum(bytes, array_bytes<PairRow>(impl_->shellpair_data.capacity()));
  for (const auto& row : impl_->shellpair_data) {
    bytes = checked_sum(bytes, array_bytes<PairRow::value_type>(row.capacity()));
    for (const auto& pair : row) {
      bytes = checked_sum(bytes, sizeof(libint2::ShellPair));
      bytes = checked_sum(bytes, array_bytes<libint2::ShellPair::PrimPairData>(pair->primpairs.capacity()));
    }
  }
  return bytes;
}

std::array<Matrix, 3> AoIntegrals::position() const {
  return detail::compute_position(basis(), impl_->shellpairs, threads());
}

const Matrix& AoIntegrals::overlap() const { return impl_->overlap; }
const Matrix& AoIntegrals::core_hamiltonian() const { return impl_->hamiltonian; }
const Matrix& AoIntegrals::schwarz_bounds() const { return impl_->schwarz; }

Matrix AoIntegrals::sad_guess(const ProgressCallback& progress) const {
  const detail::ScopedThreads scope(threads());
  return detail::compute_sad_guess(molecule().atoms, basis(), impl_->system.basis.ecp,
                                   threads(), progress);
}

Matrix AoIntegrals::sad_guess(std::ostream* log) const {
  return sad_guess(detail::stream_progress(log));
}

Matrix AoIntegrals::rhf_fock_contribution(const Matrix& density, double precision,
                                          const ProgressCallback& progress) const {
  return direct_fock(density, precision, threads(), false, progress);
}

Matrix AoIntegrals::rhf_exchange_contribution(const Matrix& density, double precision, int workers,
                                              const ProgressCallback& progress) const {
  return direct_fock(density, precision, workers, true, progress);
}

Matrix AoIntegrals::direct_fock(const Matrix& density, double precision, int workers,
                                bool exchange_only, const ProgressCallback& progress) const {
  detail::validate_threads(workers);
  if (density.rows() != overlap().rows() || density.cols() != overlap().cols() ||
      !density.allFinite())
    throw std::invalid_argument("Fock density must be finite and match the AO basis");
  if (!std::isfinite(precision) || precision <= 0.0)
    throw std::invalid_argument("Fock precision must be finite and positive");
  const detail::ScopedThreads scope(workers);
  return detail::compute_2body_fock(basis(), density, impl_->shellpairs,
                                    impl_->shellpair_data, precision, schwarz_bounds(),
                                    workers, progress, exchange_only);
}

Matrix AoIntegrals::rhf_fock_contribution(const Matrix& density, double precision,
                                          std::ostream* log) const {
  return rhf_fock_contribution(density, precision, detail::stream_progress(log));
}

}  // namespace tscf
