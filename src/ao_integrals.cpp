#include "tscf/integrals.hpp"

#include "basis_data.hpp"
#include "integral_kernels.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace tscf {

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
const Matrix& AoIntegrals::overlap() const { return impl_->overlap; }
const Matrix& AoIntegrals::core_hamiltonian() const { return impl_->hamiltonian; }
const Matrix& AoIntegrals::schwarz_bounds() const { return impl_->schwarz; }

Matrix AoIntegrals::sad_guess(const ProgressCallback& progress) const {
  const detail::ScopedThreads scope(threads());
  return detail::compute_sad_guess(molecule().atoms, basis(), impl_->system.basis.ecp,
                                   threads(), progress);
}

Matrix AoIntegrals::rhf_fock_contribution(const Matrix& density, double precision,
                                          const ProgressCallback& progress) const {
  if (density.rows() != overlap().rows() || density.cols() != overlap().cols() ||
      !density.allFinite())
    throw std::invalid_argument("Fock density must be finite and match the AO basis");
  if (!std::isfinite(precision) || precision <= 0.0)
    throw std::invalid_argument("Fock precision must be finite and positive");
  const detail::ScopedThreads scope(threads());
  return detail::compute_2body_fock(basis(), density, impl_->shellpairs,
                                    impl_->shellpair_data, precision, schwarz_bounds(),
                                    threads(), progress);
}

}  // namespace tscf
