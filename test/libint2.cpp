// Exercises the configured Libint2 kernel limits on shells at distinct centers.
#include <libint2.hpp>

#if !LIBINT2_CONSTEXPR_STATICS
#include <libint2/statics_definition.h>
#endif

#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>

namespace {

constexpr int angular_momentum = TSCF_LIBINT2_MAX_AM;
constexpr int max_derivative_order = TSCF_LIBINT2_DERIVATIVE_ORDER;

// Computes one shell block and checks its derivative count and integral values.
template <typename... Shells>
bool check_block(const char* label, libint2::Operator oper, libint2::BraKet braket,
                 int order, const Shells&... shells) {
  using libint2::Operator;
  const int limit = !order && (braket == libint2::BraKet::xs_xs || braket == libint2::BraKet::xs_xx)
                        ? TSCF_RI_MAX_AM : angular_momentum;
  libint2::Engine engine(oper, 1, limit, order, 1e-16, {}, braket);
  if (oper == Operator::nuclear) {
    using Charges = libint2::operator_traits<Operator::nuclear>::oper_params_type;
    engine.set_params(Charges{{1.0, {0.1, 0.3, -0.2}}});
  }

  const auto& block = engine.compute(shells...);
  const auto centers = sizeof...(shells) + (oper == Operator::nuclear ? 1 : 0);
  const auto elements = (shells.size() * ...);
  bool nonzero = false;
  bool finite = true;
  for (const auto* buffer : block) {
    if (!buffer) continue;
    for (std::size_t i = 0; i < elements; ++i) {
      finite = finite && std::isfinite(buffer[i]);
      nonzero = nonzero || buffer[i] != 0.0;
    }
  }
  if (block.size() == libint2::num_geometrical_derivatives(centers, order) && finite && nonzero) {
    return true;
  }
  std::cerr << label << " integrals failed at angular momentum " << angular_momentum
            << " and derivative order " << order << '\n';
  return false;
}

}  // namespace

// Returns failure for any missing or invalid integral block at the configured limits.
int main() try {
  using libint2::BraKet;
  using libint2::Operator;
  using libint2::Shell;
  const Shell a{{0.8}, {{angular_momentum, true, {1.0}}}, {0.0, 0.0, 0.0}};
  const Shell b{{0.7}, {{angular_momentum, true, {1.0}}}, {0.3, 0.1, 0.2}};
  const Shell c{{0.6}, {{angular_momentum, true, {1.0}}}, {0.2, -0.2, 0.3}};
  const Shell d{{0.5}, {{angular_momentum, true, {1.0}}}, {-0.1, 0.3, 0.1}};
  libint2::initialize();
  const Shell fit{{0.8}, {{TSCF_RI_MAX_AM, true, {1.0}}}, {0.0, 0.0, 0.0}};
  const Shell fit2{{0.7}, {{TSCF_RI_MAX_AM, true, {1.0}}}, {0.3, 0.1, 0.2}};
  for (int order = 0; order <= max_derivative_order; ++order) {
    if (!check_block("overlap", Operator::overlap, BraKet::x_x, order, a, b) ||
        !check_block("kinetic", Operator::kinetic, BraKet::x_x, order, a, b) ||
        !check_block("nuclear", Operator::nuclear, BraKet::x_x, order, a, b) ||
        !check_block("two-center Coulomb", Operator::coulomb, BraKet::xs_xs, order, order ? a : fit, order ? b : fit2) ||
        !check_block("three-center Coulomb", Operator::coulomb, BraKet::xs_xx, order, order ? a : fit, b, c) ||
        !check_block("four-center Coulomb", Operator::coulomb, BraKet::xx_xx, order, a, b, c, d)) {
      return 1;
    }
  }
  libint2::finalize();
  return 0;
} catch (const std::exception& error) {
  std::cerr << "Unable to compute Libint2 integrals: " << error.what() << '\n';
  return 1;
}
