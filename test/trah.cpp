// Mathematical and switching regressions for restricted TRAH.
#include "rhf/trah.hpp"
#include <cmath>
#include <stdexcept>

namespace {
using namespace tscf;
using namespace tscf::detail;

// Reports a failed numerical invariant to CTest.
void check(bool valid, const char* name) {
  if (!valid) throw std::runtime_error(name);
}

// Runs the trend monitor until its first trigger on a synthetic norm history.
template<class Trace>
void trace(Trace norm, int expected, std::string_view reason = {}) {
  Trend trend;
  ScfIteration e{};
  for (int i = 2; i <= 40; ++i) {
    e.iteration = i;
    e.gradient_norm = norm(i);
    auto trigger = trend.observe(e, {});
    if (trigger.empty()) continue;
    check(expected == i && trigger == reason, "incorrect AutoTRAH trigger");
    return;
  }
  check(!expected, "missing AutoTRAH trigger");
}

// Differentiates a quadratic density functional in a rotating MO frame.
void derivatives() {
  Matrix h = Matrix::Random(5, 5), b = Matrix::Random(5, 5);
  h = (h + h.transpose()).eval();
  b = (b + b.transpose()).eval();
  auto response = [&](const Matrix& d) -> Matrix { return b * d * b; };
  const Matrix c = Matrix::Identity(5, 5), x = Matrix::Random(3, 2);
  const Matrix f = h + response(c.leftCols(2) * c.leftCols(2).transpose());
  auto evaluate = [&](double t, Matrix& gradient) {
    double angle;
    Matrix u = rotate_frame(c, t * x, angle);
    check(angle > 0 && angle <= std::abs(t) * x.norm(), "principal angle");
    check((u.transpose() * u - c).norm() < 1e-12, "exponential orthogonality");
    Matrix d = u.leftCols(2) * u.leftCols(2).transpose();
    Matrix physical = h + response(d);
    gradient = orbital_gradient(u.transpose() * physical * u, 2);
    return d.cwiseProduct(h + physical).sum();
  };
  // Check a finite low-rank update on a rectangular AO frame.
  double angle;
  const Matrix frame = Matrix::Random(7, 5);
  const Matrix rotated = rotate_frame(frame, x, angle);
  check(rotated.isApprox(frame * rotate_frame(c, x, angle), 1e-12), "rectangular rotation");
  const Matrix zero = Matrix::Zero(3, 2);
  check(rotate_frame(frame, zero, angle) == frame && angle == 0, "zero rotation");
  Matrix plus, minus;
  const double t = 1e-5;
  double derivative = (evaluate(t, plus) - evaluate(-t, minus)) / (2 * t);
  check(std::abs(derivative - orbital_gradient(f, 2).cwiseProduct(x).sum()) < 1e-8, "gradient");
  check(((plus - minus) / (2 * t) - orbital_action(f, c, x,
      [&](const Matrix& d, const Matrix&) { return response(d); })).norm() < 1e-8, "action");
}

// Compares an interior solve, a boundary root and an orthogonal negative mode.
void roots() {
  Matrix h(2, 2), g(2, 1);
  h << 4, 1, 1, 3;
  g << 1, 0;
  DavidsonSpace space;
  int calls = 0;
  auto solve = [&](double radius) {
    return davidson(g, h.diagonal(), radius, [&](const Matrix& x) -> Matrix { ++calls; return h * x; }, space, .08);
  };
  check((h * solve(1).x + g).norm() < 1e-7, "interior");
  const int before = calls;
  auto step = solve(.1);
  check(calls == before, "radius retry repeated Hessian actions");
  check(std::abs(step.x.norm() - .1) < 1e-12 && step.decrease > 0, "boundary");
  space.size = 0;
  h << 4, 0, 0, -2;
  step = solve(.5);
  check(std::abs(step.x.norm() - .5) < 1e-12 && std::abs(step.x(0) + 1./6) < 1e-10,
        "negative curvature");
}
// Force a thick restart with an ill-conditioned diagonal model and a
// deliberately uninformative preconditioner. Check the retained model energy.
void restart() {
  const Matrix g = Matrix::Constant(40, 1, .001);
  const Matrix d = Eigen::VectorXd::LinSpaced(40, 0., 1.);
  int calls = 0;
  auto action = [&](const Matrix& x) -> Matrix {
    ++calls;
    return (x.array() * (d.array() * 10).exp()).matrix();
  };
  DavidsonSpace space;
  const auto step = davidson(g, Matrix::Ones(40, 1), .3, action, space, .08);
  check(calls > 20 && calls <= 30, "Davidson microiteration cap");
  const Matrix model = g + .5 * action(step.x);
  check(step.decrease > 0 && step.x.norm() <= .3 &&
        std::abs(step.decrease + model.cwiseProduct(step.x).sum()) < 1e-12,
        "Davidson restart");
}
}  // namespace

// Exercises the default confirmation counts and all local model checks.
int main() {
  trace([](int i) { return std::pow(.6, i); }, 0);
  trace([](int i) { return std::pow(.96, i); }, 22, "slow convergence");
  trace([](int) { return 1.; }, 22, "slow convergence");
  trace([](int i) { return 1. + i % 2; }, 16, "oscillation");
  trace([](int i) { return (1. + i % 2) * std::pow(.7, i); }, 0);
  trace([](int i) { return std::pow(1.5, i); }, 16, "divergence");
  trace([](int i) { return i == 16 ? 1. : std::pow(.5, i); }, 0);
  trace([](int i) { return std::pow(1e-10, i); }, 0);
  Trend lag;
  RhfOptions options;
  options.criteria.emplace();
  ScfIteration event{};
  event.changes.emplace();
  event.changes->max_density = 1e-4;
  event.changes->rms_density = 1e-5;
  event.gradient_norm = 1e-8;
  for (int i = 2; i <= 25; ++i) {
    event.iteration = i;
    check(lag.observe(event, options).empty() == (i < 25), "bounded density lag");
  }
  derivatives();
  roots();
  restart();
}
