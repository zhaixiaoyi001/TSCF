// Compile and link the runtime factory and spatial batching API together.
#include <integratorxx/generators/spherical_factory.hpp>
#include <integratorxx/quadratures/radial/treutlerahlrichs.hpp>
#include <integratorxx/batch/spherical_micro_batcher.hpp>

// Exercise exactly the factory overload used by the molecular grid.
int main() {
  using namespace IntegratorXX;
  auto spec = create_pruned_spec(PruningScheme::Robust,
      {RadialQuad::TreutlerAhlrichs, TreutlerAhlrichsRadialTraits(60, 0.8),
       AngularQuad::LebedevLaikov, 302});
  SphericalMicroBatcher<std::vector<std::array<double, 3>>, std::vector<double>>
      batches(512, SphericalGridFactory::generate_grid(spec));
  const auto radial = RadialFactory::generate(RadialQuad::MuraKnowles,
                                               MuraKnowlesRadialTraits(60, 5.2));
  const auto sphere = S2Factory::generate(AngularQuad::LebedevLaikov, 590);
  return batches.nbatches() == 0 || !std::get<0>(batches.cbegin().range()) ||
         radial->npts() != 60 || sphere->npts() != 590;
}
