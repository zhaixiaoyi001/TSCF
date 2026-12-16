// Local correlation presets. Psi4 1.11 varies the pair graph and PNO spaces
// with PNO_CONVERGENCE and uses common triples cutoffs for all four levels.
#include "tscf/dlpno.hpp"

#include <algorithm>
#include <stdexcept>

namespace tscf {
namespace {

struct PnoCutoffs {
  double doi, mkn, mp2_pno, cc_pno, pairs;
};

// Returns the domain and occupation cutoffs for one accuracy level.
PnoCutoffs cutoffs(PnoPreset preset) {
  switch (preset) {
    case PnoPreset::loose: return {2e-2, 1e-3, 1e-7, 1e-6, 1e-3};
    case PnoPreset::normal: return {1e-2, 1e-3, 1e-8, 3.33e-7, 1e-4};
    case PnoPreset::tight: return {5e-3, 1e-3, 1e-9, 1e-7, 1e-5};
    case PnoPreset::very_tight: return {5e-3, 1e-4, 1e-10, 1e-8, 1e-6};
  }
  throw std::invalid_argument("Unknown PNO preset");
}

}  // namespace

DlpnoStorageMode DlpnoCcsdOptions::storage_mode() const {
  if (force_disk && mp2.storage == DlpnoStorageMode::memory)
    throw std::invalid_argument("force_disk conflicts with Storage Memory");
  return force_disk ? DlpnoStorageMode::disk : mp2.storage;
}

DlpnoCcsdOptions::DlpnoCcsdOptions() {
  mp2.prepare_cc = true;
  mp2.t_cut_pairs = mp2.t_cut_pairs_mp2 = 0;
}

void DlpnoMp2Options::set_cc_pair_cutoff(double cutoff) {
  t_cut_pairs = cutoff;
  t_cut_pre = std::min(1e-6, 0.01 * cutoff);
  t_cut_pairs_mp2 = std::min(1e-6, 0.1 * cutoff);
}

void apply_pno_preset(DlpnoMp2Options& o, PnoPreset preset) {
  const auto p = cutoffs(preset);
  o.preset = preset;
  o.retain_all_pnos = false;
  o.t_cut_do = p.doi;
  o.t_cut_mkn = o.integrals.ri ? p.mkn : 0;
  o.t_cut_pno = o.prepare_cc ? p.cc_pno : p.mp2_pno;
  if (o.prepare_cc) {
    o.set_cc_pair_cutoff(p.pairs);
    // ORCA 6.1.1 uses a tenth of TCutPairs for its three CC presets.
    // Keep the capped rule above for explicit user-defined pair thresholds.
    o.t_cut_pairs_mp2 = 0.1 * p.pairs;
  }
}

void apply_pno_preset(DlpnoCcsdTOptions& t, PnoPreset preset) {
  auto& prep = t.ccsd.mp2;
  prep.prepare_cc = true;
  apply_pno_preset(prep, preset);
  prep.t_cut_do_ij = 1e-5;

  // These apply to the surviving occupied triangles. Only the iterative
  // correction rebuilds the TNO spaces with the strong and weak multipliers.
  t.t_cut_tno_pre = 1e-7;
  t.t_cut_tno = 1e-9;
  t.min_tnos = 9;
  t.max_weak_pairs = 1;
  t.t_cut_do_pre = 0.02;
  t.t_cut_do = 0.01;
  t.t_cut_mkn_pre = prep.integrals.ri ? 0.1 : 0;
  t.t_cut_mkn = prep.integrals.ri ? 0.01 : 0;
  t.t_cut_triples_weak = 1e-8;
  t.t_cut_tno_strong_scale = 10;
  t.t_cut_tno_weak_scale = 100;
  const bool iterative = t.mode == DlpnoTriplesMode::iterative;
  t.f_cut_t = iterative ? 1e-3 : 0;
  t.t_cut_iter = iterative ? 1e-5 : 0;
}

}  // namespace tscf
