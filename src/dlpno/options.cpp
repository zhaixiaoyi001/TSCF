// Local correlation presets for iterative MP2, semicanonical CC preparation,
// strong-pair CCSD and both triples corrections.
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
  if (!o.prepare_cc) return;

  o.set_cc_pair_cutoff(p.pairs);
  // Only explicit user-defined pair thresholds use the capped coarse screen.
  o.t_cut_pairs_mp2 = 0.1 * p.pairs;
  o.t_cut_do_ij = 1e-5;
  o.t_scale_pno_core = 0.01;
  o.orbitals.select_semicore_columns = true;
  o.coarse_fit_scale = 10;
  o.screen_ordered_pairs = false;
  o.classify_coarse_pairs = true;
  o.semicanonical_singles = o.semicanonical_doubles = o.semicanonical_mp2 = true;
  o.t_cut_pno_singles.reset();
  o.spin_summed_pno_density = true;
  o.weak_pairs = DlpnoWeakPairMode::energy_only;
  o.weak_integral_pno_scale = 1;
  o.full_occupied_interactions = true;
}

void apply_pno_preset(DlpnoCcsdOptions& cc, PnoPreset preset) {
  cc.mp2.prepare_cc = true;
  apply_pno_preset(cc.mp2, preset);
  cc.mixed_singles_integrals = false;
  cc.pair_singles_fock = cc.diagonal_pair_dressing = true;
}

void apply_pno_preset(DlpnoCcsdTOptions& t, PnoPreset preset) {
  apply_pno_preset(t.ccsd, preset);
  const auto& prep = t.ccsd.mp2;

  // These apply to the surviving occupied triangles. Only the iterative
  // correction rebuilds the TNO spaces with the strong and weak multipliers.
  t.t_cut_tno_pre = 1e-7;
  t.t_cut_tno = 1e-9;
  t.min_tnos = 9;
  t.max_weak_pairs = 1;
  // Map the weak and strong triples domain scales to the preliminary and
  // refined passes. A later pair-domain override leaves these independent.
  t.t_cut_do_pre = 4 * prep.t_cut_do;
  t.t_cut_do = 2 * prep.t_cut_do;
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
