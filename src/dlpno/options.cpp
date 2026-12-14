// Independent MP2 and CC preparation presets. Only preset-controlled
// parameters change, so explicit overrides follow input order.
#include "tscf/dlpno.hpp"

namespace tscf {

void apply_pno_preset(DlpnoMp2Options& o, PnoPreset preset) {
  o.preset = preset;
  o.retain_all_pnos = false;
  const bool loose = preset == PnoPreset::loose, tight = preset == PnoPreset::tight;
  o.t_cut_do = loose ? 0.02 : tight ? 0.005 : 0.01;
  o.t_cut_mkn = o.integrals.ri ? 1e-3 : 0;
  if (o.prepare_cc) {
    o.t_cut_pairs = loose ? 1e-3 : tight ? 1e-5 : 1e-4;
    o.t_cut_pno = loose ? 1e-6 : tight ? 1e-7 : 3.33e-7;
  } else {
    o.t_cut_pno = loose ? 1e-7 : tight ? 1e-9 : 1e-8;
  }
}

}  // namespace tscf
