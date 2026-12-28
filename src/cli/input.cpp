// Parses the single-point .inp format and applies %mem while building a Job.

#include "input.hpp"

#include "memory_limit.hpp"

#include "runtime/execution.hpp"

#include <libint2/atom.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace tscf::cli {
namespace {

// Tests for whitespace with the unsigned character range
// required by std::isspace.
bool whitespace(char ch) { return std::isspace(static_cast<unsigned char>(ch)) != 0; }

// Consumes %mem and converts positive MB or GB input to bytes using
// powers of 1024.
std::size_t read_memory(Input& input) {
  input.require("%mem with a positive integer followed by MB or GB");
  const auto tokens = words(input.line);
  constexpr auto description = "expected %mem with a positive integer followed by MB or GB";
  if (tokens.size() != 2 || lowercase(tokens[0]) != "%mem" || tokens[1].size() < 3)
    input.fail(description);
  const auto unit = lowercase(tokens[1].substr(tokens[1].size() - 2));
  if (unit != "mb" && unit != "gb") input.fail(description);
  constexpr std::size_t megabyte = 1024 * 1024;
  const auto scale = unit == "gb" ? megabyte * 1024 : megabyte;
  const auto value = parse_integer<std::size_t>(
      input, std::string_view(tokens[1]).substr(0, tokens[1].size() - 2), description);
  if (value == 0 || value > std::numeric_limits<std::size_t>::max() / scale)
    input.fail(description);
  return value * scale;
}

// Consumes the charge and positive multiplicity record into `molecule`.
void read_charge_and_multiplicity(Input& input, Molecule& molecule) {
  const auto tokens = words(input.line);
  if (tokens.size() != 2) input.fail("expected charge and multiplicity as two integers");
  molecule.charge = parse_integer<int>(input, tokens[0], "expected integer charge");
  molecule.multiplicity = parse_integer<int>(input, tokens[1], "expected positive multiplicity");
  if (molecule.multiplicity < 1) input.fail("expected positive multiplicity");
}

// Splits a basis or ECP record while preserving spaces inside quoted paths and
// decoding escaped quotes and backslashes within them.
std::vector<std::string> ecp_tokens(const Input& input, std::string_view text) {
  std::vector<std::string> tokens;
  size_t i = 0;
  while (i < text.size()) {
    if (whitespace(text[i])) {
      ++i;
      continue;
    }
    std::string token;
    bool quoted = false;
    while (i < text.size() && (quoted || !whitespace(text[i]))) {
      const char ch = text[i++];
      if (ch == '"') {
        quoted = !quoted;
      } else if (quoted && ch == '\\' && i < text.size() &&
                 (text[i] == '"' || text[i] == '\\')) {
        token += text[i++];
      } else {
        token += ch;
      }
    }
    if (quoted) input.fail("unterminated quoted name");
    tokens.push_back(std::move(token));
  }
  return tokens;
}

// Applies the DIIS convergence controls in ORCA 7.0 table 2.33. A preset
// replaces previous threshold overrides but leaves the iteration cap alone.
void set_scf_preset(const Input& input, Job& job, std::string name) {
  if (has_scf_suffix(name)) name.resize(name.size() - 3);
  if (name == "medium") name = "normal";
  struct Preset {
    const char* name;
    ScfCriteria criteria;
  };
  // Name, TolE, TolRMSP, TolMaxP, TolErr, TolG, TolX.
  static constexpr Preset presets[] = {
      {"Sloppy",     {3e-5,  1e-5,  1e-4,  1e-4,  3e-4, 3e-4}},
      {"Loose",      {1e-5,  1e-4,  1e-3,  5e-4,  1e-4, 1e-4}},
      {"Normal",     {}},
      {"Strong",     {3e-7,  1e-7,  3e-6,  3e-6,  2e-5, 2e-5}},
      {"Tight",      {1e-8,  5e-9,  1e-7,  5e-7,  1e-5, 1e-5}},
      {"VeryTight",  {1e-9,  1e-9,  1e-8,  1e-8,  2e-6, 2e-6}},
      {"ExtraTight", {1e-10, 1e-10, 1e-9,  1e-9,  2e-7, 2e-7}},
      {"Extreme",    {1e-14, 1e-14, 1e-14, 1e-14, 1e-9, 1e-9}},
  };
  for (const auto& preset : presets) {
    if (name == lowercase(preset.name)) {
      job.scf_preset = preset.name;
      job.rhf.criteria = preset.criteria;
      return;
    }
  }
  input.fail("unknown SCF convergence preset '" + name + "'");
}

// Reads finite SCF thresholds. Only SThreshold allows zero.
double scf_tolerance(const Input& input, const std::string& key, const std::string& value) {
  std::istringstream stream(value);
  stream.imbue(std::locale::classic());
  double x;
  const bool absolute = key == "sthreshold";
  const bool valid = (stream >> x) && stream.eof() && std::isfinite(x);
  if (key == "diffsthresh") {
    if (!valid || (x != -1 && x <= 0))
      input.fail("expected -1 or a positive finite DiffSThresh");
    return x;
  }
  if (!valid || (absolute ? x < 0 : x <= 0))
    input.fail(absolute ? "expected a nonnegative finite SThreshold"
                        : "expected a positive finite SCF threshold for " + key);
  return x;
}

// Reads ordered settings on the opening line or subsequent lines, accepting
// TSCF's %end and ORCA's end. Report malformed settings at their source line.
void read_scf(Input& input, Job& job) {
  std::string line = input.line.substr(4);
  bool seen = false;
  for (;;) {
    // Keep '=' as a token so that only a single separator between the
    // option and its value is accepted, regardless of surrounding spaces.
    std::string record;
    for (char ch : line) {
      if (ch == '#') break;
      if (ch == '=') record += " = ";
      else record += ch;
    }
    const auto tokens = words(lowercase(std::move(record)));
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto& key = tokens[i];
      if (key == "%end" || key == "end") {
        if (i + 1 != tokens.size()) input.fail("unexpected text following SCF block terminator");
        if (!seen) input.fail("%SCF block requires an option");
        return;
      }
      seen = true;
      if (has_scf_suffix(key)) {
        set_scf_preset(input, job, key);
        continue;
      }
      ++i;
      if (i < tokens.size() && tokens[i] == "=") ++i;
      if (i == tokens.size() || tokens[i] == "=" || tokens[i] == "end" || tokens[i] == "%end")
        input.fail("expected a value for SCF option '" + key + "'");
      const auto& value = tokens[i];
      auto& c = *job.rhf.criteria;
      auto& o = job.rhf.orthogonalization;
      if (key == "orthogonalization") {
        using Method = OrthogonalizationMethod;
        if (value == "auto") o.method = Method::automatic;
        else if (value == "symmetric") o.method = Method::symmetric;
        else if (value == "canonical") o.method = Method::canonical;
        else if (value == "partialcholesky") o.method = Method::partial_cholesky;
        else input.fail("unknown orthogonalization method '" + value + "'");
      } else if (key == "sthreshold") {
        o.s_threshold = scf_tolerance(input, key, value);
      } else if (key == "diffsthresh") {
        o.diff_s_thresh = scf_tolerance(input, key, value);
      } else if (key == "maxcondition") {
        o.max_condition = scf_tolerance(input, key, value);
        if (o.max_condition <= 1) input.fail("MaxCondition must exceed 1");
      } else if (key == "choleskythreshold") {
        o.cholesky_threshold = scf_tolerance(input, key, value);
      } else if (key == "orthogonalitytol") {
        o.orthogonality_tol = scf_tolerance(input, key, value);
      } else if (key == "convergence") {
        set_scf_preset(input, job, value);
      } else if (key == "optimizer") {
        if (value == "auto") job.rhf.optimizer = ScfOptimizer::automatic;
        else if (value == "diis") job.rhf.optimizer = ScfOptimizer::diis;
        else if (value == "trah") job.rhf.optimizer = ScfOptimizer::trah;
        else input.fail("SCF Optimizer must be Auto, DIIS or TRAH");
      } else if (key == "autotrahiter" || key == "autotrahninter") {
        const int n = parse_integer<int>(input, value, "Expected integer AutoTRAH setting");
        if (n < (key == "autotrahiter" ? 1 : 2)) input.fail("Invalid " + key);
        (key == "autotrahiter" ? job.rhf.auto_trah_iter : job.rhf.auto_trah_ninter) = n;
      } else if (key == "autotrahtol") {
        job.rhf.auto_trah_tol = scf_tolerance(input, key, value);
      } else if (key == "maxiter") {
        constexpr auto message = "SCF MaxIter must be a positive integer";
        job.rhf.max_iterations = parse_integer<int>(input, value, message);
        if (job.rhf.max_iterations < 1) input.fail(message);
      } else if (key == "convcheckmode") {
        constexpr auto message = "Only ConvCheckMode 0 is supported (all six SCF checks)";
        if (parse_integer<int>(input, value, message) != 0) input.fail(message);
      } else if (key == "tole") {
        c.tol_e = scf_tolerance(input, key, value);
      } else if (key == "tolrmsp") {
        c.tol_rms_p = scf_tolerance(input, key, value);
      } else if (key == "tolmaxp") {
        c.tol_max_p = scf_tolerance(input, key, value);
      } else if (key == "tolerr") {
        c.tol_err = scf_tolerance(input, key, value);
      } else if (key == "tolg") {
        c.tol_g = scf_tolerance(input, key, value);
      } else if (key == "tolx") {
        c.tol_x = scf_tolerance(input, key, value);
      } else {
        input.fail("unknown SCF option '" + key + "'");
      }
    }
    if (!input.next() || (!input.line.empty() && input.line.front() == '%' &&
                          lowercase(input.line.substr(0, 4)) != "%end"))
      input.fail("expected %end or end for %SCF block");
    line = input.line;
  }
}

// Consumes %mp2 contents through %end and applies core and density options.
void read_mp2_options(Input& input, Mp2Options& options) {
  bool seen_core_mode = false;
  bool seen_option = false;
  while (input.next()) {
    const auto tokens = words(input.line);
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto token = lowercase(tokens[i]);
      if (token == "%end") {
        if (i + 1 != tokens.size()) input.fail("unexpected text following %end");
        if (!seen_option) input.fail("%mp2 block requires an option");
        return;
      }
      seen_option = true;
      if (token == "full" || token == "frozen-core") {
        if (seen_core_mode) input.fail("duplicate or conflicting MP2 core mode");
        options.frozen_core = token == "frozen-core";
        seen_core_mode = true;
      } else if (token == "natural-orbitals") {
        if (options.compute_density) input.fail("duplicate MP2 natural-orbitals option");
        options.compute_density = true;
      } else {
        input.fail("unknown MP2 option '" + tokens[i] + "' (blocks end with %end)");
      }
    }
  }
  input.fail("expected %end for %mp2 block");
}

// Applies the preset to the complete method so the CC equations and triples
// domains agree with the selected pair thresholds.
void set_local_preset(Job& job, PnoPreset preset) {
  auto& cc = job.local.ccsd;
  if (job.local_triples) apply_pno_preset(job.local, preset);
  else if (cc.mp2.prepare_cc) apply_pno_preset(cc, preset);
  else apply_pno_preset(cc.mp2, preset);
}

// Reads one directive per line. Resolve CC overrides after the final preset
// so both dependent screens use the effective pair cutoff, including zero.
void read_local(Input& input, Job& job) {
  auto& triples = job.local;
  const bool iterative = job.local_triples && triples.mode == DlpnoTriplesMode::iterative;
  auto& cc = triples.ccsd;
  auto& o = cc.mp2;
  auto& loc = o.orbitals;
  std::optional<double> pairs, coarse, pre, pno, doi, mkn, do_ij, core_scale;
  std::optional<double> triples_do, triples_do_pre, triples_mkn, triples_mkn_pre;
  std::optional<double> tno, tno_pre, triples_weak, strong_scale, weak_scale, f_cut_t, cut_iter;
  std::optional<int> min_tnos, max_weak_pairs;
  while (input.next()) {
    const auto t = words(lowercase(input.line));
    if (t.empty()) continue;
    const auto& key = t[0];
    if (t.size() == 1) {
      if (key == "%end") {
        if (min_tnos) triples.min_tnos = *min_tnos;
        if (max_weak_pairs) triples.max_weak_pairs = *max_weak_pairs;
        if (tno) triples.t_cut_tno = *tno;
        if (tno_pre) triples.t_cut_tno_pre = *tno_pre;
        if (strong_scale) triples.t_cut_tno_strong_scale = *strong_scale;
        if (weak_scale) triples.t_cut_tno_weak_scale = *weak_scale;
        if (f_cut_t) triples.f_cut_t = *f_cut_t;
        if (cut_iter) triples.t_cut_iter = *cut_iter;
        if (triples_weak) triples.t_cut_triples_weak = *triples_weak;
        if (triples_mkn) triples.t_cut_mkn = *triples_mkn;
        if (triples_mkn_pre) triples.t_cut_mkn_pre = *triples_mkn_pre;
        if (triples_do) triples.t_cut_do = *triples_do;
        if (triples_do_pre) triples.t_cut_do_pre = *triples_do_pre;
        if (core_scale) o.t_scale_pno_core = *core_scale;
        if (do_ij) o.t_cut_do_ij = *do_ij;
        if (pairs) o.set_cc_pair_cutoff(*pairs);
        if (coarse) o.t_cut_pairs_mp2 = *coarse;
        if (pre) o.t_cut_pre = *pre;
        if (pno) {
          o.t_cut_pno = *pno;
          o.retain_all_pnos = *pno == 0;
        }
        if (doi) o.t_cut_do = *doi;
        if (mkn) o.t_cut_mkn = *mkn;
        return;
      }
      if (key == "loosepno") set_local_preset(job, PnoPreset::loose);
      else if (key == "normalpno") set_local_preset(job, PnoPreset::normal);
      else if (key == "tightpno") set_local_preset(job, PnoPreset::tight);
      else if (key == "verytightpno") set_local_preset(job, PnoPreset::very_tight);
      else input.fail("unknown or incomplete DLPNO setting " + key);
      // Standalone MP2 retains its input-order preset semantics.
      if (!o.prepare_cc) pno = doi = mkn = std::nullopt;
      continue;
    }
    if (t.size() != 2) input.fail("expected a DLPNO keyword and value");
    const auto& value = t[1];
    if (key == "storage") {
      if (value == "auto") o.storage = DlpnoStorageMode::automatic;
      else if (value == "memory") o.storage = DlpnoStorageMode::memory;
      else if (value == "disk") o.storage = DlpnoStorageMode::disk;
      else input.fail("Storage expects Auto, Memory or Disk");
    } else if (key == "ccfactorlayout") {
      if (!o.prepare_cc) input.fail("CCFactorLayout requires a local CC method");
      if (value == "auto") cc.factor_layout = DlpnoCcFactorLayout::automatic;
      else if (value == "dense" || value == "compact") {
        if (!o.integrals.ri) input.fail("CCFactorLayout requires an RI- method");
        cc.factor_layout = value == "dense" ? DlpnoCcFactorLayout::dense :
                                              DlpnoCcFactorLayout::compact;
      } else input.fail("CCFactorLayout expects Auto, Dense or Compact");
    } else if (job.local_triples && (key == "mintnos" || key == "triplesmaxweakpairs")) {
      const int n = parse_integer<int>(input, value, "expected an integer triples setting");
      if (key == "mintnos") {
        if (n < 1) input.fail("MinTNOs must be positive");
        min_tnos = n;
      } else {
        if (n < 0 || n > 3) input.fail("TriplesMaxWeakPairs must be between 0 and 3");
        max_weak_pairs = n;
      }
    } else if (job.local_triples && key == "autotriplespre") {
      if (value != "true" && value != "false") input.fail("expected true or false");
      triples.auto_triples_pre = value == "true";
    } else if (key == "localize" || key == "finegrid") {
      if (value != "true" && value != "false") input.fail("expected true or false");
      (key == "localize" ? loc.localize : o.fine_grid) = value == "true";
    } else if (key == "locoptimizer") {
      if (value == "auto") loc.optimizer = LocOptimizer::automatic;
      else if (value == "jacobi") loc.optimizer = LocOptimizer::jacobi;
      else if (value == "trustregion") loc.optimizer = LocOptimizer::trust_region;
      else input.fail("expected LocOptimizer Auto, Jacobi or TrustRegion");
    } else if (key == "locmet") {
      if (value != "fb") input.fail("only LocMet FB is supported");
    } else if (key == "locmaxiter" || key == "maxiter" ||
               (o.prepare_cc && key == "ccmaxiter") || (iterative && key == "triplesmaxiter")) {
      const int n = parse_integer<int>(input, value, "expected a positive iteration limit");
      if (n < 1) input.fail("expected a positive iteration limit");
      if (key == "triplesmaxiter") triples.max_iterations = n;
      else if (key == "ccmaxiter") cc.max_iterations = n;
      else if (key == "locmaxiter") loc.loc_max_iter = n;
      else o.max_iterations = n;
    } else {
      double x;
      std::istringstream field(value);
      if (!(field >> x) || !field.eof() || !std::isfinite(x) || x < 0)
        input.fail("expected a finite nonnegative value for " + key);
      if (iterative && key == "tcuttnostrongscale" && x > 0) strong_scale = x;
      else if (iterative && key == "tcuttnoweakscale" && x > 0) weak_scale = x;
      else if (iterative && key == "fcutt") f_cut_t = x;
      else if (iterative && key == "tcutiter") cut_iter = x;
      else if (iterative && key == "triplesenergytol" && x > 0) triples.energy_convergence = x;
      else if (iterative && key == "triplesresidualtol" && x > 0) triples.residual_convergence = x;
      else if (job.local_triples && key == "tcuttno") tno = x;
      else if (job.local_triples && key == "tcuttnopre") tno_pre = x;
      else if (job.local_triples && key == "tcutdotriples") triples_do = x;
      else if (job.local_triples && key == "tcutdotriplespre") triples_do_pre = x;
      else if (job.local_triples && key == "tcuttriplesweak") triples_weak = x;
      else if (job.local_triples && (key == "tcutmkntriples" || key == "tcutmkntriplespre")) {
        if (!o.integrals.ri) input.fail("TCutMKNTriples requires an RI- method");
        (key == "tcutmkntriples" ? triples_mkn : triples_mkn_pre) = x;
      } else if (key == "tcutpno") pno = x;
      else if (o.prepare_cc && key == "tscalepnocore") {
        if (!(x > 0 && x <= 1)) input.fail("TScalePNOCore must be in (0, 1]");
        core_scale = x;
      }
      else if (key == "tcutdo") doi = x;
      else if (o.prepare_cc && key == "tcutpairs") pairs = x;
      else if (o.prepare_cc && key == "tcutpairsmp2") coarse = x;
      else if (o.prepare_cc && key == "ccenergytol" && x > 0) cc.energy_convergence = x;
      else if (o.prepare_cc && key == "ccr1tol" && x > 0) cc.r1_convergence = x;
      else if (o.prepare_cc && key == "ccr2tol" && x > 0) cc.r2_convergence = x;
      else if (key == "tcutdoij") do_ij = x;
      else if (key == "tcutpre") pre = x;
      else if (key == "tcutdopre") o.t_cut_do_pre = x;
      else if (key == "tcutmkn") {
        if (!o.integrals.ri) input.fail("TCutMKN requires an RI- method");
        mkn = x;
      } else if (key == "paonormthresh") loc.pao_norm_thresh = x;
      else if (key == "paooverlapthresh" && x > 0) loc.pao_overlap_thresh = x;
      else if (key == "loctol" && x > 0) loc.loc_tol = x;
      else if (key == "loctolrel" && x > 0) loc.loc_tol_rel = x;
      else input.fail("unknown DLPNO keyword or invalid value for " + key);
    }
  }
  input.fail("expected %end for %DLPNO block");
}

// Consumes %ccsd contents through %end and applies exactly one core mode.
void read_ccsd_options(Input& input, CcsdOptions& options) {
  bool seen_core_mode = false;
  while (input.next()) {
    const auto tokens = words(input.line);
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto token = lowercase(tokens[i]);
      if (token == "%end") {
        if (i + 1 != tokens.size()) input.fail("unexpected text following %end");
        if (!seen_core_mode) input.fail("%ccsd block requires full or frozen-core");
        return;
      }
      if (token != "full" && token != "frozen-core")
        input.fail("unknown CCSD option '" + tokens[i] + "' (blocks end with %end)");
      if (seen_core_mode) input.fail("duplicate or conflicting CCSD core mode");
      options.frozen_core = token == "frozen-core";
      seen_core_mode = true;
    }
  }
  input.fail("expected %end for %ccsd block");
}

// Borrows a field with surrounding spaces, tabs, and carriage returns removed.
std::string_view trim_field(std::string_view field) {
  constexpr auto blanks = " \t\r";
  const auto first = field.find_first_not_of(blanks);
  if (first == std::string_view::npos) return {};
  return field.substr(first, field.find_last_not_of(blanks) - first + 1);
}

// Routes an override only to its active fitting algorithm. Returns null
// for orbital records in a mixed %basis block.
AuxiliaryBasisOptions* auxiliary_target(const Input& input, Job& job, const std::string& token) {
  const auto key = lowercase(token);
  if (key == "newauxcgto") {
    if (!job.mp2.integrals.ri) input.fail("NewAuxCGTO requires an RI- method");
    return &job.mp2.integrals.auxiliary;
  }
  if (key == "newauxjgto" || key == "newauxjkgto") {
    const bool j = key == "newauxjgto";
    if (job.rhf.integrals.mode != (j ? ScfIntegralMode::ri_j : ScfIntegralMode::ri_jk))
      input.fail(j ? "NewAuxJGTO requires RI-J" : "NewAuxJKGTO requires RI-JK");
    return &job.rhf.integrals.auxiliary;
  }
  return nullptr;
}

// Reads one assignment per line through %end. Orbital bases accept element
// groups, while each auxiliary assignment names a single element.
void read_basis_options(Input& input, Job& job) {
  auto& assignments = job.basis.element_bases;
  std::unordered_set<int> elements;
  while (input.next()) {
    if (input.line.empty()) continue;
    if (lowercase(input.line) == "%end") {
      if (assignments.empty() && job.mp2.integrals.auxiliary.element_bases.empty() &&
          job.rhf.integrals.auxiliary.element_bases.empty())
        input.fail("%basis block requires an element and a basis name");
      return;
    }
    if (input.line.front() == '%') input.fail("expected %end for %basis block");

    const auto tokens = ecp_tokens(input, input.line);
    if (auto* target = auxiliary_target(input, job, tokens.front())) {
      if (tokens.size() != 3 || !atomic_number(tokens[1]) || tokens[2].empty())
        input.fail("expected " + tokens[0] + " ELEMENT NAME on its own line without 'end'");
      target->element_bases.push_back({tokens[1], tokens[2]});
      continue;
    }
    if (!job.basis.name.empty()) input.fail("%basis requires a method-only ! line for orbital assignments");
    const std::string_view row(input.line);
    const auto split = row.find_last_of(" \t\r");
    if (split == std::string_view::npos)
      input.fail("expected comma-separated elements followed by a basis name");
    const std::string basis_name(row.substr(split + 1));
    if (basis_name.front() == ',' || basis_name.back() == ',')
      input.fail("expected comma-separated elements followed by a basis name");
    auto remaining = trim_field(row.substr(0, split));
    for (;;) {
      const auto comma = remaining.find(',');
      const std::string element(trim_field(remaining.substr(0, comma)));
      if (element.empty()) input.fail("empty element in %basis list");
      const int z = atomic_number(element);
      if (z == 0) input.fail("unknown basis element '" + element + "'");
      if (!elements.insert(z).second) input.fail("duplicate basis assignment for '" + element + "'");
      assignments.push_back({element, basis_name});
      if (comma == std::string_view::npos) break;
      remaining.remove_prefix(comma + 1);
    }
  }
  input.fail("expected %end for %basis block");
}

// Appends %ecp overrides through %end and resolves relative paths against
// the input file's directory.
void read_ecp_options(Input& input, BasisOptions& basis, const std::filesystem::path& directory) {
  std::unordered_set<int> elements;
  const auto start = input.line.find_first_of(" \t\r");
  auto text = start == std::string::npos ? std::string_view{} :
                                          std::string_view(input.line).substr(start);
  do {
    const auto tokens = ecp_tokens(input, text);
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto& token = tokens[i];
      if (lowercase(token) == "%end") {
        if (i + 1 != tokens.size()) input.fail("unexpected text following %end");
        if (basis.ecp_overrides.empty()) input.fail("%ecp block requires an ELEMENT=FILE entry");
        return;
      }
      const auto separator = token.find('=');
      if (separator == std::string::npos || separator == 0 || separator + 1 == token.size())
        input.fail("expected ELEMENT=FILE (blocks end with %end)");
      const std::string element = token.substr(0, separator);
      const int z = atomic_number(element);
      if (z == 0) input.fail("unknown ECP element '" + element + "'");
      if (!elements.insert(z).second) input.fail("duplicate ECP entry for '" + element + "'");
      basis.ecp_overrides.push_back({element, (directory / token.substr(separator + 1)).string()});
    }
    if (!input.next()) break;
    text = input.line;
  } while (true);
  input.fail("expected %end for %ecp block");
}

// Appends atom records through the closing %xyz, converting angstrom to bohr.
// Requires at least one atom followed only by blank lines or EOF.
void read_geometry(Input& input, Job& job) {
  auto& molecule = job.molecule;
  constexpr double angstrom_to_bohr = 1.0 / libint2::constants::codata_2018::bohr_to_angstrom;
  while (input.next()) {
    if (input.line.empty()) continue;
    if (lowercase(input.line) == "%xyz") {
      if (molecule.atoms.empty()) input.fail("%xyz block must contain at least one atom");
      while (input.next())
        if (!input.line.empty()) input.fail("unexpected text following closing %xyz");
      return;
    }
    std::istringstream row(input.line);
    row.imbue(std::locale::classic());
    std::string symbol, extra;
    double x, y, z;
    if (!(row >> symbol >> x >> y >> z) ||
        !std::isfinite(x * angstrom_to_bohr) || !std::isfinite(y * angstrom_to_bohr) ||
        !std::isfinite(z * angstrom_to_bohr))
      input.fail("expected an element symbol and three finite Cartesian coordinates");
    if (job.mp2.integrals.ri) job.mp2.integrals.auxiliary.atom_bases.emplace_back();
    if (job.rhf.integrals.mode != ScfIntegralMode::four_center)
      job.rhf.integrals.auxiliary.atom_bases.emplace_back();
    std::getline(row, extra);
    const auto fields = ecp_tokens(input, extra);
    for (size_t i = 0; i < fields.size(); i += 3) {
      auto* target = auxiliary_target(input, job, fields[i]);
      if (!target || i + 2 >= fields.size() || fields[i + 1].empty() ||
          lowercase(fields[i + 2]) != "end")
        input.fail("expected NewAuxJGTO, NewAuxJKGTO or NewAuxCGTO followed by NAME end");
      auto& slot = target->atom_bases.back();
      if (!slot.empty()) input.fail("duplicate auxiliary assignment for atom");
      slot = fields[i + 1];
    }
    const int element = atomic_number(symbol);
    if (element == 0) input.fail("unknown element '" + symbol + "'");
    molecule.atoms.push_back({element, x * angstrom_to_bohr, y * angstrom_to_bohr,
                              z * angstrom_to_bohr});
  }
  input.fail("expected closing %xyz");
}

}  // namespace

Job read_job(const std::filesystem::path& filename) {
  Input input(filename);
  Job job{};
  auto& integrals = job.mp2.integrals;
  JobHeader header;
  const auto preset = read_method_and_basis(input, job.method, job.basis.name,
                                            integrals.auxiliary.name, header);
  job.debug = header.debug;
  auto& scf = job.rhf.integrals;
  if (header.scf_keyword == "ri-j") scf.mode = ScfIntegralMode::ri_j;
  if (header.scf_keyword == "ri-jk") scf.mode = ScfIntegralMode::ri_jk;
  scf.auxiliary.name = std::move(header.scf_auxiliary);
  job.rhf.max_iterations = 125;
  const auto default_scf = job.method == Method::rhf ? "normal" : "verytight";
  set_scf_preset(input, job, preset.empty() ? default_scf : preset);
  const bool iterative = job.method == Method::dlpno_t || job.method == Method::ri_dlpno_t;
  job.local_triples = iterative || job.method == Method::dlpno_t0 || job.method == Method::ri_dlpno_t0;
  const bool local_cc = job.local_triples || job.method == Method::dlpno_ccsd ||
                        job.method == Method::ri_dlpno_ccsd;
  integrals.ri = job.method == Method::ri_mp2 || job.method == Method::ri_dlpno_mp2 ||
                 job.method == Method::ri_dlpno_ccsd || job.method == Method::ri_dlpno_t0 ||
                 job.method == Method::ri_dlpno_t;
  const bool local = local_cc || job.method == Method::dlpno_mp2 || job.method == Method::ri_dlpno_mp2;
  auto& prep = job.local.ccsd.mp2;
  prep.detailed_profile = job.debug;
  prep.prepare_cc = local_cc;
  prep.integrals.ri = integrals.ri;
  if (job.local_triples)
    job.local.mode = iterative ? DlpnoTriplesMode::iterative : DlpnoTriplesMode::t0;
  if (local) set_local_preset(job, PnoPreset::normal);
  if (local && !local_cc) {
    prep.t_cut_do_ij = 1e-5;
    prep.t_cut_pre = 1e-6;
  }
  const bool coupled_cluster = local_cc || job.method == Method::ccsd || job.method == Method::ccsd_t;
  job.rhf.scratch_directory = std::filesystem::absolute(filename).parent_path() / "tmp";
  if (local) job.local.ccsd.mp2.scratch_directory = job.rhf.scratch_directory;
  if (coupled_cluster) job.ccsd.scratch_directory = job.rhf.scratch_directory;
  job.threads = read_threads(input);
  const auto requested_memory = read_memory(input);
  if (local) {
    // The local workspace planners reserve the requested OpenMP team.
    // Prevent dynamic downsizing and diagnose a conflicting runtime cap.
    omp_set_dynamic(0);
    if (job.threads > omp_get_thread_limit())
      throw std::runtime_error("DLPNO requested threads " + std::to_string(job.threads) +
                               " exceed OpenMP thread limit " + std::to_string(omp_get_thread_limit()));
  }
#ifdef TSCF_EXTERNAL_LAPACK
  detail::initialize_math_backend(job.threads, job.method != Method::rhf ||
                                               scf.mode != ScfIntegralMode::four_center);
#endif
  job.memory_limit = apply_memory_limit(requested_memory);
  bool charge = false, seen_local = false, seen_basis = false;

  bool seen_scf = false;
  bool seen_mp2 = false;
  bool seen_ccsd = false;
  bool seen_ecp = false;
  while (input.next()) {
    if (input.line.empty()) continue;
    const auto marker = lowercase(input.line.substr(0, input.line.find_first_of(" \t\r")));
    if (!charge && marker.front() != '%') {
      read_charge_and_multiplicity(input, job.molecule);
      charge = true;
      continue;
    }
    if (marker == "%xyz") {
      if (!charge) input.fail("expected charge and multiplicity");
      if (lowercase(input.line) != "%xyz") input.fail("%xyz must be on its own line");
      if (job.basis.name.empty() && job.basis.element_bases.empty())
        input.fail("expected a basis in the ! line or a %basis block");
      read_geometry(input, job);
      try {
        scf.auxiliary.atom_bases = resolve_scf_auxiliary_basis(job.molecule, scf);
        integrals.auxiliary.atom_bases = resolve_auxiliary_basis(job.molecule, integrals);
      } catch (const std::invalid_argument& e) {
        input.fail(e.what());
      }
      prep.integrals = integrals;
      prep.orbitals.frozen_core = local_cc ? job.ccsd.frozen_core : job.mp2.frozen_core;
      if (local_cc) job.local.ccsd.scratch_directory = job.ccsd.scratch_directory;
      job.input_text = input.take_text();
      return job;
    }
    if (marker == "%scf") {
      if (seen_scf) input.fail("duplicate %SCF block");
      seen_scf = true;
      read_scf(input, job);
    } else if (marker == "%dlpno") {
      if (!local) input.fail("%DLPNO requires a DLPNO method");
      if (seen_local || lowercase(input.line) != marker) input.fail("invalid or duplicate %DLPNO block");
      seen_local = true;
      read_local(input, job);
    } else if (marker == "%mp2") {
      if (lowercase(input.line) != "%mp2") input.fail("%mp2 must be on its own line");
      if (seen_mp2) input.fail("duplicate %mp2 block");
      if (coupled_cluster || job.method == Method::rhf) input.fail("%mp2 options require the MP2 method");
      seen_mp2 = true;
      read_mp2_options(input, job.mp2);
      if (local && job.mp2.compute_density) input.fail("Local MP2 natural orbitals are unavailable");
    } else if (marker == "%ccsd") {
      if (lowercase(input.line) != "%ccsd") input.fail("%ccsd must be on its own line");
      if (seen_ccsd) input.fail("duplicate %ccsd block");
      if (!coupled_cluster) input.fail("%ccsd options require CCSD or CCSD(T)");
      seen_ccsd = true;
      read_ccsd_options(input, job.ccsd);
    } else if (marker == "%basis") {
      if (lowercase(input.line) != "%basis") input.fail("%basis must be on its own line");
      if (seen_basis) input.fail("duplicate %basis block");
      seen_basis = true;
      read_basis_options(input, job);
    } else if (marker == "%ecp") {
      if (seen_ecp) input.fail("duplicate %ecp block");
      seen_ecp = true;
      read_ecp_options(input, job.basis, filename.parent_path());
    } else {
      input.fail("unknown directive '" + marker + "'");
    }
  }
  input.fail("expected opening %xyz");
}

}  // namespace tscf::cli
