// Runs one matched-reference DLPNO alignment case and writes CSV diagnostics.
// The input and output directory belong to this case. See the ED01 plan.
#include "cli/input.hpp"
#include "cli/memory_limit.hpp"
#include "common/progress_report.hpp"
#include "correlation/correlation_space.hpp"
#include "tscf/orbitals.hpp"

#include <Eigen/SVD>
#include <omp.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace tscf;
using Eigen::Index;
using Path = std::filesystem::path;

// Opens a case artifact with full precision and fatal output errors.
std::ofstream output(const Path& path) {
  std::ofstream file;
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.open(path);
  file << std::setprecision(17);
  return file;
}

// Reads target occupied coefficients in the reference's Molden AO order.
Matrix read_target(const Path& path) {
  std::ifstream file(path);
  Index a = 0, n = 0;
  if (!(file >> a >> n) || n <= 0 || a < n) throw std::runtime_error("Invalid replay header");
  Matrix target(a, n);
  for (Index i = 0; i < a; ++i)
    for (Index j = 0; j < n; ++j)
      if (!(file >> target(i, j))) throw std::runtime_error("Incomplete occupied replay data");
  return target;
}

// Reads the verified mask in local, zero-based i <= j order.
std::vector<std::pair<Index, Index>> read_mask(const Path& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open strong-pair mask");
  std::vector<std::pair<Index, Index>> pairs;
  Index i, j;
  while (file >> i) {
    if (!(file >> j)) throw std::runtime_error("Incomplete strong-pair mask");
    pairs.emplace_back(i, j);
  }
  if (!file.eof()) throw std::runtime_error("Invalid strong-pair mask");
  return pairs;
}

// Reads this job's exact canonical order from the public Molden export.
Matrix molden_coefficients(const Path& path, Index a, Index occupied) {
  std::ifstream file(path);
  Matrix coefficients = Matrix::Zero(a, occupied);
  std::string line;
  while (std::getline(file, line) && line != "[MO]") {}
  Index orbital = -1;
  while (std::getline(file, line)) {
    if (line.find("Ene=") != std::string::npos && ++orbital == occupied) break;
    if (orbital < 0 || line.find('=') != std::string::npos) continue;
    std::istringstream row(line);
    Index i = 0;
    double coeff = 0;
    if (row >> i >> coeff) {
      if (i < 1 || i > a) throw std::runtime_error("Molden AO index outside replay basis");
      coefficients(i - 1, orbital) = coeff;
    }
  }
  if (orbital < occupied - 1) throw std::runtime_error("Incomplete occupied Molden export");
  return coefficients;
}

// Re-expresses the verified target in this reference's active canonical
// columns, which can have different phases or rotations within degeneracies.
Matrix replay_rotation(const Path& path, const Path& molden, const AoIntegrals& ao,
                       const RhfResult& ref, bool freeze) {
  const Matrix target = read_target(path);
  const auto frozen = freeze ? detail::count_frozen_core_orbitals(ao) : 0;
  const auto n = ref.occupied - frozen;
  if (target.rows() != ref.coefficients.rows() || target.cols() != n)
    throw std::runtime_error("Replay orbital dimensions differ from the reference");
  const auto order = detail::correlation_order(ao, ref, frozen);
  const Matrix canonical = molden_coefficients(molden, target.rows(), ref.occupied);
  const Matrix active = canonical(Eigen::placeholders::all, order.segment(frozen, n));
  const Matrix raw = active.colPivHouseholderQr().solve(target);
  const Eigen::JacobiSVD<Matrix> svd(raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
  if ((active * raw - target).norm() > 1e-5 ||
      (svd.singularValues().array() - 1).abs().maxCoeff() > 1e-5)
    throw std::runtime_error("Replay target does not span this active occupied reference");
  return svd.matrixU() * svd.matrixV().transpose();
}

// Saves effective settings along with the state that produced the CSV files.
void manifest(const Path& path, const cli::Job& job, bool replay, const char* status) {
  const auto& o = job.local.ccsd.mp2;
  auto s = output(path);
  s << "{\n  \"status\": \"" << status << "\",\n"
    << "  \"threads\": " << job.threads << ",\n"
    << "  \"process_memory_bytes\": " << job.memory_limit << ",\n"
    << "  \"correlation_memory_bytes\": " << o.memory_bytes << ",\n"
    << "  \"orbital_basis\": \"" << job.basis.name << "\",\n"
    << "  \"jk_basis\": \"" << job.rhf.integrals.auxiliary.name << "\",\n"
    << "  \"correlation_basis\": \"" << o.integrals.auxiliary.name << "\",\n"
    << "  \"scf_preset\": \"" << job.scf_preset << "\",\n"
    << "  \"replayed_localized_occupied\": " << std::boolalpha << replay << ",\n"
    << "  \"frozen_core\": " << o.orbitals.frozen_core << ",\n"
    << "  \"retain_all_pnos\": " << o.retain_all_pnos << ",\n"
    << "  \"weighted_screening\": " << !o.screen_ordered_pairs << ",\n"
    << "  \"classify_in_coarse_pass\": " << o.classify_coarse_pairs << ",\n"
    << "  \"coarse_fit_scale\": " << o.coarse_fit_scale << ",\n"
    << "  \"semicanonical_singles\": " << o.semicanonical_singles << ",\n"
    << "  \"semicanonical_doubles\": " << o.semicanonical_doubles << ",\n"
    << "  \"semicanonical_mp2\": " << o.semicanonical_mp2 << ",\n"
    << "  \"mixed_singles_integrals\": " << job.local.ccsd.mixed_singles_integrals << ",\n"
    << "  \"semicore_columns\": " << o.orbitals.select_semicore_columns << ",\n"
    << "  \"pair_singles_fock\": " << job.local.ccsd.pair_singles_fock << ",\n"
    << "  \"diagonal_pair_dressing\": " << job.local.ccsd.diagonal_pair_dressing << ",\n"
    << "  \"semicanonical_triples\": " << job.local_triples << ",\n"
    << "  \"TCutDOTriples\": " << job.local.t_cut_do << ",\n"
    << "  \"TCutDOTriplesPre\": " << job.local.t_cut_do_pre << ",\n"
    << "  \"TCutTNO\": " << job.local.t_cut_tno << ",\n"
    << "  \"freeze_singles\": " << job.local.ccsd.freeze_singles << ",\n"
    << "  \"weak_pairs\": \"" << (o.weak_pairs == DlpnoWeakPairMode::coupled ? "coupled" :
        o.weak_pairs == DlpnoWeakPairMode::zero_doubles ? "zero_doubles" : "energy_only") << "\",\n"
    << "  \"weak_integral_pno_scale\": " << o.weak_integral_pno_scale << ",\n"
    << "  \"spin_summed_pno_density\": " << o.spin_summed_pno_density << ",\n"
    << "  \"full_occupied_interactions\": " << o.full_occupied_interactions << ",\n"
    << "  \"explicit_strong_pairs\": "
    << (o.strong_pair_mask ? o.strong_pair_mask->size() : 0) << ",\n"
    << "  \"TCutDO\": " << o.t_cut_do << ",\n"
    << "  \"TCutMKN\": " << o.t_cut_mkn << ",\n"
    << "  \"TCutDOij\": " << o.t_cut_do_ij << ",\n"
    << "  \"TCutPre\": " << o.t_cut_pre << ",\n"
    << "  \"TCutPairsMP2\": " << o.t_cut_pairs_mp2 << ",\n"
    << "  \"TCutPairs\": " << o.t_cut_pairs << ",\n"
    << "  \"TCutPNO\": " << o.t_cut_pno << ",\n"
    << "  \"TCutPNOSingles\": " << o.singles_pno_cutoff() << ",\n"
    << "  \"TScalePNOCore\": " << o.t_scale_pno_core << "\n}\n";
}

// Writes zero-based active indices as well as the original canonical row IDs.
void write_orbitals(const Path& dir, const DlpnoMp2Result& result) {
  auto orbitals = output(dir / "orbitals.csv");
  auto coefficients = output(dir / "occupied_rotation.txt");
  auto singles = output(dir / "singles_coefficients.csv");
  orbitals << "local_index,rotation_row_canonical_index,semicore,fock_Eh,singles_rank,doubles_ii_rank\n";
  singles << "local_index,canonical_virtual_index,singles_index,coefficient\n";
  coefficients << result.occupied_rotation.rows() << '\n' << result.occupied_rotation << '\n';
  for (const auto& p : result.cc_pairs) {
    if (p.i != p.j) continue;
    const Index i = p.i;
    const auto& space = result.cc_singles.empty() ? p.coefficients : result.cc_singles[i].coefficients;
    orbitals << i << ',' << result.active_indices[i] << ','
             << (!result.semicore.empty() && result.semicore[i]) << ','
             << result.occupied_fock(i, i) << ',' << space.cols() << ',' << p.energies.size() << '\n';
    for (Index row = 0; row < space.rows(); ++row)
      for (Index col = 0; col < space.cols(); ++col)
        singles << i << ',' << row << ',' << col << ',' << space(row, col) << '\n';
  }
}

// Runs the case. The progress callback consumes pair spectra immediately.
int run(const Path& input, const Path& dir, int argc, char** argv) {
  const auto start = omp_get_wtime();
  auto job = cli::read_job(input);
  auto& o = job.local.ccsd.mp2;
  if (!o.prepare_cc || !o.integrals.ri || job.rhf.integrals.mode != ScfIntegralMode::ri_jk)
    throw std::invalid_argument("Alignment requires RI-DLPNO-CCSD with RI-JK");
  if (job.local_triples && job.local.mode != DlpnoTriplesMode::t0)
    throw std::invalid_argument("Alignment supports CCSD and semicanonical T0");
  o.report_pairs = true;
  Path target;
  bool pair_fock = false, diagonal_dressing = false;
  constexpr std::string_view singles_cutoff = "--singles-cutoff=";
  constexpr std::string_view weak_scale = "--weak-integral-pno-scale=";
  for (int i = 3; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--replay" && i + 1 < argc) {
      target = argv[++i];
      o.orbitals.localize = false;
    } else if (arg == "--strong-mask" && i + 1 < argc) {
      o.strong_pair_mask = read_mask(argv[++i]);
    } else if (arg == "--coarse-fit-10") o.coarse_fit_scale = 10;
    else if (arg == "--coarse-classification") o.classify_coarse_pairs = true;
    else if (arg == "--ordered-screen") o.screen_ordered_pairs = true;
    else if (arg == "--semicanonical-singles") o.semicanonical_singles = true;
    else if (arg.substr(0, singles_cutoff.size()) == singles_cutoff) {
      const std::string value(arg.substr(singles_cutoff.size()));
      size_t parsed = 0;
      const double cutoff = std::stod(value, &parsed);
      if (parsed != value.size()) throw std::invalid_argument("Invalid singles PNO threshold");
      o.t_cut_pno_singles = cutoff;
    }
    else if (arg.substr(0, weak_scale.size()) == weak_scale) {
      const std::string value(arg.substr(weak_scale.size()));
      size_t parsed = 0;
      o.weak_integral_pno_scale = std::stod(value, &parsed);
      if (parsed != value.size()) throw std::invalid_argument("Invalid weak integral PNO scale");
    }
    else if (arg == "--semicanonical-doubles") o.semicanonical_doubles = true;
    else if (arg == "--semicanonical-mp2") o.semicanonical_doubles = o.semicanonical_mp2 = true;
    else if (arg == "--uncoupled-weak") o.weak_pairs = DlpnoWeakPairMode::energy_only;
    else if (arg == "--zero-weak-doubles") o.weak_pairs = DlpnoWeakPairMode::zero_doubles;
    else if (arg == "--mixed-singles-integrals") job.local.ccsd.mixed_singles_integrals = true;
    else if (arg == "--semicore-columns") o.orbitals.select_semicore_columns = true;
    else if (arg == "--pair-singles-fock") pair_fock = true;
    else if (arg == "--diagonal-pair-dressing") diagonal_dressing = true;
    else if (arg == "--freeze-singles") job.local.ccsd.freeze_singles = true;
    else if (arg == "--full-occupied-interactions") o.full_occupied_interactions = true;
    else if (arg == "--spin-summed-density") o.spin_summed_pno_density = true;
    else if (arg == "--full-space") {
      o.retain_all_pnos = true;
      o.t_cut_do = o.t_cut_do_ij = o.t_cut_mkn = o.t_cut_pre = o.t_cut_pairs = o.t_cut_pairs_mp2 = 0;
    } else throw std::invalid_argument("Unknown diagnostic option");
  }
  // A mixed-space or weak-integral comparison replaces the preset Fock
  // projection. Leave explicit conflicts for the CC validator to diagnose.
  if (job.local.ccsd.mixed_singles_integrals || o.weak_pairs != DlpnoWeakPairMode::energy_only) {
    job.local.ccsd.pair_singles_fock = pair_fock;
    job.local.ccsd.diagonal_pair_dressing = diagonal_dressing;
  }
  std::filesystem::create_directories(dir);
  const bool replay = !target.empty();
  manifest(dir / "run.json", job, replay, "started");
  auto pairs = output(dir / "pair_stages.csv");
  auto spectra = output(dir / "occupations.csv");
  auto metrics = output(dir / "metrics.csv");
  auto iterations = output(dir / "cc_iterations.csv");
  pairs << "i,j,stage,classification,energy_Eh,projected_energy_Eh,paos,fitting_atoms,pno_rank\n";
  spectra << "i,j,stage,index,occupation\n";
  metrics << "phase,metric_dimension,metric_rank,condition,seconds\n";
  iterations << "iteration,strong_plus_weak_Eh,change_Eh,r1_norm,r2_norm,seconds\n";
  bool scf = true;
  const auto log = detail::stream_progress(&std::cout, job.debug);
  const auto progress = [&](const ProgressEvent& event) {
    if (const auto* pair = std::get_if<DlpnoPairDiagnostic>(&event)) {
      const char* stages[] = {"dipole", "coarse", "fine", "cc_space", "cc_energy"};
      const char* classes[] = {"candidate", "eliminated", "weak", "strong"};
      const auto stage = stages[static_cast<int>(pair->stage)];
      pairs << pair->i << ',' << pair->j << ',' << stage << ','
            << classes[static_cast<int>(pair->classification)] << ',' << pair->energy << ','
            << pair->projected_energy << ',' << pair->paos << ',' << pair->fitting_atoms
            << ',' << pair->rank << '\n';
      for (size_t k = 0; k < pair->occupation_count; ++k)
        spectra << pair->i << ',' << pair->j << ',' << stage << ',' << k
                << ',' << pair->occupations[k] << '\n';
    } else if (const auto* fit = std::get_if<FitMetric>(&event)) {
      metrics << (scf ? "scf" : "correlation") << ',' << fit->dimension << ',' << fit->rank
              << ',' << fit->condition << ',' << fit->seconds << '\n';
      log(event);
    } else if (const auto* step = std::get_if<DlpnoCcsdIteration>(&event)) {
      iterations << step->iteration << ',' << step->energy << ',' << step->energy_change << ','
                 << step->r1_norm << ',' << step->r2_norm << ',' << step->elapsed_seconds << '\n';
      log(event);
    } else log(event);
  };
  AoIntegrals ao(job.molecule, job.basis, job.threads, progress);
  job.rhf.memory_bytes = cli::working_memory_budget(job.memory_limit);
  const auto ref = run_rhf(ao, job.rhf, progress);
  scf = false;
  if (!ref.converged) {
    manifest(dir / "run.json", job, replay, "rhf_failed");
    return 1;
  }
  const auto molden = dir / "reference.molden";
  write_hf_molden(molden.string(), ao, ref);
  if (replay)
    o.orbitals.initial_rotation = replay_rotation(target, molden, ao, ref, o.orbitals.frozen_core);
  o.memory_bytes = cli::working_memory_budget(job.memory_limit);
  DlpnoCcsdTResult triples;
  if (job.local_triples) triples = run_dlpno_ccsd_t(ao, ref, job.local, progress);
  else triples.ccsd = run_dlpno_ccsd(ao, ref, job.local.ccsd, progress);
  const auto& cc = triples.ccsd;
  write_orbitals(dir, cc.mp2);
  auto amplitudes = output(dir / "amplitude_norms.csv");
  amplitudes << "local_index,singles_norm\n";
  for (size_t i = 0; i < cc.singles.size(); ++i)
    amplitudes << i << ',' << cc.singles[i].norm() << '\n';
  auto e = output(dir / "energies.csv");
  const auto& d = cc.mp2.domains;
  e << "component,energy_Eh\nrhf," << ref.energy
    << "\nstrong," << cc.strong_energy << "\nweak," << cc.weak_energy
    << "\neliminated," << d.eliminated_energy << "\ndipole," << d.dipole_energy
    << "\npno_correction," << d.pno_correction << "\nccsd,";
  if (cc.corrected_energy) e << *cc.corrected_energy;
  e << "\nT0,";
  if (triples.triples_energy) e << *triples.triples_energy;
  e << "\n";
  if (job.local_triples && triples.converged) {
    const auto& space = triples.space;
    const auto& ranks = space.refined;
    auto t0 = output(dir / "triples.csv");
    t0 << "candidates,excluded,screened,refined,min_rank,max_rank,total_rank,"
          "screened_Eh,refined_Eh,total_energy_Eh\n"
       << space.candidates << ',' << space.excluded << ',' << space.screened << ','
       << ranks.triples << ',' << ranks.min_rank << ',' << ranks.max_rank << ','
       << ranks.total_rank << ',' << triples.screened_energy << ',' << triples.refined_energy
       << ',' << ref.energy + triples.corrected_energy.value() << '\n';
  }
  auto stats = output(dir / "resources.csv");
  const auto& timing = cc.timing;
  stats << "elapsed_s,workspace_bytes,ao_read_bytes,ao_written_bytes,cc_factor_read_bytes,"
           "cc_factor_written_bytes,factors_on_disk,strong_pairs,weak_pairs,eliminated_pairs,"
           "dipole_pairs,semicore,cc_iterations\n"
        << omp_get_wtime() - start << ',' << timing.workspace_bytes << ','
        << timing.ao.read << ',' << timing.ao.written << ',' << timing.factors.read << ','
        << timing.factors.written << ',' << timing.factors.disk << ',' << d.strong << ','
        << d.weak << ',' << d.eliminated << ',' << d.distant << ',' << d.semicore << ','
        << cc.iterations << '\n';
  const bool converged = cc.converged && (!job.local_triples || triples.converged);
  manifest(dir / "run.json", job, replay, converged ? "converged" : "correlation_failed");
  return converged ? 0 : 1;
}

}  // namespace

// Reports exceptions with the same exit convention as the calculation CLI.
int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: tscf_dlpno_alignment input.inp case-directory [diagnostic-options]\n";
    return 2;
  }
  try {
    return run(argv[1], argv[2], argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
  } catch (const std::string& e) {
    std::cerr << e << '\n';
  }
  return 1;
}
