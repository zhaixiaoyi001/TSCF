// Loads Gaussian94 orbital bases and ECPs and assembles the
// selected molecular basis.

#include "basis_data.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace tscf::detail {
namespace {

constexpr std::string_view angular_labels = "spdfghijklmno";

// Checks the environment override and installation before using the source tree.
std::filesystem::path basis_directory() {
  if (const char* directory = std::getenv("TSCF_BASIS_DIR"); directory && *directory)
    return directory;
  if (std::filesystem::is_directory(TSCF_INSTALL_BASIS_DIR))
    return TSCF_INSTALL_BASIS_DIR;
  return TSCF_SOURCE_BASIS_DIR;
}

// Normalizes case for basis names and Gaussian94 labels.
std::string lowercase(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return text;
}

// Maps an orbital basis name or alias to a .g94 file stem. Rejects paths.
std::string basis_filename(std::string name) {
  name = lowercase(std::move(name));
  if (name == "sbkjc") return "sbkjc-vdz";
  if (name == "6-31g*" || name == "6-31g(d)") return "6-31g-star";
  if (name == "6-311g*" || name == "6-311g(d)") return "6-311g-star";
  if (name == "lan2dz") return "lanl2dz";
  if (name == "lan2tz") return "lanl2tz";
  if (name.empty() || name.find_first_of("/\\") != std::string::npos)
    throw std::invalid_argument("Expected an orbital basis name, got '" + name + "'");
  return name;
}

// Reads significant Gaussian94 records with file and line context for errors.
class Gaussian94Input {
 public:
  // Opens the specified file and throws if it cannot be read.
  explicit Gaussian94Input(const std::string& path) : path_(path), stream_(path) {
    if (!stream_) throw std::runtime_error("Could not open Gaussian94 basis file " + path_);
  }

  // Advances to the next nonblank record after removing trailing comments.
  // Returns false only at EOF.
  bool next() {
    while (std::getline(stream_, line)) {
      ++line_number_;
      const auto comment = line.find('!');
      if (comment != std::string::npos) line.erase(comment);
      const auto start = line.find_first_not_of(" \t\r");
      if (start == std::string::npos) continue;
      line.erase(line.find_last_not_of(" \t\r") + 1);
      line.erase(0, start);
      return true;
    }
    if (stream_.bad()) fail("could not read basis file");
    return false;
  }

  // Advances to a required record or reports what was expected at EOF.
  void require_next(const char* description) {
    if (!next()) fail(std::string("unexpected end of file while reading ") + description);
  }

  // Extracts exactly the requested fields, optionally accepting
  // Fortran D exponents.
  template <typename... Fields>
  void read_fields(const char* description, bool fortran_numbers, Fields&... fields) const {
    auto text = line;
    if (fortran_numbers) {
      std::replace(text.begin(), text.end(), 'D', 'E');
      std::replace(text.begin(), text.end(), 'd', 'e');
    }
    std::istringstream record(text);
    record.imbue(std::locale::classic());
    std::string extra;
    if (!(record >> ... >> fields) || record >> extra)
      fail(std::string("invalid ") + description);
  }

  // Throws a diagnostic for the current record with its file and line number.
  [[noreturn]] void fail(const std::string& message) const {
    throw std::runtime_error(path_ + ':' + std::to_string(line_number_) + ": " + message);
  }

  std::string line;

 private:
  std::string path_;
  std::ifstream stream_;
  size_t line_number_ = 0;
};

// Stores an element's scalar potential before placing it on any atom.
struct ElementEcp {
  int core_electrons = 0;
  libecpint::ECP potential;
};

using ElementShells = std::vector<std::vector<Shell>>;
using ElementEcps = std::unordered_map<int, ElementEcp>;

// Builds an origin-centered shell from exponents and contraction coefficients
// in the requested angular representation.
Shell make_orbital_shell(libint2::svector<double> exponents, int l, bool pure,
                         libint2::svector<double> coefficients) {
  // Embed primitive normalization, preserving the tabulated contraction.
  // Libint's optional unit normalization would also rescale the contraction.
  constexpr double sqrt_pi_cubed = 5.56832799683170784528481798212;
  for (size_t p = 0; p < exponents.size(); ++p) {
    const double twice_exponent = 2 * exponents[p];
    const double alpha_power = std::pow(twice_exponent, l + 1) * std::sqrt(twice_exponent);
    const double norm = std::sqrt(std::pow(2, l) * alpha_power /
        (sqrt_pi_cubed * libint2::math::df_Kminus1_real<double>(2 * l)));
    coefficients[p] *= norm;
  }
  return Shell(std::move(exponents), {{l, pure, std::move(coefficients)}}, {}, false);
}

// Reads one element's orbital shells through the terminating **** separator.
// Splits combined SP records into two shells with shared exponents.
void read_shells(Gaussian94Input& input, const std::string& basis,
                 std::vector<Shell>& shells, bool fitting) {
  const bool cartesian = basis == "lanl2dz" || basis == "lanl2tz";
  const bool cartesian_d = basis == "6-31g" || basis == "6-31g-star";
  while (input.line != "****") {
    std::string type;
    int count;
    std::string scale_field;
    input.read_fields("shell header", false, type, count, scale_field);
    std::replace(scale_field.begin(), scale_field.end(), 'D', 'E');
    std::replace(scale_field.begin(), scale_field.end(), 'd', 'e');
    std::istringstream scale_input(scale_field);
    scale_input.imbue(std::locale::classic());
    double scale;
    std::string extra;
    if (!(scale_input >> scale) || scale_input >> extra || count <= 0 ||
        !std::isfinite(scale) || scale <= 0.0)
      input.fail("invalid shell primitive count or exponent scale");

    type = lowercase(std::move(type));
    const bool sp = type == "sp";
    const auto angular = angular_labels.find(type.front());
    if (!sp && (type.size() != 1 || angular == std::string_view::npos))
      input.fail("unsupported orbital shell type '" + type + "'");
    const int l = static_cast<int>(angular);
    libint2::svector<double> exponents, coefficients, p_coefficients;
    for (int i = 0; i < count; ++i) {
      input.require_next("orbital primitive");
      double exponent, coefficient, p_coefficient = 0.0;
      if (sp)
        input.read_fields("SP primitive", true, exponent, coefficient, p_coefficient);
      else
        input.read_fields("orbital primitive", true, exponent, coefficient);
      exponent *= scale * scale;
      if (exponent <= 0.0 || !std::isfinite(exponent) ||
          !std::isfinite(coefficient) || !std::isfinite(p_coefficient))
        input.fail("invalid orbital exponent or coefficient");
      exponents.push_back(exponent);
      coefficients.push_back(coefficient);
      if (sp) p_coefficients.push_back(p_coefficient);
    }

    if (sp) {
      shells.push_back(make_orbital_shell(exponents, 0, false, std::move(coefficients)));
      shells.push_back(make_orbital_shell(std::move(exponents), 1, false,
                                         std::move(p_coefficients)));
    } else {
      const bool pure = l > 1 && !cartesian && !(l == 2 && cartesian_d);
      // A unit contraction convention makes the relative Coulomb cutoff and
      // condition number comparable across fitting sets, including def2.
      if (fitting)
        shells.emplace_back(std::move(exponents),
            libint2::svector<Shell::Contraction>{{l, pure, std::move(coefficients)}},
            std::array<double, 3>{});
      else
        shells.push_back(make_orbital_shell(std::move(exponents), l, pure,
                                           std::move(coefficients)));
    }
    input.require_next("orbital shell or **** separator");
  }
  if (shells.empty()) input.fail("empty orbital basis block");
}

// Reads and validates the scalar ECP channels and replaced core count
// for an element.
ElementEcp read_ecp(Gaussian94Input& input, int z, const std::string& symbol) {
  std::string name;
  int local_l;
  ElementEcp ecp;
  ecp.potential.atom_id = 0;
  input.read_fields("ECP header", false, name, local_l, ecp.core_electrons);
  if (lowercase(name) != lowercase(symbol) + "-ecp" ||
      local_l < 0 || local_l > LIBECPINT_MAX_L ||
      ecp.core_electrons < 0 || ecp.core_electrons >= z)
    input.fail("invalid ECP header for " + symbol);

  // Gaussian94 places the local channel first, then the l-local differences.
  const std::string local_label(1, angular_labels[local_l]);
  for (int block = 0; block <= local_l; ++block) {
    const int l = block == 0 ? local_l : block - 1;
    const std::string channel(1, angular_labels[l]);
    const auto expected_label = block == 0 ? local_label : channel + '-' + local_label;
    const auto ul_label = block == 0 ? local_label + "-ul" : channel + "-ul";
    std::string label, potential;
    input.require_next("ECP angular momentum channel");
    input.read_fields("ECP angular momentum channel", false, label, potential);
    label = lowercase(std::move(label));
    if ((label != expected_label && label != ul_label) || lowercase(potential) != "potential")
      input.fail("expected ECP channel '" + expected_label + " potential'");

    int count;
    input.require_next("ECP primitive count");
    input.read_fields("ECP primitive count", false, count);
    if (count < 0) input.fail("negative ECP primitive count");
    // Keep the local angular momentum even when the local potential is zero.
    if (block == 0 && count == 0) ecp.potential.addPrimitive(2, l, 1.0, 0.0, false);
    for (int i = 0; i < count; ++i) {
      int power;
      double exponent, coefficient;
      input.require_next("ECP primitive");
      input.read_fields("ECP primitive", true, power, exponent, coefficient);
      if (power < 0 || power > 4 || exponent < 0.0 ||
          !std::isfinite(exponent) || !std::isfinite(coefficient))
        input.fail("invalid ECP radial power, exponent or coefficient");
      ecp.potential.addPrimitive(power, l, exponent, coefficient, false);
    }
  }
  ecp.potential.sort();
  return ecp;
}

// Reads the orbital blocks and optional trailing ECP blocks keyed
// by atomic number.
std::pair<ElementShells, ElementEcps> read_basis_file(const std::string& path,
                                                     const std::string& name,
                                                     bool fitting = false) {
  Gaussian94Input input(path);
  ElementShells shells(libint2::chemistry::get_element_info().size() + 1);
  ElementEcps ecps;
  bool started = false;
  while (input.next()) {
    if (!started && input.line == "****") continue;
    started = true;
    std::string symbol;
    int terminator;
    input.read_fields("element header", false, symbol, terminator);
    const int z = atomic_number(symbol);
    if (z == 0 || terminator != 0) input.fail("invalid element header for '" + symbol + "'");
    input.require_next("orbital shell or ECP header");
    if (lowercase(input.line).find("-ecp") != std::string::npos || !ecps.empty()) {
      if (shells[z].empty()) input.fail("ECP for " + symbol + " has no orbital basis block");
      if (ecps.count(z)) input.fail("duplicate ECP block for " + symbol);
      ecps.emplace(z, read_ecp(input, z, symbol));
    } else {
      if (!shells[z].empty()) input.fail("duplicate orbital basis block for " + symbol);
      read_shells(input, name, shells[z], fitting);
    }
  }
  return {std::move(shells), std::move(ecps)};
}

// Replaces the selected element's built-in potential with its explicit file.
// Overrides must name unique elements that occur in `atoms`.
void apply_ecp_overrides(ElementEcps& ecps, const std::vector<Atom>& atoms,
                         const std::vector<EcpOverride>& options) {
  std::unordered_map<int, std::string> paths;
  for (const auto& option : options) {
    const auto& symbol = option.element;
    const int z = atomic_number(symbol);
    if (z == 0) throw std::invalid_argument("Unknown ECP element: " + symbol);
    if (option.filename.empty())
      throw std::invalid_argument("Empty ECP filename for " + symbol);
    if (std::none_of(atoms.begin(), atoms.end(),
                     [z](const Atom& atom) { return atom.atomic_number == z; }))
      throw std::invalid_argument("ECP element is absent from the molecule: " + symbol);
    if (!paths.emplace(z, option.filename).second)
      throw std::invalid_argument("Duplicate ECP for " + symbol);
  }

  for (const auto& [z, path] : paths) {
    try {
      libecpint::ECPBasis source;
      source.addECP_from_file(z, {}, path);
      const int core = source.getECPCore(z);
      auto& potential = source.getECP(0);
      if (core < 0 || core >= z || potential.getN() == 0)
        throw std::invalid_argument("invalid ECP core count or empty scalar potential");
      potential.atom_id = 0;
      ecps.insert_or_assign(z, ElementEcp{core, potential});
    } catch (const std::exception& error) {
      const auto& symbol = libint2::chemistry::get_element_info().at(z - 1).symbol;
      throw std::runtime_error("Could not load ECP for " + symbol + " from " + path +
                               ": " + error.what());
    }
  }
}

}  // namespace

MolecularBasis load_molecular_basis(const BasisOptions& basis,
                                    const std::vector<Atom>& atoms) {
  const bool per_element = !basis.element_bases.empty();
  if (per_element && !basis.name.empty())
    throw std::invalid_argument("Specify either a global basis or per-element basis assignments");
  if (!per_element && basis.name.empty())
    throw std::invalid_argument("An orbital basis or per-element basis assignments are required");

  const auto& elements = libint2::chemistry::get_element_info();
  std::vector<std::string> assignments(elements.size() + 1);
  for (const auto& entry : basis.element_bases) {
    const int z = atomic_number(entry.element);
    if (z == 0) throw std::invalid_argument("Unknown basis element '" + entry.element + "'");
    if (entry.name.empty())
      throw std::invalid_argument("Empty basis name for '" + entry.element + "'");
    if (!assignments[z].empty())
      throw std::invalid_argument("Duplicate basis assignment for '" + entry.element + "'");
    assignments[z] = entry.name;
  }

  // Parse each selected file once and take only the elements assigned to it.
  std::vector<std::string> element_names(elements.size() + 1);
  std::map<std::string, std::vector<int>> elements_by_basis;
  for (const auto& atom : atoms) {
    const int z = atom.atomic_number;
    if (!element_names[z].empty()) continue;
    const auto& name = per_element ? assignments[z] : basis.name;
    if (name.empty())
      throw std::invalid_argument("Missing basis assignment for " + elements[z - 1].symbol);
    elements_by_basis[basis_filename(name)].push_back(z);
    element_names[z] = name;
  }

  ElementShells element_shells(elements.size() + 1);
  ElementEcps element_ecps;
  const auto directory = basis_directory();
  for (const auto& [canonical, selected_elements] : elements_by_basis) {
    const auto path = (directory / (canonical + ".g94")).string();
    auto [shells, ecps] = read_basis_file(path, canonical);
    for (const int z : selected_elements) {
      if (shells[z].empty())
        throw std::runtime_error("Missing orbital basis for " + elements[z - 1].symbol +
                                 " in " + path);
      element_shells[z] = std::move(shells[z]);
      const auto ecp = ecps.find(z);
      if (ecp != ecps.end()) element_ecps.emplace(z, std::move(ecp->second));
    }
  }
  BasisSet orbitals(atoms, element_shells, per_element ? "mixed" : basis.name, true);
  apply_ecp_overrides(element_ecps, atoms, basis.ecp_overrides);
  // The modified triple-zeta sets extend beyond the bundled def2-ECP
  // range. Never treat their heavy-element valence shells as all-electron.
  for (const auto& [name, selected] : elements_by_basis) {
    if (name != "def2-mtzvp" && name != "def2-mtzvpp") continue;
    for (const int z : selected) {
      if (z >= 37 && !element_ecps.count(z))
        throw std::invalid_argument(element_names[z] + " requires an explicit %ecp for " +
                                    elements[z - 1].symbol);
    }
  }

  // Place a copy of each selected element potential at each matching atom.
  MolecularEcp ecp;
  ecp.core_electrons.resize(atoms.size());
  for (size_t i = 0; i < atoms.size(); ++i) {
    const auto& atom = atoms[i];
    const auto definition = element_ecps.find(atom.atomic_number);
    if (definition == element_ecps.end()) continue;
    auto potential = definition->second.potential;
    potential.atom_id = static_cast<int>(i);
    potential.setPos(atom.x, atom.y, atom.z);
    ecp.potentials.addECP(potential, potential.atom_id);
    ecp.core_electrons[i] = definition->second.core_electrons;
  }
  return {std::move(orbitals), std::move(ecp), std::move(element_names)};
}

}  // namespace tscf::detail

namespace tscf {
namespace {

// Only registered names can select files under aux/. Return the canonical
// input spelling so mixed case does not duplicate file reads.
std::string auxiliary_name(const std::string& input, const std::string& suffix) {
  static const std::string names[] = {
      "def2/J", "def2/JK", "def2-mTZVPP/J", "def2-SV(P)/JK", "def2-SV(P)/C",
      "cc-pVDZ/JK", "cc-pVTZ/JK", "cc-pVQZ/JK", "cc-pV5Z/JK",
      "aug-cc-pVDZ/JK", "aug-cc-pVTZ/JK", "aug-cc-pVQZ/JK", "aug-cc-pV5Z/JK",
      "cc-pVDZ/C", "cc-pVTZ/C", "cc-pVQZ/C", "cc-pV5Z/C", "cc-pV6Z/C",
      "aug-cc-pVDZ/C", "aug-cc-pVTZ/C", "aug-cc-pVQZ/C", "aug-cc-pV5Z/C", "aug-cc-pV6Z/C",
      "def2-SVP/C", "def2-SVPD/C", "def2-TZVP/C", "def2-TZVPD/C", "def2-TZVPP/C",
      "def2-TZVPPD/C", "def2-QZVP/C", "def2-QZVPP/C", "def2-QZVPPD/C"};
  const auto key = detail::lowercase(input);
  for (const auto& name : names)
    if (name.substr(name.find('/')) == suffix && detail::lowercase(name) == key) return name;
  throw std::invalid_argument("Unknown " + suffix + " auxiliary basis '" + input + "'");
}

// Validates every assignment, including names shadowed by finer overrides.
std::vector<std::string> resolve_names(const Molecule& molecule, const AuxiliaryBasisOptions& a,
                                       double cutoff, const std::string& suffix) {
  if (suffix.empty()) {
    if (!a.name.empty() || !a.element_bases.empty() || !a.atom_bases.empty() || cutoff != 1e-12)
      throw std::invalid_argument("Auxiliary basis and fitting options require an RI- method");
    return {};
  }
  if (!(cutoff > 0 && cutoff < 1))
    throw std::invalid_argument("RI metric cutoff must be between zero and one");
  const auto n = molecule.atoms.size();
  if (!a.atom_bases.empty() && a.atom_bases.size() != n)
    throw std::invalid_argument("Expected one auxiliary basis slot per atom");
  std::map<int, std::string> elements;
  for (const auto& e : a.element_bases) {
    const int z = atomic_number(e.element);
    if (!z || !elements.emplace(z, auxiliary_name(e.name, suffix)).second)
      throw std::invalid_argument("Unknown or duplicate auxiliary element " + e.element);
  }
  std::vector<std::string> names(n, a.name.empty() ? "" : auxiliary_name(a.name, suffix));
  for (size_t i = 0; i < n; ++i) {
    const int z = molecule.atoms[i].atomic_number;
    if (elements.count(z)) names[i] = elements.at(z);
    if (!a.atom_bases.empty() && !a.atom_bases[i].empty())
      names[i] = auxiliary_name(a.atom_bases[i], suffix);
    if (names[i].empty())
      throw std::invalid_argument("Missing " + suffix + " auxiliary basis for atom " +
                                  std::to_string(i + 1));
  }
  return names;
}

}  // namespace

std::vector<std::string> resolve_auxiliary_basis(const Molecule& molecule,
                                                 const CorrelationIntegralOptions& options) {
  return resolve_names(molecule, options.auxiliary, options.metric_cutoff, options.ri ? "/C" : "");
}

std::vector<std::string> resolve_scf_auxiliary_basis(const Molecule& molecule,
                                                     const ScfIntegralOptions& options) {
  const auto mode = options.mode;
  const auto suffix = mode == ScfIntegralMode::ri_j ? "/J" :
                      mode == ScfIntegralMode::ri_jk ? "/JK" : "";
  return resolve_names(molecule, options.auxiliary, options.metric_cutoff, suffix);
}

namespace detail {

BasisSet load_auxiliary(const Molecule& mol, const std::vector<std::string>& names,
                        const ProgressCallback& progress) {
  if (names.empty() || names.size() != mol.atoms.size())
    throw std::invalid_argument("Expected an auxiliary basis for each atom");
  std::map<std::string, ElementShells> cache;
  std::vector<Shell> shells;
  for (size_t i = 0; i < names.size(); ++i) {
    const auto& atom = mol.atoms[i];
    const auto& element = libint2::chemistry::get_element_info().at(atom.atomic_number - 1).symbol;
    const auto& name = names[i];
    if (!cache.count(name)) {
      const auto slash = name.find('/');
      const auto suffix = name.substr(slash);
      const auto stem = lowercase(name.substr(0, slash)) +
                        (suffix == "/C" ? "-ri" : suffix == "/J" ? "-jfit" : "-jkfit");
      cache[name] = read_basis_file((basis_directory() / "aux" / (stem + ".g94")).string(),
                                    stem, true).first;
    }
    const auto& source = cache.at(name).at(atom.atomic_number);
    const auto label = "atom " + std::to_string(i + 1) + " " + element + " " + name;
    if (source.empty()) throw std::runtime_error("Missing auxiliary shells for " + label);
    int required = 0;
    size_t functions = 0;
    for (auto shell : source) {
      required = std::max(required, shell.contr.front().l);
      functions += shell.size();
      shell.move({atom.x, atom.y, atom.z});
      shells.push_back(std::move(shell));
    }
    if (required > TSCF_RI_MAX_AM)
      throw std::runtime_error("RI " + label + " requires l=" + std::to_string(required) +
          ", build limit " + std::to_string(TSCF_RI_MAX_AM) +
          ". Reconfigure with -DTSCF_LIBINT2_RI_MAX_AM=" + std::to_string(required));
    if (progress) progress(AuxiliaryAssignment{i + 1, element, name, functions});
  }
  return BasisSet(std::move(shells));
}

}  // namespace detail
}  // namespace tscf
