#include "input.hpp"

#include "memory_limit.hpp"

#include <libint2/atom.h>

#include <charconv>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace tscf::cli {
namespace {

std::string lowercase(std::string text) {
  for (auto& ch : text) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return text;
}

bool whitespace(char ch) { return std::isspace(static_cast<unsigned char>(ch)) != 0; }

class Input {
 public:
  explicit Input(const std::filesystem::path& filename) : filename_(filename), stream_(filename) {
    if (!stream_) throw std::runtime_error("Could not open input file " + filename_.string());
  }

  bool next() {
    ++line_number_;
    if (!std::getline(stream_, line)) {
      if (stream_.bad()) fail("could not read input");
      return false;
    }
    const auto start = line.find_first_not_of(" \t\r");
    if (start == std::string::npos) {
      line.clear();
    } else {
      line.erase(line.find_last_not_of(" \t\r") + 1);
      line.erase(0, start);
    }
    return true;
  }

  void require(std::string_view description) {
    if (!next()) fail("expected " + std::string(description));
  }

  [[noreturn]] void fail(const std::string& message) const {
    throw std::invalid_argument(filename_.string() + ":" + std::to_string(line_number_) +
                                ": " + message);
  }

  std::string line;

 private:
  std::filesystem::path filename_;
  std::ifstream stream_;
  size_t line_number_ = 0;
};

std::vector<std::string> words(const std::string& line) {
  std::istringstream input(line);
  std::vector<std::string> tokens;
  std::string token;
  while (input >> token) tokens.push_back(std::move(token));
  return tokens;
}

template <typename Integer>
Integer parse_integer(const Input& input, std::string_view text, const char* description) {
  if (!text.empty() && text.front() == '+') {
    text.remove_prefix(1);
    if (!text.empty() && text.front() == '-') input.fail(description);
  }
  if (text.empty()) input.fail(description);
  Integer value;
  const auto end = text.data() + text.size();
  const auto [parsed, error] = std::from_chars(text.data(), end, value);
  if (error != std::errc{} || parsed != end) input.fail(description);
  return value;
}

std::optional<Method> parse_method(const std::string& token) {
  const auto method = lowercase(token);
  if (method == "hf" || method == "rhf") return Method::rhf;
  if (method == "mp2") return Method::mp2;
  if (method == "ccsd") return Method::ccsd;
  return std::nullopt;
}

void read_method_and_basis(Input& input, Job& job) {
  input.require("a method and basis line starting with !");
  if (input.line.empty() || input.line.front() != '!')
    input.fail("expected ! followed by a method and a basis");
  const auto tokens = words(input.line.substr(1));
  if (tokens.size() != 2) input.fail("expected one method and one basis after !");
  const auto first = parse_method(tokens[0]);
  const auto second = parse_method(tokens[1]);
  if (first.has_value() == second.has_value())
    input.fail("expected exactly one method (HF, RHF, MP2, or CCSD) and one basis");
  job.method = first ? *first : *second;
  job.basis.name = first ? tokens[1] : tokens[0];
}

int read_threads(Input& input) {
  input.require("%np N");
  const auto tokens = words(input.line);
  constexpr auto description = "expected %np with an integer from 1 to 65536";
  if (tokens.size() != 2 || lowercase(tokens[0]) != "%np") input.fail(description);
  const int threads = parse_integer<int>(input, tokens[1], description);
  if (threads < 1 || threads > 65536) input.fail(description);
  return threads;
}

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

void read_charge_and_multiplicity(Input& input, Molecule& molecule) {
  input.require("charge and multiplicity");
  const auto tokens = words(input.line);
  if (tokens.size() != 2) input.fail("expected charge and multiplicity as two integers");
  molecule.charge = parse_integer<int>(input, tokens[0], "expected integer charge");
  molecule.multiplicity = parse_integer<int>(input, tokens[1], "expected positive multiplicity");
  if (molecule.multiplicity < 1) input.fail("expected positive multiplicity");
}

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
    if (quoted) input.fail("unterminated quoted ECP filename");
    tokens.push_back(std::move(token));
  }
  return tokens;
}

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

void read_geometry(Input& input, Molecule& molecule) {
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
    if (!(row >> symbol >> x >> y >> z) || (row >> extra) ||
        !std::isfinite(x * angstrom_to_bohr) || !std::isfinite(y * angstrom_to_bohr) ||
        !std::isfinite(z * angstrom_to_bohr))
      input.fail("expected an element symbol and three finite Cartesian coordinates");
    const int element = atomic_number(symbol);
    if (element == 0) input.fail("unknown element '" + symbol + "'");
    molecule.atoms.push_back({element, x * angstrom_to_bohr, y * angstrom_to_bohr,
                              z * angstrom_to_bohr});
  }
  input.fail("expected closing %xyz");
}

}  // namespace

Job read_job(const std::filesystem::path& filename) {
  if (lowercase(filename.extension().string()) != ".inp")
    throw std::invalid_argument("Expected a .inp input file");
  Input input(filename);
  Job job{};
  read_method_and_basis(input, job);
  if (job.method == Method::ccsd)
    job.ccsd.scratch_directory = std::filesystem::absolute(filename).parent_path() / "tmp";
  job.threads = read_threads(input);
  job.memory_limit = apply_memory_limit(read_memory(input));
  read_charge_and_multiplicity(input, job.molecule);

  bool seen_mp2 = false;
  bool seen_ccsd = false;
  bool seen_ecp = false;
  while (input.next()) {
    if (input.line.empty()) continue;
    const auto marker = lowercase(input.line.substr(0, input.line.find_first_of(" \t\r")));
    if (marker == "%xyz") {
      if (lowercase(input.line) != "%xyz") input.fail("%xyz must be on its own line");
      read_geometry(input, job.molecule);
      return job;
    }
    if (marker == "%mp2") {
      if (lowercase(input.line) != "%mp2") input.fail("%mp2 must be on its own line");
      if (seen_mp2) input.fail("duplicate %mp2 block");
      if (job.method != Method::mp2) input.fail("%mp2 options require the MP2 method");
      seen_mp2 = true;
      read_mp2_options(input, job.mp2);
    } else if (marker == "%ccsd") {
      if (lowercase(input.line) != "%ccsd") input.fail("%ccsd must be on its own line");
      if (seen_ccsd) input.fail("duplicate %ccsd block");
      if (job.method != Method::ccsd) input.fail("%ccsd options require the CCSD method");
      seen_ccsd = true;
      read_ccsd_options(input, job.ccsd);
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
