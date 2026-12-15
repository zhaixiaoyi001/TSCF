// Reads input records and validates the header shared by the CLI and launcher.
#pragma once

#include <charconv>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tscf::cli {

enum class Method { rhf, mp2, ri_mp2, dlpno_mp2, ri_dlpno_mp2, ccsd, ccsd_t,
                    dlpno_ccsd, ri_dlpno_ccsd, dlpno_t0, ri_dlpno_t0,
                    dlpno_t, ri_dlpno_t };

// Folds directive and keyword text for case-insensitive matching.
inline std::string lowercase(std::string text) {
  for (auto& ch : text) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return text;
}

// Tracks the current record and line number while keeping raw text
// for the report.
class Input {
 public:
  // Opens the input in binary mode to preserve its original line endings.
  explicit Input(const std::filesystem::path& filename) : filename_(filename) {
    if (lowercase(filename.extension().string()) != ".inp")
      throw std::invalid_argument("Expected a .inp input file");
    stream_.open(filename, std::ios::binary);
    if (!stream_) throw std::runtime_error("Could not open input file " + filename_.string());
  }

  // Advances to the next line and trims its parsing copy. Returns false at EOF.
  bool next() {
    if (!read_line()) return false;
    const auto start = line.find_first_not_of(" \t\r");
    if (start == std::string::npos) {
      line.clear();
    } else {
      line.erase(line.find_last_not_of(" \t\r") + 1);
      line.erase(0, start);
    }
    return true;
  }

  // Reads a required line or raises a diagnostic using
  // the expected description.
  void require(std::string_view description) {
    if (!next()) fail("expected " + std::string(description));
  }

  // Drains the input and transfers ownership of the accumulated original text.
  std::string take_text() {
    while (read_line()) {}
    return std::move(text_);
  }

  // Throws a parse error with the current filename and line number.
  [[noreturn]] void fail(const std::string& message) const {
    throw std::invalid_argument(filename_.string() + ":" + std::to_string(line_number_) +
                                ": " + message);
  }

  std::string line;

 private:
  // Reads one raw record, retaining whether its newline was present. Throws
  // on I/O failure.
  bool read_line() {
    ++line_number_;
    if (!std::getline(stream_, line)) {
      if (stream_.bad()) fail("could not read input");
      return false;
    }
    text_ += line;
    if (!stream_.eof()) text_ += '\n';
    return true;
  }

  std::filesystem::path filename_;
  std::ifstream stream_;
  std::string text_;
  size_t line_number_ = 0;
};

// Splits a record into whitespace-delimited tokens.
inline std::vector<std::string> words(const std::string& line) {
  std::istringstream input(line);
  std::vector<std::string> tokens;
  std::string token;
  while (input >> token) tokens.push_back(std::move(token));
  return tokens;
}

// Parses an entire decimal token as the requested integer type, including an
// optional leading plus. Reports syntax and range errors at the input line.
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

// Resolves a supported method keyword, including the HF alias for RHF.
inline std::optional<Method> parse_method(const std::string& token) {
  const auto method = lowercase(token);
  if (method == "hf" || method == "rhf") return Method::rhf;
  if (method == "mp2") return Method::mp2;
  if (method == "ri-mp2") return Method::ri_mp2;
  if (method == "dlpno-mp2") return Method::dlpno_mp2;
  if (method == "ri-dlpno-mp2") return Method::ri_dlpno_mp2;
  if (method == "dlpno-ccsd") return Method::dlpno_ccsd;
  if (method == "ri-dlpno-ccsd") return Method::ri_dlpno_ccsd;
  if (method == "dlpno-ccsd(t0)") return Method::dlpno_t0;
  if (method == "ri-dlpno-ccsd(t0)") return Method::ri_dlpno_t0;
  if (method == "dlpno-ccsd(t)") return Method::dlpno_t;
  if (method == "ri-dlpno-ccsd(t)") return Method::ri_dlpno_t;
  if (method == "ccsd") return Method::ccsd;
  if (method == "ccsd(t)") return Method::ccsd_t;
  return std::nullopt;
}

// Recognizes the SCF suffix in a case-folded simple input keyword.
inline bool has_scf_suffix(std::string_view key) {
  return key.size() > 3 && key.substr(key.size() - 3) == "scf";
}

// Options shared by the launcher and worker when parsing the method line.
struct JobHeader {
  std::string scf_keyword, scf_auxiliary;
  bool debug = false;
};

// Separates the method, SCF controls and purpose-specific bases in any order.
// Returns an optional SCF preset token for the calculation process.
// The launcher consumes the same record without needing to load any basis.
inline std::string read_method_and_basis(Input& input, Method& method, std::string& basis,
                                         std::string& auxiliary, JobHeader& header) {
  input.require("a method line starting with !");
  if (input.line.empty() || input.line.front() != '!')
    input.fail("expected ! followed by a method and an optional basis");
  std::optional<Method> found;
  std::string preset;
  for (const auto& token : words(input.line.substr(1))) {
    if (auto value = parse_method(token)) {
      if (found) input.fail("expected exactly one method");
      found = value;
    } else {
      const auto key = lowercase(token);
      if (key == "debug") {
        if (header.debug) input.fail("duplicate debug keyword on ! line");
        header.debug = true;
        continue;
      }
      if (has_scf_suffix(key)) {
        if (!preset.empty()) input.fail("duplicate SCF convergence preset on ! line");
        preset = key;
        continue;
      }
      if (key == "ri-j" || key == "ri-jk") {
        if (!header.scf_keyword.empty()) input.fail("duplicate or conflicting RI-J and RI-JK options");
        header.scf_keyword = key;
        continue;
      }
      const auto slash = key.rfind('/');
      const auto suffix = slash == std::string::npos ? "" : key.substr(slash);
      auto& field = suffix == "/c" ? auxiliary :
                    (suffix == "/j" || suffix == "/jk") ? header.scf_auxiliary : basis;
      if (!field.empty()) input.fail("duplicate basis or unknown method '" + token + "'");
      field = token;
    }
  }
  if (!found) input.fail("unknown method or missing method");
  method = *found;
  if (!header.scf_auxiliary.empty() && header.scf_keyword.empty())
    input.fail("SCF auxiliary basis requires RI-J or RI-JK");
  if (!auxiliary.empty() && method != Method::ri_mp2 && method != Method::ri_dlpno_mp2 &&
      method != Method::ri_dlpno_ccsd && method != Method::ri_dlpno_t0 && method != Method::ri_dlpno_t)
    input.fail("Auxiliary basis requires an RI- method");
  return preset;
}

// Consumes %np and returns its validated thread count.
inline int read_threads(Input& input) {
  input.require("%np N");
  const auto tokens = words(input.line);
  constexpr auto description = "expected %np with an integer from 1 to 65536";
  if (tokens.size() != 2 || lowercase(tokens[0]) != "%np") input.fail(description);
  const int threads = parse_integer<int>(input, tokens[1], description);
  if (threads < 1 || threads > 65536) input.fail(description);
  return threads;
}

}  // namespace tscf::cli
