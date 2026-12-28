// Orbital locality measures, PAO and fitting domains, and dipole screening.
#pragma once
#include "tscf/dlpno.hpp"
#include "tscf/correlation_integrals.hpp"
#include <map>

namespace tscf::detail {

using Indices = std::vector<Eigen::Index>;

// Owns local whitening factors for one calculation, with a single auxiliary
// basis and cutoff. Moving a factor out also releases its reservation.
class MetricCache {
 public:
  // Future reference counts keyed by fitting domain. A domain missing from
  // a weight map has zero future references.
  using Weights = std::map<Indices, size_t>;

  // Charge both the dense payload and the atom list owned by the map node.
  static size_t entry_bytes(const Indices& atoms, size_t elements);
  // Saves an already computed factor for the next pass.
  void save(const Indices& atoms, Matrix factor);
  // Returns an empty matrix on a miss. Otherwise transfers the stored factor.
  Matrix take(const Indices& atoms);
  // Evicts entries until the next fixed-team workspace fits.
  void trim(size_t limit);
  // Evicts entries until bytes() <= limit, dropping lower-weight entries
  // first, then larger entries (retaining smaller peers), then
  // lexicographically smaller atom lists. Only cached entries are removed;
  // factor values and caller workspaces are unaffected.
  void trim(size_t limit, const Weights& weights);
  // Drops domains not requested by the next pass before reserving scratch.
  template<class Needed>
  void retain(Needed needed) {
    for (auto it = entries_.begin(); it != entries_.end();) {
      if (needed(it->first)) {
        ++it;
      } else {
        bytes_ -= entry_bytes(it->first, it->second.size());
        it = entries_.erase(it);
      }
    }
  }
  // Returns the total reservation of entries still owned by the cache.
  size_t bytes() const { return bytes_; }

 private:
  std::map<Indices, Matrix> entries_;
  size_t bytes_ = 0;
};

struct Locality {
  Matrix occupied_doi, pao_doi, populations;
  Indices pao_atom;
  std::vector<Indices> atom_paos;
};

struct Selection {
  std::vector<Indices> paos, fitting_atoms;  // Per occupied orbital.
  std::vector<Indices> pao_occupied, atom_occupied;  // Reverse maps.
};

// For each auxiliary atom, keep active LMOs followed by only the PAOs
// requested by triples using that atom. Negative entries mark unused PAOs.
struct OrbitalBlock {
  Indices pao_column;
  Eigen::Index width = 0;
  Matrix rows;
};

// Optional handoff from MP2 to triples. Only a triples job retains these
// objects across CC iteration. The DOI flag can enable an otherwise idle grid.
struct TriplesPreparation {
  bool need_doi = false;
  std::unique_ptr<CorrelationIntegrals> fit;
  std::vector<OrbitalBlock> orbital_cache;
  DlpnoOrbitals orbitals;
  Locality locality;
  // Returns the retained orbital, DOI and atom-map payload during CCSD.
  size_t bytes() const;
};

// Runs the MP2 driver and transfers the prepared domains on success.
DlpnoMp2Result local_mp2(const AoIntegrals& ao, const RhfResult& ref,
                        const DlpnoMp2Options& options, const ProgressCallback& progress,
                        TriplesPreparation* triples,
                        std::unique_ptr<CorrelationIntegrals>* handoff = nullptr,
                        MetricCache* metrics = nullptr);

// Runs the CC driver with an optional handoff for the subsequent triples stage.
DlpnoCcsdResult local_ccsd(const AoIntegrals& ao, const RhfResult& ref,
                          const DlpnoCcsdOptions& options, const ProgressCallback& progress,
                          TriplesPreparation* triples);

struct Candidate {
  Eigen::Index i, j;
};

// Evaluates DOI blocks only for active screens. Computes modified atomic
// populations only for RI. Drops optional position matrices if the grid
// needs their workspace.
Locality measure_locality(const AoIntegrals& ao, const RhfResult& ref, const DlpnoOrbitals& o,
                          const DlpnoMp2Options& options, DlpnoTiming& timing,
                          bool triples_doi = false, const ProgressCallback& progress = {},
                          std::array<Matrix, 3>* position = nullptr);

// Expands selected PAOs to whole atoms and selects independent fitting atoms.
// Uses the highest-scoring atom when a cutoff would remove every function.
Selection select_domains(const Locality& data, double pao_cut, double fit_cut);

// Returns the sorted union of two sorted unique domain lists.
Indices domain_union(const Indices& a, const Indices& b);

// Returns whitening matrices in domain order, using the provider's cached
// Coulomb metric and the same relative cutoff used to construct it. The
// caller budgets one square per domain plus metric scratch per worker.
// Consumes matching cache entries when supplied. Changes the provider
// selection and reports new solves on the calling thread in domain order.
std::vector<Matrix> factor_domains(CorrelationIntegrals& provider,
    const std::vector<const Indices*>& domains, double cutoff, int workers,
    const ProgressCallback& progress, MetricCache* cache = nullptr, size_t* hits = nullptr);

// Retains diagonal and nonscreenable pairs. Accounts for discarded pairs
// once, with both occupied orientations included in the dipole estimate.
// If supplied, marks screened slots for later integral-only construction.
std::vector<Candidate> prescreen(const AoIntegrals& ao, const RhfResult& ref,
    const DlpnoOrbitals& o, const Locality& data, const DlpnoMp2Options& options,
    LocalDomains& stats, const std::array<Matrix, 3>* position = nullptr,
    const ProgressCallback& progress = {}, std::vector<bool>* screened = nullptr);

}  // namespace tscf::detail
