// Orbital locality measures, atom-complete PAO domains and dipole screening.
#pragma once
#include "tscf/dlpno.hpp"

namespace tscf::detail {

using Indices = std::vector<Eigen::Index>;

struct Locality {
  Matrix occupied_doi, pao_doi, populations;
  Indices pao_atom;
  std::vector<Indices> atom_paos;
};

struct Selection {
  std::vector<Indices> paos, fitting_atoms;  // Per occupied orbital.
  std::vector<Indices> pao_occupied, atom_occupied;  // Reverse maps.
};

// Optional handoff from MP2 to triples. Only a triples job retains these
// objects across CC iteration. The DOI flag can enable an otherwise idle grid.
struct TriplesPreparation {
  bool need_doi = false;
  DlpnoOrbitals orbitals;
  Locality locality;
  // Returns the retained orbital, DOI and atom-map payload during CCSD.
  size_t bytes() const;
};

// Runs the MP2 driver and transfers the prepared domains on success.
DlpnoMp2Result local_mp2(const AoIntegrals& ao, const RhfResult& ref,
                        const DlpnoMp2Options& options, const ProgressCallback& progress,
                        TriplesPreparation* triples);

// Runs the CC driver with an optional handoff for the subsequent triples stage.
DlpnoCcsdResult local_ccsd(const AoIntegrals& ao, const RhfResult& ref,
                          const DlpnoCcsdOptions& options, const ProgressCallback& progress,
                          TriplesPreparation* triples);

struct Candidate {
  Eigen::Index i, j;
};

// Evaluates DOI blocks only for active screens. Computes modified atomic
// populations only for RI. Adjusts grid workers and tile size to the budget.
Locality measure_locality(const AoIntegrals& ao, const RhfResult& ref, const DlpnoOrbitals& o,
                          const DlpnoMp2Options& options, DlpnoTiming& timing,
                          bool triples_doi = false);

// Expands selected PAOs to whole atoms and selects independent fitting atoms.
// Uses the highest-scoring atom when a cutoff would remove every function.
Selection select_domains(const Locality& data, double pao_cut, double fit_cut);

// Returns the sorted union of two sorted unique domain lists.
Indices domain_union(const Indices& a, const Indices& b);

// Retains diagonal and nonscreenable pairs. Accounts for discarded pairs
// once, with both occupied orientations included in the dipole estimate.
std::vector<Candidate> prescreen(const AoIntegrals& ao, const RhfResult& ref,
    const DlpnoOrbitals& o, const Locality& data, const DlpnoMp2Options& options,
    LocalDomains& stats);

}  // namespace tscf::detail
