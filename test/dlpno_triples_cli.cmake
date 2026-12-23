# Verifies local triples dispatch, parameter scope and CLI failure behavior.
set(suite local-triples-cli)
include("${CMAKE_CURRENT_LIST_DIR}/cli_job.cmake")
read_cli_input("${SOURCE}/test/h2o-dlpno-ccsd-t0.inp" t0)
read_cli_input("${SOURCE}/test/h2o-ri-dlpno-ccsd-t0.inp" ri0)
read_cli_input("${SOURCE}/test/h2o-dlpno-ccsd-t.inp" t)
read_cli_input("${SOURCE}/test/h2o-ri-dlpno-ccsd-t.inp" ri)
# Default reports keep the solver tables and the final energy decomposition.
job(summary "${t}" 0 "PNO base preset = NormalPNO" "=== Local orbitals and PNO-MP2 ==="
    "Boys localization sweeps =" "CCSD model = semicanonical MP2, energy-only weak pairs"
    "=== DLPNO-CCSD ===" "Iter +E[(]CCSD pairs[)] +Delta E +R1 +R2"
    "=== Local triples correction ===" "Refined [(]T0[)] triples = 16"
    "Iter +E[(]T[)] iterative +Delta E +max RMS" "=== Energy summary [(]hartree[)] ==="
    "Hartree-Fock reference = -76[.]02680" "DLPNO-CCSD correlation energy = -0[.]21114180"
    "[(]T[)] correction = -0[.]00302844" "Total energy = -76[.]2409784"
    "=== Timing summary [(]wall time[)] ===")
if(job_output MATCHES "E[(]PNO-MP2[)]|Boys step|CC transform tile|TNO batch|iteration 1 ===|worker-s|workspace bytes|Iteration-space")
    message(FATAL_ERROR "Task diagnostics leaked into the default triples report")
endif()
job(summary_t0 "${t0}" 0 "=== Local triples correction ===" "[(]T0[)] correction = -0[.]00291443")
if(job_output MATCHES "Iterative TNO|E[(]T[)] iterative|TriplesEnergyTol")
    message(FATAL_ERROR "T0 reported an iterative triples pass")
endif()
string(REPLACE "! " "! debug " detailed "${ri0}")
string(REPLACE "TightPNO" "TCutDOTriples 0\n    NormalPNO\n    TCutDOTriplesPre 0" custom "${detailed}")
job(domains-custom "${custom}" 0 "TCutDOTriplesPre = 0, TCutDOTriples = 0")
string(REPLACE "TightPNO" "TightPNO\n    Storage Disk" compact_disk "${ri}")
job(summary_disk "${compact_disk}" 0 "peak disk = 0[.]0*[1-9]" "Triples W/V = disk"
    "Triples T3 = disk" "[(]T[)] correction = -0[.]00304329")
string(REPLACE "0 1" "%DLPNO\nTriplesMaxIter 1\n%end\n0 1" limited "${t}")
job(summary_limit "${limited}" 1 "max RMS" "did not converge after 1")
if(job_output MATCHES "Energy summary|Total energy =")
    message(FATAL_ERROR "Unconverged triples reported a final energy")
endif()

# Detailed mode retains effective options, task progress and profiling counters.
foreach(input IN ITEMS t0 ri0 t ri)
    string(REPLACE "! " "! debug " ${input} "${${input}}")
endforeach()
job(t0 "${t0}" 0 "PNO base preset = NormalPNO" "AutoTriplesPre = 1" "TCutTNOPre = 1e-07" "TCutTNO = 1e-09" "MinTNOs = 9"
    "TCutDOTriplesPre = 0[.]04, TCutDOTriples = 0[.]02"
    "TriplesMaxWeakPairs = 1" "Preliminary TNO ranks" "Refined TNO ranks"
    "[(]T0[)] correction = -0[.]00291443" "Total energy = -76[.]2408644")
# Each local task must publish both resources before its completion line.
foreach(step IN ITEMS "Boys step 1" "PNO-MP2 batch 1 [(][0-9]+ pairs[)]"
                      "CC pair space reconstruction" "DLPNO-CCSD iteration 1"
                      "Refined [(]T0[)] TNO batch 1")
    if(NOT job_output MATCHES "=== ${step} ===\nEstimated peak memory = [^\n]+ GB\nEstimated peak disk = 0 GB\n"
       OR NOT job_output MATCHES "${step} wall time = [0-9.e+-]+ s")
        message(FATAL_ERROR "Missing task footprint or timing for ${step}")
    endif()
endforeach()
if(job_output MATCHES "PNO-MP2 iteration|Local [(]T[)] iterations =")
    message(FATAL_ERROR "T0 reported an unexecuted iterative pass")
endif()
# A redirected job must identify each long pass and reach its reported total.
foreach(stage IN ITEMS "PNO-MP2 screening domains" "PNO-MP2 construction domains"
                       "DLPNO-CCSD integral pairs" "Local triples evaluated")
    if(NOT job_output MATCHES "${stage} completed = 0 / ([1-9][0-9]*)")
        message(FATAL_ERROR "Missing start of ${stage}")
    endif()
    set(total "${CMAKE_MATCH_1}")
    if(NOT job_output MATCHES "${stage} completed = ${total} / ${total}([^0-9]|$)")
        message(FATAL_ERROR "Missing completion of ${stage}")
    endif()
endforeach()
job(ri0 "${ri0}" 0 "PNO base preset = TightPNO" "TCutPre = 1e-07" "TCutMKNTriplesPre = 0[.]1" "TCutMKNTriples = 0[.]01"
    "[(]T0[)] correction = -0[.]00292759")
job(t "${t}" 0 "TriplesMaxIter = 100" "TCutTNOStrongScale = 10" "TCutTNOWeakScale = 100"
    "FCutT = 0[.]001" "TCutIter = 1e-05" "TriplesEnergyTol = 1e-09" "TriplesResidualTol = 1e-07"
    "Iteration-space [(]T0[)]" "max RMS" "[(]T[)] correction = -0[.]00302844"
    "Triples bytes read / written" "Total energy = -76[.]2409784")
job(ri "${ri}" 0 "RI-DLPNO-CCSD[(]T[)]" "AO three-center" "LMO/PAO RI cache bytes"
    "Refined [(]T0[)] starting" "integral transform = [^\n]+ worker-s\nRefined contraction =" "[(]T[)] correction = -0[.]00304329")
string(REPLACE "TightPNO" "TightPNO\n    Storage Disk\n    LocOptimizer Jacobi" disk "${ri}")
job(disk "${disk}" 0 "LocOptimizer = Jacobi" "Estimated peak disk [(]DLPNO-CCSD[)] = 0[.]0*[1-9]"
    "Local [(]T[)] iteration 1 ===\nEstimated peak memory = [^\n]+ GB\nEstimated peak disk = 0[.]0*[1-9]"
    "Triples W/V = disk" "Triples T3 = disk" "[(]T[)] correction = -0[.]00304329")
string(REPLACE "0 1" "%ccsd\nfull\n%end\n%DLPNO\nTCutTNO 2e-9\nTCutDOTriples 0\nLoosePNO\nTriplesMaxWeakPairs 3\nTriplesMaxIter 120\nTCutIter 0\n%end\n0 1" full "${t}")
job(full "${full}" 0 "TCutTNO = 2e-09" "Frozen occupied orbitals = 0" "TriplesMaxIter = 120"
    "TriplesMaxWeakPairs = 3" "TCutDOTriples = 0" "TCutIter = 0")

# Two water molecules 3 angstrom apart distinguish weak edges from pairs
# removed in the coarse MP2 pass. Check occupied triangles before TNO screening.
string(REPLACE "cc-pVDZ" "STO-3G" small "${t}")
string(REPLACE "0 1" "%DLPNO\nNormalPNO\nLEVEL\n%end\n0 1" small "${small}")
string(REPLACE "0.585891936993 0\n%xyz"
    "0.585891936993 0\nO 0 0 3\nH 0.756689922073 0.585891936993 3\nH -0.756689922073 0.585891936993 3\n%xyz"
    dimer "${small}")
# Runs one preset and checks the common iterative TNO cutoffs as well.
function(check_preset level pre coarse singles pre_domain domain counts energy)
    string(REPLACE "LEVEL" "${level}" input "${dimer}")
    job("${level}" "${input}" 0 "PNO base preset = ${level}" "TCutPre = ${pre}"
        "TCutPairsMP2 = ${coarse}" "Iterative TNO cutoffs [(]strong / weak[)] = 1e-08 / 1e-07"
        "Strong-pair Fock with diagonal pair dressing, TCutPNOSingles = ${singles}"
        "TCutDOTriplesPre = ${pre_domain}, TCutDOTriples = ${domain}"
        "Triples candidates / excluded / screened / strong / weak = ${counts} /"
        "DLPNO-CCSD correlation energy = -0[.]${energy}")
endfunction()
# Exercise both deterministic sample decisions on the same occupied graph.
string(REPLACE "LEVEL" "TCutTriplesWeak 1e-30" probe "${dimer}")
job(probe "${probe}" 0 "AutoTriplesPre hits 0 / 8, refine all" "for 32 triples")
string(REPLACE "LEVEL" "AutoTriplesPre false" fixed "${dimer}")
job(fixed "${fixed}" 0 "AutoTriplesPre = 0" "Preliminary [(]T0[)] starting, 32 triples")
string(REPLACE "1e-30" "1" screen "${probe}")
job(screen "${screen}" 0 "AutoTriplesPre hits 8 / 8, continue screening" "36 / 4 / 32 /")
check_preset(LoosePNO 1e-06 0[.]0001 3e-08 0[.]08 0[.]04 "32 / 28" 09236344)
check_preset(NormalPNO 1e-06 1e-05 9[.]99e-09 0[.]04 0[.]02 "36 / 4" 09893196)
check_preset(TightPNO 1e-07 1e-06 3e-09 0[.]02 0[.]01 "84 / 36" 09892626)
check_preset(VeryTightPNO 1e-08 1e-07 3e-10 0[.]02 0[.]01 "112 / 12" 09893872)

string(REPLACE "LEVEL" "TCutPairs 1e-3" capped "${small}")
job(capped "${capped}" 0 "TCutPairsMP2 = 1e-06")
# A pair-domain override leaves both preset triples domains independent.
string(REPLACE "LEVEL" "TCutPairs 2e-6\nTCutDO 0\nMinTNOs 3\nTriplesMaxWeakPairs 0\nTightPNO" linked "${small}")
job(linked "${linked}" 0 "TCutPairs = 2e-06" "TCutPre = 2e-08" "TCutPairsMP2 = 2e-07"
    "TCutDO = 0" "MinTNOs = 3, TriplesMaxWeakPairs = 0"
    "TCutDOTriplesPre = 0[.]02, TCutDOTriples = 0[.]01")
string(REPLACE "TightPNO" "TCutPre 0\nTCutTNO 2e-9\nTCutTNOStrongScale 5\nVeryTightPNO\nTCutPairsMP2 0"
    custom "${ri}")
job(custom "${custom}" 0 "TCutPre = 0," "TCutPairsMP2 = 0," "TCutMKN = 0[.]0001"
    "TCutMKNTriples = 0[.]01" "Iterative TNO cutoffs [(]strong / weak[)] = 1e-08 / 2e-07")

# Adds a single directive to a water job and requires a diagnostic.
function(reject_triples name base directive pattern)
    string(REPLACE "0 1" "%DLPNO\n${directive}\n%end\n0 1" input "${base}")
    job("${name}" "${input}" 1 "${pattern}")
endfunction()
reject_triples(limit "${t}" "TriplesMaxIter 1" "did not converge after 1")
reject_triples(weak "${t}" "TriplesMaxWeakPairs 4" "between 0 and 3")
reject_triples(rank "${t}" "MinTNOs 0" "must be positive")
reject_triples(tolerance "${t}" "TriplesResidualTol 0" "invalid value")
reject_triples(scale "${t}" "TCutTNOStrongScale -2" "nonnegative")
reject_triples(iterative "${t0}" "FCutT 0" "unknown DLPNO")
reject_triples(mkn "${t}" "TCutMKNTriples 0" "requires an RI-")
string(REPLACE "(T0)" "" cc "${t0}")
reject_triples(cc "${cc}" "TCutTNO 0" "unknown DLPNO")

string(REPLACE "TightPNO" "Storage DiSk\nTightPNO" spill "${ri}")
job(spill "${spill}" 0 "Packed AO through MP2 = disk" "Local CC factors = disk"
    "Triples W/V = disk" "Triples T3 = disk" "[(]T[)] correction = -0[.]00304329")
string(REPLACE "0 1" "%DLPNO\nStorage Disk\n%end\n0 1" direct "${t0}")
job(direct "${direct}" 0 "Triples bytes read / written = 0 / 0")
reject_triples(storage "${t}" "Storage Distributed" "Storage expects")
string(REPLACE "TightPNO" "Storage mEmOrY\nTightPNO" resident "${ri}")
job(resident "${resident}" 0 "Packed AO through MP2 = memory" "Local CC factors = memory"
    "Triples W/V = memory" "Triples T3 = memory" "Triples bytes read / written = 0 / 0")
