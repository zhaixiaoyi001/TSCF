# Exercises both local CC methods and verifies diagnostics before export.
set(suite local-cc-cli)
include("${CMAKE_CURRENT_LIST_DIR}/cli_job.cmake")
read_cli_input("${SOURCE}/test/h2o-dlpno-ccsd.inp" four)
read_cli_input("${SOURCE}/test/h2o-ri-dlpno-ccsd.inp" ri)
set(saved_limit "$ENV{OMP_THREAD_LIMIT}")
set(ENV{OMP_THREAD_LIMIT} 2)
job(thread-limit "${four}" 1 "requested threads 4 exceed OpenMP thread limit 2")
set(ENV{OMP_THREAD_LIMIT} "${saved_limit}")
job(normal "${four}" 0 "SCF base preset = VeryTight" "PNO base preset = NormalPNO"
    "CCSD model = semicanonical MP2, energy-only weak pairs" "TCutPairs = 0[.]0001"
    "TCutPNOSingles = 9[.]99e-09" "diagonal TCutPNO = 3[.]33e-07" "Local CC workers 4" "R1 = " "R2 = " "Strong pair energy"
    "Weak pair energy" "Eliminated pair energy" "Dipole correction" "PNO correction"
    "DLPNO-CCSD correlation energy = -0[.]21114180" "Total energy = -76[.]2379499")
job(tight "${ri}" 0 "RI-DLPNO-CCSD" "TCutPairs = 1e-05" "TCutPNO = 1e-08"
    "TCutMKN = 0[.]001" "DLPNO-CCSD correlation energy = -0[.]21131376")
# A one-step MP2 limit would prevent an iterative guess from converging.
string(REPLACE "TightPNO" "MaxIter 1\n    TScalePNOCore 1\n    TCutDOij 0\n    NormalPNO" explicit "${ri}")
job(explicit-normal "${explicit}" 0 "PNO base preset = NormalPNO" "TCutPairs = 0[.]0001"
    "TCutPNOSingles = 3e-10" "diagonal TCutPNO = 1e-08" "TScalePNOCore = 1,"
    "TCutDOij = 0," "DLPNO-CCSD correlation energy")
string(REPLACE "TightPNO" "NormalPNO\n    TCutPairs 1\n    TCutPairsMP2 0" strong_diagonal "${ri}")
job(keep-all "${strong_diagonal}" 0 "weak / strong = 0 / 0 / 6 / 4")
string(REPLACE "TCutPairs 1" "TCutPairs 0" unscreened "${strong_diagonal}")
job(strong-all "${unscreened}" 0 "weak / strong = 0 / 0 / 0 / 10")
# Retain the numerical baseline of the independent RI-JK comparison.
read_cli_input("${SOURCE}/test/orca_normal_pno/H2O.inp" reference)
job(reference "${reference}" 0 "DLPNO-CCSD correlation energy = -0[.]21072451")
string(REPLACE "0 1" "%ccsd\nfull\n%end\n%DLPNO\nLoosePNO\nTCutPairs 1\nTCutPairsMP2 0\nCCEnergyTol 1e-10\nCCR1Tol 1e-8\nCCR2Tol 2e-8\n%end\n0 1" weak "${four}")
job(weak "${weak}" 0 "Frozen occupied orbitals = 0" "weak / strong = 0 / 0 / 10 / 5"
    "CCEnergyTol = 1e-10, CCR1Tol = 1e-08, CCR2Tol = 2e-08")
# Replaces one local setting in an otherwise valid water input.
function(reject_local name setting pattern)
    string(REPLACE "0 1" "%DLPNO\n${setting}\n%end\n0 1" bad "${four}")
    job("${name}" "${bad}" 1 "${pattern}")
endfunction()
reject_local(removed-preset "OrcaNormalPNO" "unknown or incomplete DLPNO setting")
reject_local(cc-limit "CCMaxIter 1" "DLPNO-CCSD did not converge after 1")
reject_local(ri-only "TCutMKN 0" "TCutMKN requires")
reject_local(tolerance "CCR2Tol 0" "invalid value")
reject_local(iterations "CCMaxIter 0" "positive iteration limit")
reject_local(semicore-scale "TScalePNOCore 0" "TScalePNOCore must be in")
string(REPLACE "RI-DLPNO-CCSD" "DLPNO-CCSD" extra "${ri}")
job(extra "${extra}" 1 "Auxiliary basis requires")
string(REPLACE " cc-pVDZ/C" "" missing "${ri}")
job(missing "${missing}" 1 "Missing /C auxiliary basis")

# Zinc has four explicit semicore orbitals outside its frozen [Ne] core.
# Verify CLI defaults, precedence across presets, and both localization paths.
set(zinc "! RI-DLPNO-CCSD def2-SVP def2-SVP/C\n%np 1\n%mem ${cli_memory}\n0 1\n%xyz\nZn 0 0 0\n%xyz\n")
job(zinc "${zinc}" 0 "TScalePNOCore = 0[.]01" "semicore TCutPNO = 3[.]33e-09"
    "semicore TCutPNOSingles = 9[.]99e-11" "Semicore occupied orbitals = 4"
    "Frozen occupied orbitals = 5")
string(REPLACE "0 1" "%DLPNO\nTScalePNOCore 1\nNormalPNO\n%end\n0 1" zinc_legacy "${zinc}")
job(zinc-legacy "${zinc_legacy}" 0 "TScalePNOCore = 1," "Semicore occupied orbitals = 0"
    "Frozen occupied orbitals = 5")
string(REPLACE "0 1" "%DLPNO\nLocalize false\n%end\n0 1" zinc_canonical "${zinc}")
job(zinc-canonical "${zinc_canonical}" 0 "Semicore occupied orbitals = 4")
