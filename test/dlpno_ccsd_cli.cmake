# Exercises both local CC methods and verifies diagnostics before export.
set(suite local-cc-cli)
include("${CMAKE_CURRENT_LIST_DIR}/cli_job.cmake")
read_cli_input("${SOURCE}/test/h2o-dlpno-ccsd.inp" four)
read_cli_input("${SOURCE}/test/h2o-ri-dlpno-ccsd.inp" ri)
job(normal "${four}" 0 "SCF base preset = VeryTight" "TCutPairs = 0[.]0001"
    "TCutPNO = 3[.]33e-07" "diagonal TCutPNO = 9[.]99e-09" "Local CC workers 4" "R1 = " "R2 = " "Strong pair energy"
    "Weak pair energy" "Eliminated pair energy" "Dipole correction" "PNO correction"
    "DLPNO-CCSD correlation energy = -0[.]21116" "Total energy = -76[.]2379")
job(tight "${ri}" 0 "RI-DLPNO-CCSD" "TCutPairs = 1e-05" "TCutPNO = 1e-08"
    "TCutMKN = 0[.]001" "DLPNO-CCSD correlation energy = -0[.]21131")
string(REPLACE "0 1" "%ccsd\nfull\n%end\n%DLPNO\nLoosePNO\nTCutPairs 1\nTCutPairsMP2 0\nCCEnergyTol 1e-10\nCCR1Tol 1e-8\nCCR2Tol 2e-8\n%end\n0 1" weak "${four}")
job(weak "${weak}" 0 "Frozen occupied orbitals = 0" "weak / strong = 0 / 0 / 10 / 5"
    "CCEnergyTol = 1e-10, CCR1Tol = 1e-08, CCR2Tol = 2e-08")
# Replaces one local setting in an otherwise valid water input.
function(reject_local name setting pattern)
    string(REPLACE "0 1" "%DLPNO\n${setting}\n%end\n0 1" bad "${four}")
    job("${name}" "${bad}" 1 "${pattern}")
endfunction()
reject_local(mp2-limit "MaxIter 1" "DLPNO-MP2 did not converge after 1")
reject_local(cc-limit "CCMaxIter 1" "DLPNO-CCSD did not converge after 1")
reject_local(ri-only "TCutMKN 0" "TCutMKN requires")
reject_local(tolerance "CCR2Tol 0" "invalid value")
reject_local(iterations "CCMaxIter 0" "positive iteration limit")
string(REPLACE "RI-DLPNO-CCSD" "DLPNO-CCSD" extra "${ri}")
job(extra "${extra}" 1 "Auxiliary basis requires")
string(REPLACE " cc-pVDZ/C" "" missing "${ri}")
job(missing "${missing}" 1 "Missing /C auxiliary basis")
