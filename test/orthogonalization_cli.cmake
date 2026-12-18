# Molecular overlap controls and post-HF consumers of a rectangular MO frame.
set(suite orthogonalization-cli)
include("${CMAKE_CURRENT_LIST_DIR}/cli_job.cmake")
set(header "%np 1\n%mem ${cli_memory}\n")
set(water [=[0 1
%xyz
O   0.00000  -0.07579  0.00000
H   0.86681   0.60144  0.00000
H  -0.86681   0.60144  0.00000
%xyz
]=])

# Runs water with one block of overlap controls and the given method header.
function(overlap name method options status)
    job("${name}" "! ${method} STO-3G\n${header}%SCF ${options} end\n${water}"
        ${status} ${ARGN})
endfunction()

foreach(method IN ITEMS Auto Symmetric Canonical PartialCholesky)
    string(TOUPPER "${method}" upper)
    overlap("${method}" "debug RHF" "Orthogonalization ${upper} SThreshold=0 MaxCondition 1e10 CholeskyThreshold 1e-9 OrthogonalityTol 1e-11"
        0 "Requested method +${method}" "Retained dimension +7" "Orthogonality residual" "-74[.]942080")
endforeach()
overlap(relative RHF "MaxCondition 4" 0 "orthogonalization = Canonical, removed directions = 1")
overlap(unsafe RHF "Orthogonalization Symmetric SThreshold 0.45" 1 "effective cutoff")
overlap(rank RHF "SThreshold 1" 1 "cannot accommodate")
overlap(method RHF "Orthogonalization Unknown" 1 "unknown orthogonalization")
overlap(negative RHF "SThreshold -1" 1 "nonnegative finite")
overlap(condition RHF "MaxCondition 1" 1 "must exceed 1")
overlap(pivot RHF "CholeskyThreshold 0" 1 "positive finite")
overlap(residual RHF "OrthogonalityTol nan" 1 "positive finite")
overlap(empty RHF "Orthogonalization PartialCholesky CholeskyThreshold 1" 1 "Empty partial")
overlap(strict RHF "Orthogonalization Canonical OrthogonalityTol 1e-30" 1 "initial residual")
overlap(retry RHF "OrthogonalityTol 1e-30" 1 "PartialCholesky AO overlap orthogonality check failed")

# PySCF using the bundled STO-3G file with the lowest overlap eigenvector removed and one frozen core.
foreach(method IN ITEMS MP2 CCSD DLPNO-CCSD)
    set(pattern "DLPNO-CCSD correlation energy")
    if(method STREQUAL "MP2")
        set(pattern "Total energy = -73[.]81494724")
    elseif(method STREQUAL "CCSD")
        set(pattern "Total energy = -73[.]82051616")
    endif()
    overlap("reduced-${method}" "${method}" "SThreshold 0.45" 0
        "removed directions = 1" "Hartree-Fock energy = -73[.]80102313" "${pattern}")
    file(STRINGS "${CMAKE_CURRENT_BINARY_DIR}/${suite}/reduced-${method}/hf.molden" energies REGEX "Ene=")
    list(LENGTH energies rank)
    if(NOT rank EQUAL 6)
        message(FATAL_ERROR "Expected six retained Molden orbitals, got ${rank}")
    endif()
endforeach()

overlap(defaults "debug RHF" "MaxIter 125" 0 "DiffSThresh +1[.]00e-06" "Fock precision cap +N/A"
    "Largest rejected eigenvalue +N/A" "Automatic fallback +No")
overlap(cap "debug RHF" "DiffSThresh=1" 0 "Fock precision cap +1[.]00e-12")
overlap(disabled "debug RHF" "DiffSThresh -1" 0 "Fock precision cap +N/A")
foreach(value IN ITEMS 0 -2 nan inf)
    overlap("invalid-${value}" RHF "DiffSThresh ${value}" 1 "positive finite DiffSThresh")
endforeach()
overlap(pivots "debug RHF" "Orthogonalization PartialCholesky SThreshold 0.45" 0
    "Removed pivots +0" "Subspace eigenvalues removed +1" "Automatic fallback +No")
