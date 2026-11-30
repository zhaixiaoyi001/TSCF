file(READ "${INPUT}" water)
set(suite "${CMAKE_CURRENT_BINARY_DIR}/ccsd-cli-test")
file(MAKE_DIRECTORY "${suite}/jobs" "${suite}/work")

function(run_case name input pattern)
    file(WRITE "${suite}/jobs/${name}.inp" "${input}")
    execute_process(COMMAND "${TSCF}" "../jobs/${name}.inp"
        WORKING_DIRECTORY "${suite}/work"
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT status EQUAL 0 OR NOT output MATCHES "${pattern}")
        message(FATAL_ERROR "${name} failed (${status})\n${output}${error}")
    endif()
endfunction()

string(REPLACE "! MP2" "! CCSD" ccsd "${water}")
run_case(ccsd-frozen "${ccsd}" "Total energy = -76[.]242896[56]")
string(REPLACE "0 1\n" "0 1\n%ccsd\nfull\n%end\n" ccsd_full "${ccsd}")
run_case(ccsd-full "${ccsd_full}" "Total energy = -76[.]244954[12]")

string(REPLACE "! MP2" "! RHF" rhf "${water}")
run_case(rhf "${rhf}" "Hartree-Fock energy = -76[.]0033540")
string(REPLACE "0 1\n" "0 1\n%mp2\nnatural-orbitals\n%end\n" mp2 "${water}")
run_case(mp2 "${mp2}" "Total energy = -76[.]235819[45]")
foreach(orbitals IN ITEMS hf.molden mp2-no.molden)
    file(READ "${suite}/work/${orbitals}" molden)
    if(NOT molden MATCHES "\\[MO\\]")
        message(FATAL_ERROR "Missing molecular orbitals in ${orbitals}")
    endif()
endforeach()

string(REPLACE "full\n" "full frozen-core\n" conflicting "${ccsd_full}")
file(WRITE "${suite}/jobs/invalid.inp" "${conflicting}")
execute_process(COMMAND "${TSCF}" "../jobs/invalid.inp"
    WORKING_DIRECTORY "${suite}/work"
    RESULT_VARIABLE status ERROR_VARIABLE error)
if(status EQUAL 0 OR NOT error MATCHES "duplicate or conflicting CCSD core mode")
    message(FATAL_ERROR "Conflicting CCSD options were accepted")
endif()
