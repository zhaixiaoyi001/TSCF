file(READ "${INPUT}" water)
set(suite "${CMAKE_CURRENT_BINARY_DIR}/ccsd-cli-test")
file(MAKE_DIRECTORY "${suite}/jobs" "${suite}/work")

function(run_case name input)
    file(WRITE "${suite}/jobs/${name}.inp" "${input}")
    execute_process(COMMAND "${TSCF}" "../jobs/${name}.inp"
        WORKING_DIRECTORY "${suite}/work"
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "${name} failed (${status})\n${output}${error}")
    endif()
    foreach(pattern IN LISTS ARGN)
        if(NOT output MATCHES "${pattern}")
            message(FATAL_ERROR "${name} is missing pattern '${pattern}'\n${output}${error}")
        endif()
    endforeach()
endfunction()

function(reject_case name input pattern)
    file(WRITE "${suite}/jobs/${name}.inp" "${input}")
    execute_process(COMMAND "${TSCF}" "../jobs/${name}.inp"
        WORKING_DIRECTORY "${suite}/work"
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(status EQUAL 0 OR NOT error MATCHES "${pattern}")
        message(FATAL_ERROR "${name} did not fail as expected (${status})\n${output}${error}")
    endif()
endfunction()

string(REPLACE "! MP2" "! CCSD" ccsd "${water}")
run_case(ccsd-frozen "${ccsd}" "Total energy = -76[.]242896[56]")
string(REPLACE "0 1\n" "0 1\n%ccsd\nfull\n%end\n" ccsd_full "${ccsd}")
run_case(ccsd-full "${ccsd_full}" "Total energy = -76[.]244954[12]")

string(REPLACE "! MP2" "! CCSD(T)" ccsd_t "${water}")
run_case(ccsd-t-frozen "${ccsd_t}" "CCSD[(]T[)] mode = Frozen core"
    "CCSD correlation energy = -0[.]239542" "[(]T[)] correction energy = -0[.]0064244"
    "Total energy = -76[.]24932" "CCSD[(]T[)] triples correction completed")
string(REPLACE "! CCSD aug-cc-pVDZ" "! aug-cc-pVDZ cCsD(t)" ccsd_t_full "${ccsd_full}")
run_case(ccsd-t-full "${ccsd_t_full}" "CCSD[(]T[)] mode = Full"
    "CCSD correlation energy = -0[.]241600" "[(]T[)] correction energy = -0[.]0064538"
    "Total energy = -76[.]25140")

string(REPLACE "! MP2" "! RHF" rhf "${water}")
run_case(rhf "${rhf}" "orbital basis set rank = 41" "Hartree-Fock energy = -76[.]0033540")
string(REPLACE "! RHF aug-cc-pVDZ" "! RHF" method_only "${rhf}")
set(group "%BaSiS\n  C, n, o,h AuG-Cc-pVDZ\n  Au unused-basis-name\n%EnD\n")
string(REPLACE "0 1\n" "0 1\n${group}" grouped "${method_only}")
run_case(rhf-by-element "${grouped}" "orbital basis set rank = 41" "Hartree-Fock energy = -76[.]0033540")

set(hi [=[! CCSD(T)
%np 1
%mem 2GB
0 1
%basis
    I cc-pVDZ-PP
    H cc-pVDZ
%end
%xyz
H 0 0 0
I 0 0 1.61
%xyz
]=])
run_case(hi-mixed "${hi}" "# of electrons = 26" "orbital basis set rank = 28"
    "ECP on atom 2 replaces 28 core electrons" "Frozen occupied orbitals = 4"
    "[(]T[)] correction energy = -0[.]00238165" "Total energy = -295[.]37583")

string(REPLACE "0 1\n" "0 1\n%mp2\nnatural-orbitals\n%end\n" mp2 "${water}")
run_case(mp2 "${mp2}" "Total energy = -76[.]235819[45]")
foreach(orbitals IN ITEMS hf.molden mp2-no.molden)
    file(READ "${suite}/work/${orbitals}" molden)
    if(NOT molden MATCHES "\\[MO\\]")
        message(FATAL_ERROR "Missing molecular orbitals in ${orbitals}")
    endif()
endforeach()

set(co [=[! MP2
%np 1
%mem 2GB
0 1
%basis
    C 6-31G*
    O cc-pVDZ
%end
%mp2
    natural-orbitals
%end
%xyz
C 0 0 0
O 0 0 1.128
%xyz
]=])
run_case(co-mixed "${co}" "orbital basis set rank = 29" "Hartree-Fock energy = -112[.]7468596"
    "wrote HF orbitals to hf[.]molden" "wrote MP2 natural orbitals to mp2-no[.]molden")
foreach(orbitals IN ITEMS hf.molden mp2-no.molden)
    file(READ "${suite}/work/${orbitals}" molden)
    if(NOT molden MATCHES "\n +30 +[-0-9.]" OR molden MATCHES "\\[5D")
        message(FATAL_ERROR "Expected 30 Cartesian-basis rows in mixed CO ${orbitals}")
    endif()
endforeach()

string(REPLACE "full\n" "full frozen-core\n" conflicting "${ccsd_full}")
reject_case(ccsd-conflict "${conflicting}" "duplicate or conflicting CCSD core mode")
reject_case(no-basis "${method_only}" "expected a basis in the ! line or a %basis block")
string(REPLACE "! RHF\n" "! RHF aug-cc-pVDZ\n" conflicting_basis "${grouped}")
reject_case(basis-conflict "${conflicting_basis}" "%basis requires a method-only ! line")

function(reject_basis name block pattern)
    string(REPLACE "0 1\n" "0 1\n${block}" invalid "${method_only}")
    reject_case("${name}" "${invalid}" "${pattern}")
endfunction()

reject_basis(missing-element "%basis\nO aug-cc-pVDZ\n%end\n" "Missing basis assignment for H")
reject_basis(missing-orbitals "%basis\nO aug-cc-pVDZ\nH cc-pVDZ-PP\n%end\n" "Missing orbital basis for H.*cc-pvdz-pp")
reject_basis(duplicate-element "%basis\nO,H aug-cc-pVDZ\nh sto-3g\n%end\n" "duplicate basis assignment")
reject_basis(unknown-element "%basis\nO,Xx,H aug-cc-pVDZ\n%end\n" "unknown basis element 'Xx'")
reject_basis(empty-field "%basis\nO,,H aug-cc-pVDZ\n%end\n" "empty element in %basis list")
reject_basis(empty-block "%basis\n%end\n" "%basis block requires an element")
reject_basis(duplicate-block "${group}${group}" "duplicate %basis block")
reject_basis(unterminated-block "%basis\nO,H aug-cc-pVDZ\n" "expected %end for %basis block")
