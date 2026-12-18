# Exercises the TSCF CLI against generated single-point inputs. The cases check
# report ordering, reference energies, Molden exports, and
# invalid input diagnostics.

include("${CMAKE_CURRENT_LIST_DIR}/cli_job.cmake")
read_cli_input("${INPUT}" water)
set(suite "${CMAKE_CURRENT_BINARY_DIR}/ccsd-cli-test")
file(MAKE_DIRECTORY "${suite}/jobs" "${suite}/work")
set(seconds "[0-9]+[.][0-9][0-9][0-9][0-9][0-9]")
set(job_timing "Total job wall time = (${seconds}) s")
set(memory_number "[0-9]+([.][0-9]+)?(e[-+][0-9]+)?")
set(memory_size " = ${memory_number} GB [(]retained ${memory_number} GB, workspace ${memory_number} GB[)]\nEstimated peak disk [(][^\n]+[)] = ${memory_number} GB\n")
set(ao_memory "Estimated peak memory [(]AO integrals[)]${memory_size}")
set(rhf_memory "Estimated peak memory [(]RHF[)]${memory_size}")
set(mp2_memory "Estimated peak memory [(]MP2[)]${memory_size}")
set(ccsd_memory "Estimated peak memory [(]CCSD[)]${memory_size}")
set(triples_memory "Estimated peak memory [(][(]T[)][)]${memory_size}")
set(export_memory "Estimated peak memory [(]HF Molden export[)]${memory_size}")
string(CONCAT resource_summary "Process address-space limit = [0-9]+([.][0-9]+)? GB\n"
    "${ao_memory}"
    "Number of basis functions = [1-9][0-9]*\nComputing non-negligible shell pairs")
string(CONCAT rhf_heading "\n=== RHF SCF ===\n"
    "SCF base preset = VeryTight\nMaxIter = 125\nConvCheckMode = 0\nOptimizer = Auto\n"
    "TolE convergence threshold = 1[.]000000e-09 hartree\n"
    "TolRMSP convergence threshold = 1[.]000000e-09\n"
    "TolMaxP convergence threshold = 1[.]000000e-08\n"
    "TolErr convergence threshold = 1[.]000000e-08\n"
    "TolG convergence threshold = 2[.]000000e-06 hartree\n"
    "TolX convergence threshold = 2[.]000000e-06 rad\n"
    "Required checks = all of TolE, TolRMSP, TolMaxP, TolErr, TolG, TolX\n"
    "${rhf_memory}overlap condition number = ")
set(rhf_end "\n[*][*] Hartree-Fock energy = [^\n]+\n\n[^\n]")
string(CONCAT ccsd_limits "CCSD energy change convergence threshold = 1[.]000000e-09 hartree\n"
    "CCSD amplitude residual convergence threshold = 1[.]000000e-07\n")

# Runs a successful job and checks common report sections and extra
# patterns in ARGN.
function(run_case name input)
    file(WRITE "${suite}/jobs/${name}.inp" "${input}")
    execute_process(COMMAND "${TSCF}" "../jobs/${name}.inp"
        WORKING_DIRECTORY "${suite}/work"
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "${name} failed (${status})\n${output}${error}")
    endif()
    string(REGEX MATCH "\n%np ([0-9]+)\n" thread_directive "${input}")
    set(threads "${CMAKE_MATCH_1}")
    foreach(pattern IN ITEMS "^Requested CPU threads = ${threads}\n${resource_summary}"
            "${rhf_heading}" "${rhf_end}" "\n${export_memory}wrote HF orbitals" ${ARGN})
        if(NOT output MATCHES "${pattern}")
            message(FATAL_ERROR "${name} is missing pattern '${pattern}'\n${output}${error}")
        endif()
    endforeach()
    if(output MATCHES "wrote MP2 natural orbitals")
        if(NOT output MATCHES
           "wrote HF orbitals to hf[.]molden\nEstimated peak memory [(]MP2 Molden export[)]${memory_size}wrote MP2 natural orbitals to mp2-no[.]molden\n")
            message(FATAL_ERROR "${name} missing MP2 natural orbital export plan\n${output}")
        endif()
        if(NOT output MATCHES "Estimated peak memory [(]MP2[)] = [^ ]+ GB [(]retained ([^ ]+) GB")
            message(FATAL_ERROR "${name} is missing the MP2 retained memory estimate\n${output}")
        endif()
        set(mp2_retained "${CMAKE_MATCH_1}")
        if(NOT output MATCHES "Estimated peak memory [(]HF Molden export[)] = [^ ]+ GB [(]retained ([^ ]+) GB"
           OR NOT CMAKE_MATCH_1 GREATER mp2_retained)
            message(FATAL_ERROR "${name} HF export must include the retained MP2 density\n${output}")
        endif()
    endif()
    # The input echo must preserve the original text and appear
    # before RHF starts.
    set(input_section "\n=== INPUT ===\n${input}")
    if(NOT input MATCHES "\n$")
        string(APPEND input_section "\n")
    endif()
    string(APPEND input_section "\n=== RHF SCF ===\n")
    string(FIND "${output}" "${input_section}" input_position)
    if(input_position EQUAL -1 OR NOT output MATCHES "\nNuclear repulsion energy = [^\n]+\n\n=== INPUT ===\n")
        message(FATAL_ERROR "${name} must echo the input between the nuclear energy and RHF heading\n${output}")
    endif()
    if(output MATCHES "compute_2body_fock:precision|will set Engine::precision as low as|# of integrals =|orbital basis set rank")
        message(FATAL_ERROR "${name} printed a removed diagnostic\n${output}")
    endif()
    string(REGEX MATCHALL "Total job wall time = " job_lines "${output}")
    list(LENGTH job_lines job_count)
    if(NOT job_count EQUAL 1 OR error MATCHES "Total job wall time = " OR
       NOT output MATCHES "\nwrote [^\n]+[.]molden\n\n=== Timing summary" OR
       NOT output MATCHES "\nOther overhead = ${seconds} s\n${job_timing}\n$")
        message(FATAL_ERROR "${name} must report job time once after the last Molden export\n${output}${error}")
    endif()
    set(job_seconds "${CMAKE_MATCH_1}")
    if(output MATCHES "\n(MP2|CCSD|CCSD[(]T[)]) total wall time = (${seconds}) s\n")
        if(CMAKE_MATCH_2 GREATER job_seconds)
            message(FATAL_ERROR "${name} job time is shorter than the method time\n${output}")
        endif()
    endif()
endfunction()

# Requires failure, the expected stderr diagnostic, and one final job timing.
function(reject_case name input pattern)
    file(WRITE "${suite}/jobs/${name}.inp" "${input}")
    execute_process(COMMAND "${TSCF}" "../jobs/${name}.inp"
        WORKING_DIRECTORY "${suite}/work"
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(status EQUAL 0 OR NOT error MATCHES "${pattern}")
        message(FATAL_ERROR "${name} did not fail as expected (${status})\n${output}${error}")
    endif()
    string(REGEX MATCHALL "Total job wall time = " job_lines "${error}")
    list(LENGTH job_lines job_count)
    if(NOT job_count EQUAL 1 OR output MATCHES "Total job wall time = " OR
       NOT error MATCHES "\n${job_timing}\n$")
        message(FATAL_ERROR "${name} must report job time once after the error message\n${output}${error}")
    endif()
endfunction()

execute_process(COMMAND "${TSCF}" --help
    RESULT_VARIABLE help_status OUTPUT_VARIABLE help_output ERROR_VARIABLE help_error)
if(NOT help_status EQUAL 0 OR NOT help_output MATCHES "^Usage:" OR
   help_output MATCHES "Total job wall time" OR NOT help_error STREQUAL "")
    message(FATAL_ERROR "Expected usage without job timing\n${help_output}${help_error}")
endif()

# Compare frozen-core and full coupled cluster runs on the same water geometry.
string(REPLACE "! MP2" "! CCSD" ccsd "${water}")
run_case(ccsd-frozen "${ccsd}" "Total energy = -76[.]242896[56]"
    "\n=== CCSD ===\n${ccsd_limits}${ccsd_memory}CCSD AO-to-MO half transform"
    "CCSD AO-to-MO transformation completed" "CCSD amplitude iteration time = ${seconds} s"
    "CCSD total wall time = ${seconds} s")
string(REPLACE "0 1\n" "0 1\n%ccsd\nfull\n%end\n" ccsd_full "${ccsd}")
run_case(ccsd-full "${ccsd_full}" "Total energy = -76[.]244954[12]")

string(REPLACE "! MP2" "! CCSD(T)" ccsd_t "${water}")
run_case(ccsd-t-frozen "${ccsd_t}" "CCSD[(]T[)] mode = Frozen core"
    "\n=== CCSD[(]T[)] ===\n${ccsd_limits}${ccsd_memory}CCSD AO-to-MO half transform"
    "CCSD correlation energy = -0[.]239542" "[(]T[)] correction energy = -0[.]0064244"
    "Total energy = -76[.]24932" "CCSD amplitude iteration time = ${seconds} s"
    "\n=== [(]T[)] triples correction ===\nTriples threads = 1\n${triples_memory}CCSD[(]T[)] triples correction completed"
    "CCSD[(]T[)] total wall time = ${seconds} s")
string(REPLACE "! CCSD aug-cc-pVDZ" "! aug-cc-pVDZ cCsD(t)" ccsd_t_full "${ccsd_full}")
run_case(ccsd-t-full "${ccsd_t_full}" "CCSD[(]T[)] mode = Full"
    "CCSD correlation energy = -0[.]241600" "[(]T[)] correction energy = -0[.]0064538"
    "Total energy = -76[.]25140")

string(REPLACE "! MP2" "! RHF" rhf "${water}")
run_case(rhf "${rhf}" "Number of basis functions = 41" "Hartree-Fock energy = -76[.]0033540")
string(REPLACE "%mem ${cli_memory}" "%mem 1MB" rhf_low_memory "${rhf}")
reject_case(rhf-low-memory "${rhf_low_memory}" "Memory limit is too small for the current process address space")
string(REPLACE "%np 1" "%np 0" rhf_invalid_threads "${rhf}")
reject_case(rhf-invalid-threads "${rhf_invalid_threads}" "expected %np with an integer from 1 to 65536")
string(REPLACE "! RHF aug-cc-pVDZ" "! RHF" method_only "${rhf}")
set(group "%BaSiS\n  C, n, o,h AuG-Cc-pVDZ\n  Au unused-basis-name\n%EnD\n")
string(REPLACE "0 1\n" "0 1\n${group}" grouped "${method_only}")
string(REPLACE "%mem ${cli_memory}" "%mem 1536MB" grouped_mb "${grouped}")
string(REPLACE "%np 1" "%np 2" grouped_mb "${grouped_mb}")
string(REGEX REPLACE "\n$" "" grouped_mb "${grouped_mb}")
run_case(rhf-by-element "${grouped_mb}"
    "Process address-space limit = 1[.]5 GB\n${ao_memory}Number of basis functions = 41"
    "Hartree-Fock energy = -76[.]0033540")

# Check that each element's basis supplies its own ECP and frozen-core count.
set(hi "! CCSD(T)
%np 1
%mem ${cli_memory}
%SCF Convergence VeryTight ConvCheckMode 0 end
0 1
%basis
    I cc-pVDZ-PP
    H cc-pVDZ
%end
%xyz
H 0 0 0
I 0 0 1.61
%xyz
")
run_case(hi-mixed "${hi}" "# of electrons = 26"
    "Process address-space limit = 6 GB\n${ao_memory}Number of basis functions = 28"
    "ECP on atom 2 replaces 28 core electrons" "Frozen occupied orbitals = 4"
    "[(]T[)] correction energy = -0[.]00238165" "Total energy = -295[.]37583")

string(REPLACE "0 1\n" "0 1\n%mp2\nnatural-orbitals\n%end\n" mp2 "${water}")
run_case(mp2 "${mp2}" "Total energy = -76[.]235819[45]"
    "\n=== MP2 ===\n${mp2_memory}Starting MP2 AO-to-MO transformation"
    "MP2 AO-to-MO transformation time = ${seconds} s" "MP2 correlation energy time = ${seconds} s"
    "MP2 density matrix time = ${seconds} s" "MP2 total wall time = ${seconds} s")
foreach(orbitals IN ITEMS hf.molden mp2-no.molden)
    file(READ "${suite}/work/${orbitals}" molden)
    if(NOT molden MATCHES "\\[MO\\]")
        message(FATAL_ERROR "Missing molecular orbitals in ${orbitals}")
    endif()
endforeach()

set(co "! MP2
%np 1
%mem ${cli_memory}
%SCF Convergence VeryTight ConvCheckMode 0 end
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
")
# Mixed Cartesian and spherical d shells require one
# consistent Molden representation.
run_case(co-mixed "${co}\n\t\n" "Number of basis functions = 29" "Hartree-Fock energy = -112[.]7468596"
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

# Inserts a basis block into the method-only RHF fixture and
# checks its rejection.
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
