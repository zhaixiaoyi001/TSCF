# Give CLI regressions a common address-space budget while keeping the
# standalone example files and their thread counts unchanged.
set(cli_memory "6GB")

# Loads an example with the regression budget. Resource tests can override it.
function(read_cli_input path output)
    file(READ "${path}" input)
    string(REGEX REPLACE "%mem [0-9]+[MG]B" "%mem ${cli_memory}" input "${input}")
    set(${output} "${input}" PARENT_SCOPE)
endfunction()

# Runs a generated job and requires the given status and combined-output patterns.
# Exposes stdout as job_output for checks that a diagnostic was omitted.
function(job name input expected)
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/${suite}/${name}")
    file(MAKE_DIRECTORY "${dir}")
    file(WRITE "${dir}/job.inp" "${input}")
    execute_process(COMMAND "${TSCF}" job.inp WORKING_DIRECTORY "${dir}"
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT status EQUAL expected)
        message(FATAL_ERROR "${name} unexpected exit ${status}\n${output}${error}")
    endif()
    foreach(pattern IN LISTS ARGN)
        if(NOT "${output}${error}" MATCHES "${pattern}")
            message(FATAL_ERROR "${name} missing ${pattern}\n${output}${error}")
        endif()
    endforeach()
    if(status EQUAL 0 AND NOT EXISTS "${dir}/hf.molden")
        message(FATAL_ERROR "${name} missing HF orbitals")
    endif()
    set(job_output "${output}" PARENT_SCOPE)
endfunction()
