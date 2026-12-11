# Requires the SDK environment during configuration and each oneMKL build.
if("$ENV{MKLROOT}" STREQUAL "" OR "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    message(FATAL_ERROR
        "Load the Intel oneAPI environment with source <oneAPI>/setvars.sh before configuring or building TSCF with oneMKL.")
endif()
