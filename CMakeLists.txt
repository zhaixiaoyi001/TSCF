cmake_minimum_required(VERSION 3.18)

option(TSCF_USE_BUNDLED_DEPS "Build direct dependencies exclusively from deps/archives" OFF)
option(TSCF_USE_LAPACK "Use OpenMP OpenBLAS and LAPACKE for Eigen operations" OFF)
option(TSCF_USE_MKL "Use Intel oneMKL with the Intel oneAPI C++ compiler" OFF)
option(TSCF_USE_AOCL "Use AMD AOCL with the AMD AOCC C++ compiler" OFF)
set(tscf_backend_options "")
foreach(backend_option IN ITEMS TSCF_USE_LAPACK TSCF_USE_MKL TSCF_USE_AOCL)
    if(${backend_option})
        list(APPEND tscf_backend_options ${backend_option})
    endif()
endforeach()
list(LENGTH tscf_backend_options tscf_backend_count)
if(tscf_backend_count GREATER 1)
    message(FATAL_ERROR "Enable only one of TSCF_USE_LAPACK, TSCF_USE_MKL, and TSCF_USE_AOCL.")
endif()

if(TSCF_USE_MKL)
    if(CMAKE_VERSION VERSION_LESS 3.20)
        message(FATAL_ERROR "TSCF_USE_MKL requires CMake 3.20 or later for IntelLLVM support.")
    endif()
    include(cmake/OneApiEnvironment.cmake)
endif()

# Select the backend compiler before CMake first enables CXX.
if(NOT CMAKE_CXX_COMPILER AND NOT CMAKE_TOOLCHAIN_FILE
   AND "$ENV{CMAKE_TOOLCHAIN_FILE}" STREQUAL "" AND "$ENV{CXX}" STREQUAL "")
    if(TSCF_USE_MKL)
        find_program(tscf_icpx NAMES icpx)
        if(NOT tscf_icpx)
            message(FATAL_ERROR "TSCF_USE_MKL requires icpx. Load the compiler component of the Intel oneAPI environment.")
        endif()
        set(CMAKE_CXX_COMPILER "${tscf_icpx}" CACHE FILEPATH "C++ compiler")
    elseif(TSCF_USE_AOCL)
        find_program(tscf_aocc_cxx NAMES aoc++ clang++)
        if(NOT tscf_aocc_cxx)
            message(FATAL_ERROR "TSCF_USE_AOCL requires AOCC. Load the AMD AOCC compiler environment.")
        endif()
        set(CMAKE_CXX_COMPILER "${tscf_aocc_cxx}" CACHE FILEPATH "C++ compiler")
    endif()
endif()

project(TSCF LANGUAGES CXX)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR
   AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(TSCF_USE_MKL AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "TSCF_USE_MKL requires Intel oneAPI icpx. Configure a new build directory with icpx.")
endif()

if(TSCF_USE_AOCL)
    # CMake identifies AOCC as Clang. Check the vendor in the compiler banner.
    separate_arguments(tscf_aocc_args NATIVE_COMMAND "${CMAKE_CXX_COMPILER_ARG1}")
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" ${tscf_aocc_args} --version
        RESULT_VARIABLE tscf_aocc_status OUTPUT_VARIABLE tscf_aocc_version)
    if(NOT tscf_aocc_status STREQUAL "0" OR NOT tscf_aocc_version MATCHES "^[^\r\n]*[ (]AOCC([ _)-]|$)")
        message(FATAL_ERROR "TSCF_USE_AOCL requires AMD AOCC. Configure a new build directory with the AOCC C++ compiler.")
    endif()

    set(TSCF_AOCL_ARCH "auto" CACHE STRING "AMD Zen target for AOCL builds (auto or znverN)")
    set(tscf_aocl_arch "${TSCF_AOCL_ARCH}")
    if(TSCF_AOCL_ARCH STREQUAL "auto")
        # Build for the local AMD CPU when possible, or use the first Zen ISA.
        set(tscf_aocl_arch znver1)
        if(NOT CMAKE_CROSSCOMPILING AND EXISTS "/proc/cpuinfo")
            file(STRINGS "/proc/cpuinfo" tscf_amd_vendor
                LIMIT_COUNT 1 REGEX "^vendor_id[ \t]*:[ \t]*AuthenticAMD$")
            if(tscf_amd_vendor)
                set(tscf_aocl_arch native)
            endif()
        endif()
    elseif(NOT TSCF_AOCL_ARCH MATCHES "^znver[1-9][0-9]*$")
        message(FATAL_ERROR "TSCF_AOCL_ARCH must be auto or an AMD Zen target such as znver4.")
    endif()

    set(tscf_aocl_arch_flag "-march=${tscf_aocl_arch}")
    include(CheckCXXCompilerFlag)
    unset(tscf_aocl_arch_supported CACHE)
    check_cxx_compiler_flag("${tscf_aocl_arch_flag}" tscf_aocl_arch_supported)
    if(NOT tscf_aocl_arch_supported)
        message(FATAL_ERROR "The selected AOCC compiler does not support ${tscf_aocl_arch_flag}.")
    endif()
    add_compile_options("${tscf_aocl_arch_flag}")
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
include(cmake/Dependencies.cmake)

set(tscf_backend_description "Eigen")
if(tscf_backend_count)
    add_library(tscf_lapack_backend INTERFACE)
    target_compile_definitions(tscf_lapack_backend INTERFACE
        ${tscf_backend_options} TSCF_EXTERNAL_LAPACK EIGEN_USE_BLAS EIGEN_USE_LAPACKE)
    if(TSCF_USE_LAPACK)
        include(cmake/LapackBackend.cmake)
        set(tscf_backend_description "OpenMP OpenBLAS and LAPACKE")
    else()
        include(cmake/VendorLapackBackend.cmake)
    endif()
endif()

function(tscf_report_version name version)
    if("${version}" STREQUAL "")
        set(version "version unavailable")
    endif()
    message(STATUS "  ${name} = ${version}")
endfunction()

set(tscf_libint2_version "${Libint2_VERSION}")
if(NOT "${Libint2_EXT_VERSION}" STREQUAL "")
    set(tscf_libint2_version "${Libint2_EXT_VERSION}")
endif()
message(STATUS "TSCF build configuration")
tscf_report_version("CMake" "${CMAKE_VERSION}")
tscf_report_version("C++ compiler (${CMAKE_CXX_COMPILER_ID})" "${CMAKE_CXX_COMPILER_VERSION}")
tscf_report_version("Eigen" "${Eigen3_VERSION}")
tscf_report_version("Libint2 (${LIBINT2_CXX_TARGET})" "${tscf_libint2_version}")
tscf_report_version("Libecpint" "${ecpint_VERSION}")
tscf_report_version("IntegratorXX" "${IntegratorXX_VERSION}")
tscf_report_version("OpenMP C++ standard" "${OpenMP_CXX_VERSION}")
message(STATUS "  BLAS/LAPACK = ${tscf_backend_description}")
if(TSCF_USE_LAPACK)
    tscf_report_version("OpenBLAS (OpenMP)" "${OpenBLAS_VERSION}")
    message(STATUS "  LAPACKE = ${TSCF_LAPACKE_LIBRARY}")
elseif(TSCF_USE_AOCL)
    message(STATUS "  AOCC = ${CMAKE_CXX_COMPILER} (${tscf_aocl_arch_flag})")
endif()
if(CMAKE_USE_PTHREADS_INIT)
    message(STATUS "  Threads = pthreads")
elseif(CMAKE_USE_WIN32_THREADS_INIT)
    message(STATUS "  Threads = Win32 threads")
else()
    message(STATUS "  Threads = available")
endif()

include(GNUInstallDirs)
set(tscf_source_basis_dir "${CMAKE_CURRENT_SOURCE_DIR}/basis")
set(tscf_basis_install_dir "${CMAKE_INSTALL_DATADIR}/tscf/basis")

add_library(tscf_objects OBJECT
    src/cc/ccsd.cpp
    src/cc/ccsd_integrals.cpp
    src/common/scratch.cpp
    src/cc/ccsd_triples.cpp
    src/common/linalg.cpp
    src/common/progress_report.cpp
    src/correlation/correlation_space.cpp
    src/dlpno/orbitals.cpp
    src/dlpno/boys.cpp
    src/dlpno/options.cpp
    src/dlpno/domains.cpp
    src/dlpno/pno.cpp
    src/dlpno/iterations.cpp
    src/dlpno/mp2.cpp
    src/dlpno/cc_integrals.cpp
    src/dlpno/cc_residual.cpp
    src/dlpno/ccsd.cpp
    src/dlpno/triples.cpp
    src/dlpno/triples_integrals.cpp
    src/dlpno/triples_store.cpp
    src/dlpno/triples_iteration.cpp
    src/integrals/ao2mo.cpp
    src/integrals/correlation_integrals.cpp
    src/integrals/ri_integrals.cpp
    src/integrals/fit_metric.cpp
    src/integrals/grid.cpp
    src/integrals/quadrature.cpp
    src/integrals/ao_integrals.cpp
    src/integrals/basis_data.cpp
    src/integrals/ecp.cpp
    src/integrals/integral_kernels.cpp
    src/integrals/molecule.cpp
    src/integrals/sad.cpp
    src/mp2/mp2.cpp
    src/orbitals/orbitals.cpp
    src/rhf/fock.cpp
    src/rhf/rhf.cpp
    src/rhf/trah.cpp
    src/rhf/trah_scf.cpp
    src/rhf/orthogonalization.cpp
    src/runtime/execution.cpp
)
target_include_directories(tscf_objects
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(tscf_objects PUBLIC cxx_std_17)
target_compile_definitions(tscf_objects PRIVATE
    TSCF_RI_MAX_AM=${tscf_ri_am}
    TSCF_SOURCE_BASIS_DIR="${tscf_source_basis_dir}"
    TSCF_INSTALL_BASIS_DIR="${CMAKE_INSTALL_FULL_DATADIR}/tscf/basis")
target_link_libraries(tscf_objects
    PUBLIC ${LIBINT2_CXX_TARGET} ${Eigen3_TARGET} OpenMP::OpenMP_CXX
    PRIVATE ${IntegratorXX_TARGET} ${ecpint_TARGET} Threads::Threads)
if(TSCF_USE_MKL)
    # Preserve the rounding steps in the compensated Coulomb metric product.
    set_property(SOURCE src/common/linalg.cpp APPEND PROPERTY COMPILE_OPTIONS -fp-model=precise)
    add_custom_target(tscf_check_oneapi_environment
        COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/OneApiEnvironment.cmake"
        VERBATIM)
    add_dependencies(tscf_objects tscf_check_oneapi_environment)
endif()

set(tscf_calculation_target TSCF)
if(tscf_backend_count)
    target_link_libraries(tscf_objects PUBLIC tscf_lapack_backend)

    # Load OpenMP and the math library in the worker after setting %np.
    set(tscf_calculation_target tscf_worker)
    add_executable(TSCF src/cli/launch.cpp)
    target_compile_features(TSCF PRIVATE cxx_std_17)
    file(RELATIVE_PATH tscf_worker_install_dir
        "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBEXECDIR}/tscf")
    target_compile_definitions(TSCF PRIVATE
        ${tscf_backend_options}
        TSCF_WORKER_INSTALL_DIR="${tscf_worker_install_dir}")
endif()

add_executable(${tscf_calculation_target}
    src/cli/main.cpp
    src/cli/input.cpp
    src/cli/memory_limit.cpp
    src/cli/report.cpp
)
target_include_directories(${tscf_calculation_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(${tscf_calculation_target} PRIVATE tscf_objects)
set_target_properties(${tscf_calculation_target} PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

if(tscf_backend_count)
    add_dependencies(TSCF tscf_worker)
    install(TARGETS tscf_worker RUNTIME DESTINATION "${CMAKE_INSTALL_LIBEXECDIR}/tscf")
endif()

install(TARGETS TSCF RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY "${tscf_source_basis_dir}/" DESTINATION "${tscf_basis_install_dir}"
    FILES_MATCHING PATTERN "*.g94" PATTERN "LICENSE" PATTERN "PYSCF-*")
install(FILES LICENSE IntegratorXX-LICENSE.txt THIRD_PARTY_NOTICES.md DESTINATION "${CMAKE_INSTALL_DOCDIR}")
install(DIRECTORY deps/licenses DESTINATION "${CMAKE_INSTALL_DOCDIR}/deps")

include(CTest)
if(BUILD_TESTING)
    add_executable(tscf_libint2_test test/libint2.cpp)
    target_compile_features(tscf_libint2_test PRIVATE cxx_std_17)
    target_compile_definitions(tscf_libint2_test PRIVATE
        TSCF_RI_MAX_AM=${tscf_ri_am}
        TSCF_LIBINT2_MAX_AM=${tscf_libint2_max_am}
        TSCF_LIBINT2_DERIVATIVE_ORDER=${tscf_libint2_derivative_order})
    target_link_libraries(tscf_libint2_test PRIVATE ${LIBINT2_CXX_TARGET})
    add_test(NAME libint2_${tscf_libint2_shell}_derivatives COMMAND tscf_libint2_test)

    add_executable(tscf_boys_benchmark EXCLUDE_FROM_ALL
        test/boys_benchmark.cpp src/cli/input.cpp src/cli/memory_limit.cpp)
    target_include_directories(tscf_boys_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_boys_benchmark PRIVATE tscf_objects)

    add_executable(tscf_dlpno_alignment EXCLUDE_FROM_ALL
        test/dlpno_alignment.cpp src/cli/input.cpp src/cli/memory_limit.cpp)
    target_include_directories(tscf_dlpno_alignment PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_dlpno_alignment PRIVATE tscf_objects)

    add_executable(tscf_scf_ri_test test/scf_ri.cpp)
    target_include_directories(tscf_scf_ri_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(tscf_scf_ri_test PRIVATE TSCF_RI_MAX_AM=${tscf_ri_am})
    target_link_libraries(tscf_scf_ri_test PRIVATE tscf_objects ${ecpint_TARGET})
    add_test(NAME scf_ri COMMAND tscf_scf_ri_test)
    add_test(NAME scf_ri_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DRI_LIMIT=${tscf_ri_am}" -P "${CMAKE_CURRENT_SOURCE_DIR}/test/scf_ri_cli.cmake")

    add_executable(tscf_grid_test test/grid.cpp test/legacy_grid.cpp)
    target_include_directories(tscf_grid_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_grid_test PRIVATE tscf_objects)
    add_test(NAME grid COMMAND tscf_grid_test)

    add_executable(tscf_ri_test test/ri.cpp)
    target_include_directories(tscf_ri_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_ri_test PRIVATE tscf_objects)
    add_test(NAME ri_local_mp2 COMMAND tscf_ri_test)

    add_executable(tscf_dlpno_test test/dlpno.cpp)
    target_include_directories(tscf_dlpno_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_dlpno_test PRIVATE tscf_objects)
    add_test(NAME dlpno_orbitals COMMAND tscf_dlpno_test)

    add_executable(tscf_dlpno_ccsd_test test/dlpno_ccsd.cpp)
    target_include_directories(tscf_dlpno_ccsd_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_dlpno_ccsd_test PRIVATE tscf_objects)
    add_test(NAME dlpno_ccsd COMMAND tscf_dlpno_ccsd_test)

    add_executable(tscf_dlpno_triples_test test/dlpno_triples.cpp)
    target_include_directories(tscf_dlpno_triples_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_dlpno_triples_test PRIVATE tscf_objects)
    add_test(NAME dlpno_triples COMMAND tscf_dlpno_triples_test)

    add_executable(tscf_trah_test test/trah.cpp)
    target_include_directories(tscf_trah_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_trah_test PRIVATE tscf_objects)
    add_test(NAME trah COMMAND tscf_trah_test)

    add_executable(tscf_ccsd_test test/ccsd.cpp)
    target_include_directories(tscf_ccsd_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_ccsd_test PRIVATE tscf_objects)
    add_test(NAME ccsd_core COMMAND tscf_ccsd_test)
    add_test(NAME ccsd_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/test/h2o.inp"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/test/ccsd_cli.cmake")
    add_test(NAME ri_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DRI_LIMIT=${tscf_ri_am}" -P "${CMAKE_CURRENT_SOURCE_DIR}/test/ri_cli.cmake")
    add_test(NAME orthogonalization_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" -P "${CMAKE_CURRENT_SOURCE_DIR}/test/orthogonalization_cli.cmake")
    add_test(NAME scf_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" -P "${CMAKE_CURRENT_SOURCE_DIR}/test/scf_cli.cmake")
    add_test(NAME dlpno_ccsd_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/test/dlpno_ccsd_cli.cmake")
    add_test(NAME dlpno_triples_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/test/dlpno_triples_cli.cmake")
    set_tests_properties(orthogonalization_cli grid dlpno_triples dlpno_triples_cli scf_ri scf_ri_cli dlpno_ccsd dlpno_ccsd_cli scf_cli ri_cli ri_local_mp2 dlpno_orbitals ccsd_core ccsd_cli PROPERTIES
        ENVIRONMENT "LIBINT_NUM_THREADS=1;TSCF_BASIS_DIR=${tscf_source_basis_dir}"
        TIMEOUT 120)
    if(TSCF_USE_LAPACK)
        set_property(TEST ccsd_cli APPEND PROPERTY ENVIRONMENT
            "OMP_NUM_THREADS=8;OMP_MAX_ACTIVE_LEVELS=4;OMP_ADAPTIVE=1")
    endif()
endif()
