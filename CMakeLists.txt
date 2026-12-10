cmake_minimum_required(VERSION 3.18)
project(TSCF LANGUAGES CXX)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR
   AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
include(cmake/Dependencies.cmake)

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
tscf_report_version("Eigen3" "${Eigen3_VERSION}")
tscf_report_version("Libint2 (${LIBINT2_CXX_TARGET})" "${tscf_libint2_version}")
tscf_report_version("Libecpint" "${ecpint_VERSION}")
tscf_report_version("OpenMP C++ standard" "${OpenMP_CXX_VERSION}")
if(CMAKE_USE_PTHREADS_INIT)
    message(STATUS "  Threads = pthreads")
elseif(CMAKE_USE_WIN32_THREADS_INIT)
    message(STATUS "  Threads = Win32 threads")
else()
    message(STATUS "  Threads = available")
endif()

include(GNUInstallDirs)
set(MP2_BASIS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/basis"
    CACHE PATH "Directory containing Gaussian94 orbital basis and ECP data")
set(tscf_basis_install_dir "${CMAKE_INSTALL_DATADIR}/tscf/basis")

add_library(tscf_objects OBJECT
    src/ao_integrals.cpp
    src/ao2mo.cpp
    src/basis_data.cpp
    src/ccsd.cpp
    src/ccsd_integrals.cpp
    src/ccsd_scratch.cpp
    src/ccsd_triples.cpp
    src/correlation_space.cpp
    src/ecp.cpp
    src/execution.cpp
    src/integral_kernels.cpp
    src/linalg.cpp
    src/molecule.cpp
    src/mp2.cpp
    src/orbitals.cpp
    src/report.cpp
    src/rhf.cpp
    src/sad.cpp
)
target_include_directories(tscf_objects PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(tscf_objects PUBLIC cxx_std_17)
target_compile_definitions(tscf_objects PRIVATE
    MP2_BASIS_DIR="${MP2_BASIS_DIR}"
    TSCF_INSTALL_BASIS_DIR="${CMAKE_INSTALL_FULL_DATADIR}/tscf/basis")
target_link_libraries(tscf_objects
    PUBLIC ${LIBINT2_CXX_TARGET} ${Eigen3_TARGET} OpenMP::OpenMP_CXX
    PRIVATE ${ecpint_TARGET} Threads::Threads)

add_executable(TSCF main.cpp src/input.cpp src/memory_limit.cpp)
target_include_directories(TSCF PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(TSCF PRIVATE tscf_objects)
set_target_properties(TSCF PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS TSCF RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY "${MP2_BASIS_DIR}/" DESTINATION "${tscf_basis_install_dir}"
    FILES_MATCHING PATTERN "*.g94" PATTERN "LICENSE")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DOCDIR}")

include(CTest)
if(BUILD_TESTING)
    add_executable(tscf_libint2_test test/libint2.cpp)
    target_compile_features(tscf_libint2_test PRIVATE cxx_std_17)
    target_compile_definitions(tscf_libint2_test PRIVATE
        TSCF_LIBINT2_MAX_AM=${tscf_libint2_max_am}
        TSCF_LIBINT2_DERIVATIVE_ORDER=${tscf_libint2_derivative_order})
    target_link_libraries(tscf_libint2_test PRIVATE ${LIBINT2_CXX_TARGET})
    add_test(NAME libint2_${tscf_libint2_shell}_derivatives COMMAND tscf_libint2_test)

    add_executable(tscf_ccsd_test test/ccsd.cpp)
    target_include_directories(tscf_ccsd_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_ccsd_test PRIVATE tscf_objects)
    add_test(NAME ccsd_core COMMAND tscf_ccsd_test)
    add_test(NAME ccsd_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/test/h2o.inp"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/test/ccsd_cli.cmake")
    set_tests_properties(ccsd_core ccsd_cli PROPERTIES
        ENVIRONMENT "LIBINT_NUM_THREADS=1;TSCF_BASIS_DIR=${MP2_BASIS_DIR}"
        TIMEOUT 120)
endif()
