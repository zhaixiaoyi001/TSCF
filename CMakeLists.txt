cmake_minimum_required(VERSION 3.18)
project(TSCF LANGUAGES CXX)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR
   AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Libint2 CONFIG REQUIRED)
if(TARGET Libint2::int-cxx-static)
    set(LIBINT2_CXX_TARGET Libint2::int-cxx-static)
elseif(TARGET Libint2::cxx)
    set(LIBINT2_CXX_TARGET Libint2::cxx)
else()
    message(FATAL_ERROR "Libint2 must provide a C++ API target (Libint2::int-cxx-static or Libint2::cxx).")
endif()
find_package(ecpint 1.1 CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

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
include(CMakePackageConfigHelpers)
set(MP2_BASIS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/basis"
    CACHE PATH "Directory containing Gaussian94 orbital basis and ECP data")
set(tscf_basis_install_dir "${CMAKE_INSTALL_DATADIR}/tscf/basis")
set(tscf_package_install_dir "${CMAKE_INSTALL_LIBDIR}/cmake/TSCF")

add_library(tscf_core STATIC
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
add_library(TSCF::core ALIAS tscf_core)
set_target_properties(tscf_core PROPERTIES EXPORT_NAME core)
target_include_directories(tscf_core PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(tscf_core PUBLIC cxx_std_17)
target_compile_definitions(tscf_core PRIVATE
    MP2_BASIS_DIR="${MP2_BASIS_DIR}"
    TSCF_INSTALL_BASIS_DIR="${CMAKE_INSTALL_FULL_DATADIR}/tscf/basis")
target_link_libraries(tscf_core
    PUBLIC ${LIBINT2_CXX_TARGET} Eigen3::Eigen OpenMP::OpenMP_CXX
    PRIVATE ECPINT::ecpint Threads::Threads)

add_executable(TSCF main.cpp src/input.cpp src/memory_limit.cpp)
target_include_directories(TSCF PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(TSCF PRIVATE TSCF::core)
set_target_properties(TSCF PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS TSCF RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(TARGETS tscf_core EXPORT TSCFTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/tscf DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(DIRECTORY "${MP2_BASIS_DIR}/" DESTINATION "${tscf_basis_install_dir}"
    FILES_MATCHING PATTERN "*.g94" PATTERN "LICENSE")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DOCDIR}")

configure_package_config_file(cmake/TSCFConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/TSCFConfig.cmake"
    INSTALL_DESTINATION "${tscf_package_install_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/TSCFConfig.cmake"
    DESTINATION "${tscf_package_install_dir}")
install(EXPORT TSCFTargets NAMESPACE TSCF:: DESTINATION "${tscf_package_install_dir}")

include(CTest)
if(BUILD_TESTING)
    add_executable(tscf_ccsd_test test/ccsd.cpp)
    target_include_directories(tscf_ccsd_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_ccsd_test PRIVATE TSCF::core)
    add_test(NAME ccsd_core COMMAND tscf_ccsd_test)
    add_test(NAME ccsd_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/test/h2o.inp"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/test/ccsd_cli.cmake")
    set_tests_properties(ccsd_core ccsd_cli PROPERTIES
        ENVIRONMENT "LIBINT_NUM_THREADS=1;TSCF_BASIS_DIR=${MP2_BASIS_DIR}"
        TIMEOUT 120)
endif()
