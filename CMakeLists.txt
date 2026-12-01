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
set(MP2_BASIS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/basis"
    CACHE PATH "Directory containing Gaussian94 orbital basis and ECP data")
find_package(Eigen3 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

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
target_include_directories(tscf_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(tscf_core PUBLIC cxx_std_17)
target_compile_definitions(tscf_core PRIVATE MP2_BASIS_DIR="${MP2_BASIS_DIR}")
target_link_libraries(tscf_core
    PUBLIC ${LIBINT2_CXX_TARGET} Eigen3::Eigen OpenMP::OpenMP_CXX
    PRIVATE ECPINT::ecpint Threads::Threads)

add_executable(TSCF main.cpp src/input.cpp src/memory_limit.cpp)
target_include_directories(TSCF PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(TSCF PRIVATE TSCF::core)

include(CTest)
if(BUILD_TESTING)
    add_executable(tscf_ccsd_test test/ccsd.cpp)
    target_include_directories(tscf_ccsd_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(tscf_ccsd_test PRIVATE TSCF::core)
    add_test(NAME ccsd_core COMMAND tscf_ccsd_test)
    add_test(NAME ccsd_cli COMMAND ${CMAKE_COMMAND}
        "-DTSCF=$<TARGET_FILE:TSCF>" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/test/h2o.inp"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/test/ccsd_cli.cmake")
    set_tests_properties(ccsd_core ccsd_cli PROPERTIES ENVIRONMENT "LIBINT_NUM_THREADS=1" TIMEOUT 120)
endif()
