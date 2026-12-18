# Declares TSCF's direct dependencies and the source recipes for cache misses.
include("${CMAKE_CURRENT_LIST_DIR}/DependencyCache.cmake")

# Use the first available installation prefix unless CMake already has one.
# Libint2 looks up GMP under the package name Multiprecision.
function(tscf_libint2_root variable)
    if(DEFINED ${variable})
        return()
    endif()
    foreach(hint IN ITEMS ${variable} ${ARGN})
        if(NOT "$ENV{${hint}}" STREQUAL "")
            file(TO_CMAKE_PATH "$ENV{${hint}}" paths)
            set(${variable} "${paths}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

# Generates the selected Libint2 kernels, then builds the exported library with
# the same toolchain and Eigen installation used by TSCF.
function(tscf_build_libint2 source build prefix)
    tscf_libint2_root(Multiprecision_ROOT GMPDIR GMP_ROOT GMP_DIR GMP_HOME)
    # Compiler and runtime search paths are not CMake find_path/find_library
    # hints. Keep these fallbacks local to the two Libint2 configurations.
    foreach(hint IN ITEMS CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH)
        file(TO_CMAKE_PATH "$ENV{${hint}}" paths)
        list(APPEND CMAKE_INCLUDE_PATH ${paths})
    endforeach()
    foreach(hint IN ITEMS LIBRARY_PATH LD_LIBRARY_PATH)
        file(TO_CMAKE_PATH "$ENV{${hint}}" paths)
        list(APPEND CMAKE_LIBRARY_PATH ${paths})
    endforeach()

    # A previous failed attempt can leave successful partial searches cached.
    # Refresh both child configurations when retrying the source build.
    file(REMOVE "${build}/generator/CMakeCache.txt" "${build}/library/CMakeCache.txt")
    set(generator_jobs 0)
    if(NOT "$ENV{CMAKE_BUILD_PARALLEL_LEVEL}" STREQUAL "")
        set(generator_jobs "${jobs}")
    endif()
    set(generator "${build}/generator")
    # Pass derivative lists via an initial cache so nested CMake argument
    # expansion cannot split the semicolons. Recipe options key the RI limit.
    set(profile)
    if(tscf_ri_am GREATER tscf_libint2_max_am)
        set(limits "${tscf_ri_am}")
        foreach(order RANGE 1 ${tscf_libint2_derivative_order})
            list(APPEND limits "${tscf_libint2_max_am}")
        endforeach()
        file(WRITE "${build}/ri.cmake" "")
        foreach(kernel IN ITEMS ERI2 ERI3)
            file(APPEND "${build}/ri.cmake"
                "set(LIBINT2_${kernel}_MAX_AM \"${limits}\" CACHE STRING \"RI profile\" FORCE)\n")
        endforeach()
        set(profile -C "${build}/ri.cmake")
    endif()
    tscf_configure_dependency("${source}" "${generator}" "${prefix}"
        -DLIBINT_BUILDID=tscf "-DLIBINT2_GENERATOR_JOBS=${generator_jobs}" ${ARGN} ${profile})
    # This target populates the standalone source tree used by upstream's export
    # target. Building it directly avoids compressing and unpacking that tree.
    tscf_dependency_step("Generating Libint2 integral sources" "${generator}/generate.log"
        "${CMAKE_COMMAND}" --build "${generator}" --config Release --parallel "${jobs}"
        --target libint-library-populate)
    tscf_build_dependency("${generator}/libint-2.14.1-tscf" "${build}/library" "${prefix}"
        -DLIBINT2_REQUIRE_CXX_API=ON -DLIBINT2_REQUIRE_CXX_API_COMPILED=ON)
endfunction()

tscf_resolve_dependency(Eigen3
    DISPLAY_NAME Eigen
    TARGETS Eigen3::Eigen
    CONFIG_DIR_VARIABLE Eigen_DIR
    ROOT_VARIABLE Eigen_ROOT
    SOURCE_URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    SHA256 e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
    SOURCE_SUBDIR eigen-5.0.1
    OPTIONS -DEIGEN_PRERELEASE_VERSION= -DEIGEN_BUILD_BLAS=OFF -DEIGEN_BUILD_LAPACK=OFF
        -DEIGEN_BUILD_DOC=OFF -DEIGEN_BUILD_DEMOS=OFF -DEIGEN_BUILD_PKGCONFIG=OFF)

tscf_resolve_dependency(ecpint VERSION 1.1
    TARGETS ECPINT::ecpint
    SOURCE_URL https://codeload.github.com/robashaw/libecpint/tar.gz/refs/tags/v1.1.0
    SHA256 080e3176c7fb6d761f14ae585022e1fd070c26c70ec9e38641b6f17608cb09d0
    SOURCE_SUBDIR libecpint-1.1.0
    OPTIONS -DLIBECPINT_BUILD_TESTS=OFF -DLIBECPINT_BUILD_DOCS=OFF)

option(TSCF_LIBINT2_F_SHELLS "Use Libint2 f shells through first derivatives" OFF)
if(TSCF_LIBINT2_F_SHELLS)
    set(tscf_libint2_shell f)
    set(tscf_libint2_max_am 3)
    set(tscf_libint2_derivative_order 1)
else()
    set(tscf_libint2_shell g)
    set(tscf_libint2_max_am 4)
    set(tscf_libint2_derivative_order 2)
endif()

# Older build trees used an empty cache entry for the default.
if(TSCF_LIBINT2_RI_MAX_AM STREQUAL "")
    unset(TSCF_LIBINT2_RI_MAX_AM CACHE)
endif()
set(TSCF_LIBINT2_RI_MAX_AM "6" CACHE STRING "Maximum auxiliary angular momentum")
set(tscf_ri_am "${TSCF_LIBINT2_RI_MAX_AM}")
if(NOT tscf_ri_am MATCHES "^[1-9][0-9]*$" OR tscf_ri_am LESS tscf_libint2_max_am)
    message(FATAL_ERROR "TSCF_LIBINT2_RI_MAX_AM must be an integer >= ${tscf_libint2_max_am}")
endif()
set(tscf_libint2_options -DLIBINT2_MAX_AM=${tscf_libint2_max_am})
foreach(kernel IN ITEMS ONEBODY ERI ERI2 ERI3)
    if(kernel MATCHES "^ERI[23]$")
        list(APPEND tscf_libint2_options "-DLIBINT2_${kernel}_MAX_AM=${tscf_ri_am}")
    else()
        list(APPEND tscf_libint2_options "-DLIBINT2_${kernel}_MAX_AM=${tscf_libint2_max_am}")
    endif()
endforeach()
foreach(kernel IN ITEMS ONEBODY ERI ERI2 ERI3)
    list(APPEND tscf_libint2_options "-DLIBINT2_ENABLE_${kernel}=${tscf_libint2_derivative_order}")
endforeach()
set(LIBINT2_ENABLE_UNROLLING "" CACHE STRING "Libint2 source build unrolling threshold (empty uses the upstream default)")
if(NOT "${LIBINT2_ENABLE_UNROLLING}" STREQUAL "")
    list(APPEND tscf_libint2_options "-DLIBINT2_ENABLE_UNROLLING=${LIBINT2_ENABLE_UNROLLING}")
endif()

set(tscf_libint2_check_source "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/tscf-dependencies/libint2.cpp")
configure_file("${tscf_probe_source}/libint2.cpp.in" "${tscf_libint2_check_source}" @ONLY)

# The installed Libint2 config also looks up Boost during verification and
# final import. Prefer explicitly supplied headers over a system BoostConfig.
if(NOT BOOST_ROOT)
    tscf_libint2_root(Boost_ROOT BOOST_ROOT BOOSTDIR BOOST_DIR BOOST_HOME)
endif()
if(NOT Boost_DIR AND NOT DEFINED ENV{Boost_DIR} AND NOT DEFINED Boost_NO_BOOST_CMAKE)
    find_path(tscf_boost_headers boost/version.hpp
        HINTS ${Boost_ROOT} ${BOOST_ROOT} ENV BOOST_INCLUDEDIR
            ENV CPATH ENV CPLUS_INCLUDE_PATH
        PATH_SUFFIXES include NO_DEFAULT_PATH)
    if(tscf_boost_headers)
        set(Boost_INCLUDE_DIR "${tscf_boost_headers}")
        set(Boost_NO_BOOST_CMAKE ON)
    endif()
    unset(tscf_boost_headers CACHE)
endif()

tscf_resolve_dependency(Libint2
    TARGETS Libint2::int-cxx-static Libint2::cxx
    CHECK_SOURCE "${tscf_libint2_check_source}"
    DEPENDS Eigen3
    # The tag archive includes the version metadata read by the generator.
    SOURCE_URL https://codeload.github.com/evaleev/libint/tar.gz/refs/tags/v2.14.1
    SHA256 d40f15a1e3c271d5520ec06028f76152fa9ed796f7fc27fd36ee4f93b940605a
    SOURCE_SUBDIR libint-2.14.1
    BUILD tscf_build_libint2
    BUILD_CMAKE_VERSION 3.19
    OPTIONS ${tscf_libint2_options})
set(LIBINT2_CXX_TARGET "${Libint2_TARGET}")

tscf_resolve_dependency(IntegratorXX
    TARGETS IntegratorXX::IntegratorXX
    CHECK_SOURCE "${tscf_probe_source}/integratorxx.cpp"
    SOURCE_URL https://codeload.github.com/wavefunction91/IntegratorXX/tar.gz/2620fbf3ec6c1556e28f90113e82017c63e6eafb
    SHA256 7b45dd632837b9c7f0e585168b007200c0dcd18055d118b12bc0056e85a67b9c
    SOURCE_SUBDIR IntegratorXX-2620fbf3ec6c1556e28f90113e82017c63e6eafb
    OPTIONS -DINTEGRATORXX_HEADER_ONLY=OFF -DINTEGRATORXX_ENABLE_TESTS=OFF)
