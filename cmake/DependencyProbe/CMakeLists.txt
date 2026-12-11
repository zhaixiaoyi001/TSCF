# Detects one config package in a separate CMake process. Writes its config
# directory and selected target only after its requirements are met.
cmake_minimum_required(VERSION 3.18)
project(TSCFDependencyProbe LANGUAGES CXX)

if(TSCF_ORIGIN STREQUAL "explicit-config")
    set(${TSCF_PACKAGE}_DIR "${TSCF_PREFIX}")
    find_package(${TSCF_PACKAGE} ${TSCF_VERSION} CONFIG QUIET NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
elseif(TSCF_ORIGIN STREQUAL "explicit-prefix")
    find_package(${TSCF_PACKAGE} ${TSCF_VERSION} CONFIG QUIET PATHS "${TSCF_PREFIX}" NO_DEFAULT_PATH)
elseif(TSCF_ORIGIN STREQUAL "cache")
    find_package(${TSCF_PACKAGE} ${TSCF_VERSION} CONFIG QUIET
        PATHS "${TSCF_PREFIX}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
else()
    # Explicit search paths have already been probed for this package. Keep
    # them available to any transitive dependencies loaded by its config.
    find_package(${TSCF_PACKAGE} ${TSCF_VERSION} CONFIG QUIET
        NO_PACKAGE_ROOT_PATH NO_CMAKE_PATH NO_CMAKE_ENVIRONMENT_PATH)
endif()

if(NOT ${TSCF_PACKAGE}_FOUND)
    message(STATUS "${TSCF_PACKAGE_DISPLAY_NAME} was not found: ${${TSCF_PACKAGE}_NOT_FOUND_MESSAGE}")
    return()
endif()

foreach(candidate IN LISTS TSCF_TARGETS)
    if(NOT TARGET ${candidate})
        continue()
    endif()
    if(TSCF_CHECK_SOURCE)
        get_target_property(link_target ${candidate} ALIASED_TARGET)
        if(NOT link_target)
            set(link_target "${candidate}")
        endif()
        set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
        try_compile(supported "${CMAKE_CURRENT_BINARY_DIR}/check" "${TSCF_CHECK_SOURCE}"
            LINK_LIBRARIES ${link_target} CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
            OUTPUT_VARIABLE check_log)
        if(NOT supported)
            message(STATUS "${candidate} at ${${TSCF_PACKAGE}_DIR} failed the capability check:\n${check_log}")
            continue()
        endif()
    endif()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/selected" "${${TSCF_PACKAGE}_DIR}\n${candidate}\n")
    return()
endforeach()
message(STATUS "${TSCF_PACKAGE_DISPLAY_NAME} at ${${TSCF_PACKAGE}_DIR} has no usable target among ${TSCF_TARGETS}")
