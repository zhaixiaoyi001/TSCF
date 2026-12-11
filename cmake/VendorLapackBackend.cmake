# Resolves LP64 oneMKL or AOCL, matching the OpenMP runtime used by TSCF.
# Configuration checks headers and linkage without running vendor code.
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)

# Gets the name of the shared OpenMP runtime selected by FindOpenMP.
# Some toolchains report a generic library name, so use the actual filename.
function(tscf_find_openmp_runtime output)
    set(runtimes "")
    foreach(name IN LISTS OpenMP_CXX_LIB_NAMES)
        get_filename_component(library "${OpenMP_${name}_LIBRARY}" NAME)
        if(library MATCHES "^lib(gomp|iomp5|omp)[.]so([.]|$)")
            list(APPEND runtimes "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES runtimes)
    list(LENGTH runtimes count)
    if(NOT count EQUAL 1)
        message(FATAL_ERROR "The selected BLAS/LAPACK backend requires one shared OpenMP runtime.")
    endif()
    set(${output} "${runtimes}" PARENT_SCOPE)
endfunction()

# Checks a component's headers and symbols against its selected libraries.
function(tscf_check_vendor_link component libraries includes source)
    cmake_push_check_state(RESET)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_REQUIRED_LIBRARIES ${libraries} OpenMP::OpenMP_CXX)
    set(CMAKE_REQUIRED_INCLUDES "${includes}")
    string(MAKE_C_IDENTIFIER "tscf_${component}_lp64" result)
    unset(${result} CACHE)
    check_cxx_source_compiles("${source}" ${result})
    cmake_pop_check_state()
    if(NOT ${result})
        message(FATAL_ERROR "${component} must provide the LP64 headers and linkable BLAS/LAPACKE interfaces required by TSCF.")
    endif()
endfunction()

# Reads ELF dependencies to detect a second or mismatched OpenMP runtime.
# The BLAS library must explicitly depend on the shared OpenMP runtime.
function(tscf_check_aocl_openmp library required)
    execute_process(COMMAND "${tscf_readelf}" -d "${library}"
        RESULT_VARIABLE status OUTPUT_VARIABLE dynamic ERROR_VARIABLE error)
    if(NOT status STREQUAL "0")
        message(FATAL_ERROR "Could not inspect the AOCL shared library ${library}: ${error}")
    endif()
    string(REGEX MATCHALL "\\[lib(gomp|omp|iomp5)[.]so([.][0-9]+)*\\]" dependencies "${dynamic}")
    if(required AND NOT dependencies)
        message(FATAL_ERROR "Select an OpenMP build of AOCL-BLAS. ${library} has no shared OpenMP runtime dependency.")
    endif()
    foreach(dependency IN LISTS dependencies)
        if(NOT dependency MATCHES "^\\[lib${tscf_openmp_runtime}[.]so([.][0-9]+)*\\]$")
            message(FATAL_ERROR
                "${library} needs ${dependency}, while TSCF uses lib${tscf_openmp_runtime}. "
                "Use an AOCL installation built with the same OpenMP runtime as TSCF.")
        endif()
    endforeach()
endfunction()

tscf_find_openmp_runtime(tscf_openmp_runtime)
if(TSCF_USE_MKL)
    set(MKL_INTERFACE lp64)
    set(MKL_LINK dynamic)
    set(MKL_THREADING intel_thread)
    if(NOT tscf_openmp_runtime STREQUAL "iomp5")
        message(FATAL_ERROR "TSCF_USE_MKL requires icpx with the Intel OpenMP runtime (libiomp5).")
    endif()
    find_package(MKL CONFIG REQUIRED HINTS "$ENV{MKLROOT}")
    tscf_check_vendor_link("oneMKL" MKL::MKL "" [=[
        #include <mkl.h>
        #include <mkl_lapacke.h>

        static_assert(sizeof(MKL_INT) == 4, "Expected oneMKL LP64 integers");

        int main() {
            const double one = 1.0;
            double a = 0.0, eigenvalue = 0.0;
            const int previous = mkl_set_num_threads_local(1);
            cblas_dsymv(CblasColMajor, CblasLower, 1, 1.0, &one, 1, &one, 1, 0.0, &a, 1);
            const auto status = LAPACKE_dsyev(LAPACK_COL_MAJOR, 'N', 'L', 1, &a, 1, &eigenvalue);
            mkl_set_num_threads_local(previous);
            return status != 0 || eigenvalue != 1.0;
        }
    ]=])
    target_compile_definitions(tscf_lapack_backend INTERFACE EIGEN_USE_MKL)
    target_link_libraries(tscf_lapack_backend INTERFACE MKL::MKL)
    set(tscf_backend_description "Intel oneMKL (LP64, ${MKL_THREADING})")
else()
    set(AOCL_ROOT "" CACHE PATH "Root of the AMD AOCL installation")
    set(tscf_aocl_root "${AOCL_ROOT}")
    if(NOT tscf_aocl_root)
        set(tscf_aocl_root "$ENV{AOCL_ROOT}")
    endif()
    if(NOT tscf_aocl_root)
        message(FATAL_ERROR "Set AOCL_ROOT to the root of a multithreaded LP64 AOCL installation.")
    endif()
    set(tscf_aocl_library_search PATHS "${tscf_aocl_root}"
        PATH_SUFFIXES lib_LP64 lib/LP64 lib lib64 NO_DEFAULT_PATH)
    set(tscf_aocl_header_search PATHS "${tscf_aocl_root}"
        PATH_SUFFIXES include_LP64 include/LP64 include include/blis NO_DEFAULT_PATH)
    foreach(entry IN ITEMS tscf_aocl_blis tscf_aocl_flame tscf_aocl_utils
            tscf_aocl_unified tscf_aocl_blas_include tscf_aocl_lapack_include)
        unset(${entry} CACHE)
    endforeach()
    find_library(tscf_aocl_blis NAMES libblis-mt.so ${tscf_aocl_library_search})
    find_library(tscf_aocl_flame NAMES libflame.so ${tscf_aocl_library_search})
    find_path(tscf_aocl_blas_include NAMES blis.h ${tscf_aocl_header_search} REQUIRED)
    find_path(tscf_aocl_lapack_include NAMES lapacke.h ${tscf_aocl_header_search} REQUIRED)

    set(tscf_readelf "${CMAKE_READELF}")
    if(NOT tscf_readelf)
        find_program(tscf_readelf NAMES readelf llvm-readelf REQUIRED)
    endif()
    if(tscf_aocl_blis AND tscf_aocl_flame)
        tscf_check_aocl_openmp("${tscf_aocl_blis}" TRUE)
        tscf_check_aocl_openmp("${tscf_aocl_flame}" FALSE)
        set(tscf_aocl_libraries "${tscf_aocl_flame}" "${tscf_aocl_blis}")
        find_library(tscf_aocl_utils NAMES libaoclutils.so ${tscf_aocl_library_search})
        if(tscf_aocl_utils)
            tscf_check_aocl_openmp("${tscf_aocl_utils}" FALSE)
            list(APPEND tscf_aocl_libraries "${tscf_aocl_utils}")
        endif()
    else()
        find_library(tscf_aocl_unified NAMES libaocl.so ${tscf_aocl_library_search})
        if(NOT tscf_aocl_unified)
            message(FATAL_ERROR "AOCL_ROOT must provide libblis-mt and libflame, or a unified libaocl shared library.")
        endif()
        tscf_check_aocl_openmp("${tscf_aocl_unified}" TRUE)
        set(tscf_aocl_libraries "${tscf_aocl_unified}")
    endif()
    tscf_check_vendor_link("AOCL-BLAS" "${tscf_aocl_libraries}" "${tscf_aocl_blas_include}" [=[
        #include <blis.h>

        static_assert(sizeof(f77_int) == 4, "Expected AOCL LP64 BLAS integers");

        int main() {
            const double one = 1.0;
            double result = 0.0;
            cblas_dsymv(CblasColMajor, CblasLower, 1, 1.0, &one, 1, &one, 1, 0.0, &result, 1);
            return result != 1.0;
        }
    ]=])
    tscf_check_vendor_link("AOCL-LAPACK" "${tscf_aocl_libraries}" "${tscf_aocl_lapack_include}" [=[
        #include <lapacke.h>

        static_assert(sizeof(lapack_int) == 4, "Expected AOCL LP64 LAPACK integers");

        int main() {
            double a = 1.0, eigenvalue = 0.0;
            return LAPACKE_dsyev(LAPACK_COL_MAJOR, 'N', 'L', 1, &a, 1, &eigenvalue) != 0;
        }
    ]=])
    target_include_directories(tscf_lapack_backend SYSTEM INTERFACE "${tscf_aocl_blas_include}")
    target_link_libraries(tscf_lapack_backend INTERFACE ${tscf_aocl_libraries})
    set(tscf_backend_description "AMD AOCL (LP64, lib${tscf_openmp_runtime})")
    message(STATUS "Using AOCL libraries: ${tscf_aocl_libraries}")
endif()
