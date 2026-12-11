# Resolves and verifies OpenMP OpenBLAS and LP64 LAPACKE for Eigen.
find_package(OpenBLAS CONFIG REQUIRED)
if(TARGET OpenBLAS::OpenBLAS)
    set(tscf_openblas OpenBLAS::OpenBLAS)
else()
    # Older installations export paths without an imported target.
    add_library(tscf_openblas INTERFACE IMPORTED)
    set_target_properties(tscf_openblas PROPERTIES
        INTERFACE_LINK_LIBRARIES "${OpenBLAS_LIBRARIES}"
        INTERFACE_INCLUDE_DIRECTORIES "${OpenBLAS_INCLUDE_DIRS}")
    set(tscf_openblas tscf_openblas)
endif()

find_path(TSCF_LAPACKE_INCLUDE_DIR NAMES lapacke.h REQUIRED)
find_library(TSCF_LAPACKE_LIBRARY NAMES lapacke REQUIRED)
mark_as_advanced(TSCF_LAPACKE_INCLUDE_DIR TSCF_LAPACKE_LIBRARY)

include(CheckCXXSourceRuns)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${TSCF_LAPACKE_INCLUDE_DIR}")
set(CMAKE_REQUIRED_LIBRARIES "${TSCF_LAPACKE_LIBRARY}" ${tscf_openblas} OpenMP::OpenMP_CXX)
unset(tscf_lapack_backend_works CACHE)
check_cxx_source_runs([=[
    #include <cblas.h>
    #include <lapacke.h>
    #include <cstring>

    static_assert(sizeof(blasint) == 4, "Eigen requires 32-bit BLAS integers");
    static_assert(sizeof(lapack_int) == 4, "Eigen requires 32-bit LAPACK integers");

    int main() {
        if (openblas_get_parallel() != OPENBLAS_OPENMP ||
            std::strstr(openblas_get_config(), "USE64BITINT"))
            return 1;
        const double a = 2.0, b = 3.0;
        double c = 0.0, eigenvalue = 0.0;
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    1, 1, 1, 1.0, &a, 1, &b, 1, 0.0, &c, 1);
        return c != 6.0 || LAPACKE_dsyev(LAPACK_COL_MAJOR, 'N', 'L', 1, &c, 1, &eigenvalue)
            || eigenvalue != 6.0;
    }
]=] tscf_lapack_backend_works)
cmake_pop_check_state()
if(NOT tscf_lapack_backend_works)
    message(FATAL_ERROR
        "TSCF_USE_LAPACK requires working LP64 OpenMP OpenBLAS and LAPACKE. "
        "Set OpenBLAS_DIR to the CMake package directory for the OpenMP variant.")
endif()

target_link_libraries(tscf_lapack_backend INTERFACE "${TSCF_LAPACKE_LIBRARY}" ${tscf_openblas})
