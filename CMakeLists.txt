cmake_minimum_required(VERSION 3.16)
project(poisson_hpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)

# Serial core is kept unchanged for the reference executable.
add_library(poisson_core STATIC
    src/geometry.cpp
    src/grid.cpp
    src/operator.cpp
    src/pcg.cpp
)
target_include_directories(poisson_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")

# Dedicated optimized OpenMP kernels, NOT linked into poisson_serial.
add_library(poisson_omp_core STATIC
    src/operator_omp.cpp
    src/pcg_omp.cpp
)
target_link_libraries(poisson_omp_core PUBLIC
    poisson_core OpenMP::OpenMP_CXX)

add_executable(poisson_serial src/main.cpp src/functional_diagnostics.cpp)
target_link_libraries(poisson_serial PRIVATE poisson_core)

add_executable(poisson_omp src/main.cpp)
target_link_libraries(poisson_omp PRIVATE poisson_omp_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(poisson_tests tests/test_geometry_grid.cpp)
    target_link_libraries(poisson_tests PRIVATE poisson_core)
    add_test(NAME geometry_grid COMMAND poisson_tests)

    add_executable(poisson_operator_tests tests/test_operator.cpp)
    target_link_libraries(poisson_operator_tests PRIVATE poisson_core)
    add_test(NAME matrix_free_operator COMMAND poisson_operator_tests)

    add_executable(poisson_pcg_tests tests/test_pcg.cpp)
    target_link_libraries(poisson_pcg_tests PRIVATE poisson_core)
    add_test(NAME pcg_solver COMMAND poisson_pcg_tests)

    add_executable(poisson_omp_tests tests/test_omp.cpp)
    target_link_libraries(poisson_omp_tests PRIVATE poisson_omp_core)
    add_test(NAME openmp_solver COMMAND poisson_omp_tests)

    add_test(NAME functional_diagnostics_cli
        COMMAND "${CMAKE_COMMAND}"
                "-DPOISSON_EXE=$<TARGET_FILE:poisson_serial>"
                "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/functional_cli_test"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_functional_cli.cmake")

    # Guards the actual executable dispatch, not only the library kernels.
    add_test(NAME openmp_cli
        COMMAND "${CMAKE_COMMAND}"
                "-DPOISSON_EXE=$<TARGET_FILE:poisson_omp>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_openmp_cli.cmake")
    set_tests_properties(openmp_cli PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=4;OMP_DYNAMIC=FALSE")
endif()

foreach(target poisson_core poisson_omp_core poisson_serial poisson_omp)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()
if(BUILD_TESTING)
    foreach(target poisson_tests poisson_operator_tests poisson_pcg_tests poisson_omp_tests)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        endif()
    endforeach()
endif()

option(POISSON_ENABLE_MPI "Build MPI decomposition and halo tests" ON)
option(POISSON_MPI_EXTENDED_TESTS "Enable MPI tests with 8, 16, 32 processes" OFF)

if(POISSON_ENABLE_MPI)
    find_package(MPI QUIET COMPONENTS CXX)
    if(MPI_CXX_FOUND)
        add_library(poisson_mpi_domain STATIC src/mpi_domain.cpp)
        target_include_directories(poisson_mpi_domain PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(poisson_mpi_domain PUBLIC MPI::MPI_CXX)

        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(poisson_mpi_domain PRIVATE -Wall -Wextra -Wpedantic)
        endif()

        add_library(poisson_mpi_operator STATIC src/operator_mpi.cpp)
        target_include_directories(poisson_mpi_operator PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(poisson_mpi_operator PUBLIC
            poisson_mpi_domain poisson_core)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(poisson_mpi_operator PRIVATE -Wall -Wextra -Wpedantic)
        endif()

        add_library(poisson_mpi_pcg STATIC src/pcg_mpi.cpp)
        target_include_directories(poisson_mpi_pcg PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(poisson_mpi_pcg PUBLIC poisson_mpi_operator)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(poisson_mpi_pcg PRIVATE -Wall -Wextra -Wpedantic)
        endif()

        add_library(poisson_mpi_solution STATIC src/mpi_solution.cpp)
        target_include_directories(poisson_mpi_solution PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_link_libraries(poisson_mpi_solution PUBLIC poisson_mpi_domain)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(poisson_mpi_solution PRIVATE -Wall -Wextra -Wpedantic)
        endif()

        add_executable(poisson_mpi src/main_mpi.cpp)
        target_link_libraries(poisson_mpi PRIVATE poisson_mpi_pcg poisson_mpi_solution)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(poisson_mpi PRIVATE -Wall -Wextra -Wpedantic)
        endif()

        add_library(poisson_hybrid_core STATIC src/operator_hybrid.cpp src/pcg_hybrid.cpp)
        target_link_libraries(poisson_hybrid_core PUBLIC poisson_mpi_operator OpenMP::OpenMP_CXX)
        add_executable(poisson_hybrid src/main_mpi.cpp)
        target_compile_definitions(poisson_hybrid PRIVATE POISSON_HYBRID=1)
        target_link_libraries(poisson_hybrid PRIVATE poisson_hybrid_core poisson_mpi_solution)
        foreach(target poisson_hybrid_core poisson_hybrid)
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
            endif()
        endforeach()

        if(BUILD_TESTING AND MPIEXEC_EXECUTABLE)
            add_executable(poisson_mpi_domain_tests tests/test_mpi_domain.cpp)
            target_link_libraries(poisson_mpi_domain_tests PRIVATE poisson_mpi_domain)
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(poisson_mpi_domain_tests PRIVATE -Wall -Wextra -Wpedantic)
            endif()

            add_executable(poisson_mpi_operator_tests tests/test_mpi_operator.cpp)
            target_link_libraries(poisson_mpi_operator_tests PRIVATE poisson_mpi_operator)
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(poisson_mpi_operator_tests PRIVATE -Wall -Wextra -Wpedantic)
            endif()

            add_executable(poisson_mpi_pcg_tests tests/test_mpi_pcg.cpp)
            target_link_libraries(poisson_mpi_pcg_tests PRIVATE poisson_mpi_pcg)
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(poisson_mpi_pcg_tests PRIVATE -Wall -Wextra -Wpedantic)
            endif()

            add_executable(poisson_mpi_solution_tests tests/test_mpi_solution.cpp)
            target_link_libraries(poisson_mpi_solution_tests PRIVATE
                poisson_mpi_solution poisson_mpi_pcg)
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(poisson_mpi_solution_tests PRIVATE -Wall -Wextra -Wpedantic)
            endif()

            add_executable(poisson_hybrid_operator_tests tests/test_hybrid_operator.cpp)
            target_link_libraries(poisson_hybrid_operator_tests PRIVATE poisson_hybrid_core)
            add_executable(poisson_hybrid_pcg_tests tests/test_hybrid_pcg.cpp)
            target_link_libraries(poisson_hybrid_pcg_tests PRIVATE poisson_hybrid_core poisson_mpi_pcg poisson_omp_core)
            foreach(target poisson_hybrid_operator_tests poisson_hybrid_pcg_tests)
                if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
                endif()
            endforeach()
            # Include degeneracies P x 1 and 1 x T, both mandatory controls,
            # uneven blocks and 4 x 2. CTest knows the worker count.
            foreach(config 1x1 1x4 2x1 2x4 4x2)
                string(REPLACE "x" ";" dims "${config}")
                list(GET dims 0 p)
                list(GET dims 1 t)
                math(EXPR workers "${p} * ${t}")
                foreach(kind operator pcg)
                    add_test(NAME hybrid_${kind}_${config}
                        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${p}"
                            ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:poisson_hybrid_${kind}_tests>"
                            ${MPIEXEC_POSTFLAGS})
                    set_tests_properties(hybrid_${kind}_${config} PROPERTIES
                        PROCESSORS ${workers} TIMEOUT 120
                        ENVIRONMENT "OMP_NUM_THREADS=${t};OMP_DYNAMIC=FALSE")
                endforeach()
            endforeach()
            foreach(p 1 2)
                add_test(NAME hybrid_cli_${p}x4
                    COMMAND "${CMAKE_COMMAND}"
                        "-DMPIEXEC=${MPIEXEC_EXECUTABLE}"
                        "-DMPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}"
                        "-DMPI_PREFLAGS=${MPIEXEC_PREFLAGS}"
                        "-DMPI_POSTFLAGS=${MPIEXEC_POSTFLAGS}"
                        "-DMPI_PROCS=${p}"
                        "-DPOISSON_EXE=$<TARGET_FILE:poisson_hybrid>"
                        "-DSOLUTION_FILE=${CMAKE_CURRENT_BINARY_DIR}/hybrid_cli_${p}x4.csv"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hybrid_cli.cmake")
                math(EXPR workers "${p} * 4")
                set_tests_properties(hybrid_cli_${p}x4 PROPERTIES
                    PROCESSORS ${workers} TIMEOUT 120
                    ENVIRONMENT "OMP_NUM_THREADS=4;OMP_DYNAMIC=FALSE")
            endforeach()

            set(_poisson_mpi_test_counts 1 2 4)
            if(POISSON_MPI_EXTENDED_TESTS)
                list(APPEND _poisson_mpi_test_counts 8 16 32)
            endif()
            foreach(p IN LISTS _poisson_mpi_test_counts)
                add_test(NAME mpi_domain_${p}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${p}"
                            ${MPIEXEC_PREFLAGS}
                            "$<TARGET_FILE:poisson_mpi_domain_tests>"
                            ${MPIEXEC_POSTFLAGS})
                set_tests_properties(mpi_domain_${p} PROPERTIES PROCESSORS ${p} TIMEOUT 120)

                add_test(NAME mpi_operator_${p}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${p}"
                            ${MPIEXEC_PREFLAGS}
                            "$<TARGET_FILE:poisson_mpi_operator_tests>"
                            ${MPIEXEC_POSTFLAGS})
                set_tests_properties(mpi_operator_${p} PROPERTIES PROCESSORS ${p} TIMEOUT 120)

                add_test(NAME mpi_pcg_${p}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${p}"
                            ${MPIEXEC_PREFLAGS}
                            "$<TARGET_FILE:poisson_mpi_pcg_tests>"
                            ${MPIEXEC_POSTFLAGS})
                set_tests_properties(mpi_pcg_${p} PROPERTIES PROCESSORS ${p} TIMEOUT 120)

                add_test(NAME mpi_solution_${p}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${p}"
                            ${MPIEXEC_PREFLAGS}
                            "$<TARGET_FILE:poisson_mpi_solution_tests>"
                            ${MPIEXEC_POSTFLAGS})
                set_tests_properties(mpi_solution_${p} PROPERTIES PROCESSORS ${p} TIMEOUT 120)

                add_test(NAME mpi_cli_${p}
                    COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${p}"
                            ${MPIEXEC_PREFLAGS}
                            "$<TARGET_FILE:poisson_mpi>" 20 20
                            ${MPIEXEC_POSTFLAGS})
                set_tests_properties(mpi_cli_${p} PROPERTIES
                    PROCESSORS ${p} TIMEOUT 120
                    PASS_REGULAR_EXPRESSION "Converged: yes")
            endforeach()

            add_test(NAME mpi_cli_export_2
                COMMAND "${CMAKE_COMMAND}"
                    "-DMPIEXEC=${MPIEXEC_EXECUTABLE}"
                    "-DMPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}"
                    "-DMPI_PROCS=2"
                    "-DPOISSON_EXE=$<TARGET_FILE:poisson_mpi>"
                    "-DSOLUTION_FILE=${CMAKE_CURRENT_BINARY_DIR}/mpi_cli_export_test.csv"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mpi_cli.cmake")
            set_tests_properties(mpi_cli_export_2 PROPERTIES PROCESSORS 2 TIMEOUT 120)
        endif()
    else()
        message(STATUS "MPI C++ not found: MPI domain component is skipped")
    endif()
endif()
