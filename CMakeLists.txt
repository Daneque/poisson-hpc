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

add_executable(poisson_serial src/main.cpp)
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
