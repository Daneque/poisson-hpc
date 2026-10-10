
cmake_minimum_required(VERSION 3.16)

project(poisson_hpc LANGUAGES CXX)

# C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# OpenMP support
find_package(OpenMP REQUIRED COMPONENTS CXX)

# Shared numerical library
# All computational kernels are serial at this stage.
add_library(poisson_core STATIC
    src/geometry.cpp
    src/grid.cpp
    src/operator.cpp
    src/pcg.cpp
)

target_include_directories(poisson_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# Serial executable
add_executable(poisson_serial
    src/main.cpp
)

target_link_libraries(poisson_serial
    PRIVATE poisson_core
)

# OpenMP-enabled executable
add_executable(poisson_omp
    src/main.cpp
)

target_link_libraries(poisson_omp
    PRIVATE poisson_core OpenMP::OpenMP_CXX
)

# Automated testing
include(CTest)

if(BUILD_TESTING)

    # Geometry and grid tests
    add_executable(poisson_tests
        tests/test_geometry_grid.cpp
    )

    target_link_libraries(poisson_tests
        PRIVATE poisson_core
    )

    add_test(
        NAME geometry_grid
        COMMAND poisson_tests
    )

    # Matrix-free operator tests
    add_executable(poisson_operator_tests
        tests/test_operator.cpp
    )

    target_link_libraries(poisson_operator_tests
        PRIVATE poisson_core
    )

    add_test(
        NAME matrix_free_operator
        COMMAND poisson_operator_tests
    )

    # PCG solver tests
    add_executable(poisson_pcg_tests
        tests/test_pcg.cpp
    )

    target_link_libraries(poisson_pcg_tests
        PRIVATE poisson_core
    )

    add_test(
        NAME pcg_solver
        COMMAND poisson_pcg_tests
    )

endif()

# Compiler warnings
foreach(target poisson_core poisson_serial poisson_omp)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()
endforeach()

if(BUILD_TESTING)
    foreach(
        target
        poisson_tests
        poisson_operator_tests
        poisson_pcg_tests
    )
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${target} PRIVATE
                -Wall
                -Wextra
                -Wpedantic
            )
        endif()
    endforeach()
endif()
