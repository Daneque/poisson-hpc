
cmake_minimum_required(VERSION 3.16)

project(poisson_hpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(poisson_core STATIC
    src/geometry.cpp
    src/grid.cpp
)

target_include_directories(poisson_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

add_executable(poisson_serial src/main.cpp)

target_link_libraries(poisson_serial
    PRIVATE poisson_core
)

add_executable(poisson_omp src/main.cpp)

target_link_libraries(poisson_omp
    PRIVATE poisson_core OpenMP::OpenMP_CXX
)

include(CTest)

if(BUILD_TESTING)
    add_executable(poisson_tests
        tests/test_geometry_grid.cpp
    )

    target_link_libraries(poisson_tests
        PRIVATE poisson_core
    )
endif()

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
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(poisson_tests PRIVATE
            -Wall -Wextra -Wpedantic
        )
    endif()

    add_test(NAME geometry_grid COMMAND poisson_tests)
endif()
