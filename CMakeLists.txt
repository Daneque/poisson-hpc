cmake_minimum_required(VERSION 3.16)
project(poisson_hpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(poisson_core STATIC
    src/geometry.cpp
    src/grid.cpp
    src/operator.cpp
    src/pcg.cpp
)
target_include_directories(poisson_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include")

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

foreach(target poisson_core poisson_omp_core poisson_serial poisson_omp)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()

option(POISSON_ENABLE_MPI "Build MPI and MPI+OpenMP solvers" ON)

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

    else()
        message(STATUS "MPI C++ not found: MPI domain component is skipped")
    endif()
endif()
