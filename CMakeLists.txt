
cmake_minimum_required(VERSION 3.16)

project(poisson_hpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)


find_package(OpenMP REQUIRED COMPONENTS CXX)


add_executable(poisson_serial
    src/main.cpp
)


add_executable(poisson_omp
    src/main.cpp
)

target_link_libraries(poisson_omp
    PRIVATE OpenMP::OpenMP_CXX
)


foreach(target poisson_serial poisson_omp)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )
    endif()
endforeach()
