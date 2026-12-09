cmake_minimum_required(VERSION 3.23)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 70) # Tesla V100
endif()
project(sa_gimp_water LANGUAGES C CXX)

# Find the toolkit before enabling CUDA so standard installations work off PATH.
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}"
        CACHE FILEPATH "NVIDIA CUDA compiler" FORCE)
endif()
enable_language(CUDA)
include("${CMAKE_CURRENT_SOURCE_DIR}/kernel_options.cmake")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The CPU sim is the reference: its grid builder seeds the GPU grid and particles,
# and --compare runs it side by side.
set(CPU_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../cpu_sims/sa_gimp_water_2d)

add_executable(sa_gimp_water
    main.cu
    water_sim.cu
    render.cpp
    ${CPU_DIR}/adaptive_grid.cpp
    ${CPU_DIR}/water_sim.cpp)
mpm_configure_kernels(sa_gimp_water)
target_include_directories(sa_gimp_water PRIVATE ${CPU_DIR})
set_target_properties(sa_gimp_water PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_options(sa_gimp_water PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Wno-deprecated-gpu-targets>) # -lineinfo: source lines in compute-sanitizer and ncu

# Grid-layout validation (tests/grid_layout_check.cu): stage-by-stage checks against a host
# reference, built with the same kernel options as sa_gimp_water.
add_executable(grid_layout_check
    tests/grid_layout_check.cu
    water_sim.cu
    ${CPU_DIR}/adaptive_grid.cpp
    ${CPU_DIR}/water_sim.cpp)
mpm_configure_kernels(grid_layout_check)
target_include_directories(grid_layout_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CPU_DIR})
set_target_properties(grid_layout_check PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_options(grid_layout_check PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Wno-deprecated-gpu-targets>)
enable_testing()
add_test(NAME grid_layout_check_warp COMMAND grid_layout_check --tiling on)
add_test(NAME grid_layout_check_atomic COMMAND grid_layout_check --tiling off)
