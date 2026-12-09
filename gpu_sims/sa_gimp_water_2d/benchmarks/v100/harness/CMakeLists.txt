cmake_minimum_required(VERSION 3.23)
project(sa_gimp_validation LANGUAGES CXX CUDA)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT MPM_REPO)
  message(FATAL_ERROR "Pass -DMPM_REPO=/absolute/path/to/checkout")
endif()
set(GPU_DIR "${MPM_REPO}/gpu_sims/sa_gimp_water_2d")
set(CPU_DIR "${MPM_REPO}/cpu_sims/sa_gimp_water_2d")
add_executable(validate_gimp validate_gimp.cu "${GPU_DIR}/water_sim.cu"
  "${CPU_DIR}/adaptive_grid.cpp" "${CPU_DIR}/water_sim.cpp")
target_include_directories(validate_gimp PRIVATE "${GPU_DIR}" "${CPU_DIR}")
set_target_properties(validate_gimp PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_options(validate_gimp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
file(READ "${GPU_DIR}/water_sim.cuh" GPU_HEADER)
file(READ "${GPU_DIR}/gpu_types.cuh" GPU_TYPES_HEADER)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${GPU_DIR}/water_sim.cuh" "${GPU_DIR}/gpu_types.cuh")
if(GPU_HEADER MATCHES "setTiling")
  target_compile_definitions(validate_gimp PRIVATE HAVE_TILING=1)
endif()

# Definitions apply to both this driver and the linked simulator translation
# unit. Different AoSoA block sizes must never be mixed within one executable.
if(GPU_TYPES_HEADER MATCHES "MPM_PARTICLE_LAYOUT_AOSOA")
  set(MPM_PARTICLE_TILE_SIZE "32" CACHE STRING "Particles per AoSoA block")
  set_property(CACHE MPM_PARTICLE_TILE_SIZE PROPERTY STRINGS 32 64 128)
  if(NOT MPM_PARTICLE_TILE_SIZE MATCHES "^(32|64|128)$")
    message(FATAL_ERROR "MPM_PARTICLE_TILE_SIZE must be 32, 64, or 128")
  endif()
  target_compile_definitions(validate_gimp PRIVATE MPM_PARTICLE_TILE_SIZE=${MPM_PARTICLE_TILE_SIZE})
  set(VALIDATION_PARTICLE_LAYOUT "aosoa")
elseif(GPU_TYPES_HEADER MATCHES "struct ParticleSoA")
  set(VALIDATION_PARTICLE_LAYOUT "soa")
else()
  set(VALIDATION_PARTICLE_LAYOUT "aos")
endif()
target_compile_definitions(validate_gimp PRIVATE
  MPM_VALIDATION_PARTICLE_LAYOUT="${VALIDATION_PARTICLE_LAYOUT}")

# Reuse the simulator's option definitions instead of maintaining a second set
# of defaults that might silently validate a different kernel configuration.
if(EXISTS "${GPU_DIR}/kernel_options.cmake")
  include("${GPU_DIR}/kernel_options.cmake")
  mpm_configure_kernels(validate_gimp)
elseif(DEFINED MPM_P2G_THREADS OR DEFINED MPM_COMPACT_G2P)
  message(FATAL_ERROR "This checkout does not expose configurable P2G/G2P kernels")
endif()
