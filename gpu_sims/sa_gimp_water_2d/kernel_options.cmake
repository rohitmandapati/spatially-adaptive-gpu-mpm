# Kernel build options.
include_guard(GLOBAL)
option(MPM_COMPACT_G2P "Use scalar common-case G2P stencil weights" ON)
set(MPM_P2G_THREADS "128" CACHE STRING "CUDA threads per P2G block (128 or 256)")
set_property(CACHE MPM_P2G_THREADS PROPERTY STRINGS 128 256)
if(NOT MPM_P2G_THREADS MATCHES "^(128|256)$")
    message(FATAL_ERROR "MPM_P2G_THREADS must be 128 or 256")
endif()

set(MPM_GRID_LAYOUT "SOA" CACHE STRING "Grid node layout (AOS or SOA)")
set_property(CACHE MPM_GRID_LAYOUT PROPERTY STRINGS AOS SOA)
if(NOT MPM_GRID_LAYOUT MATCHES "^(AOS|SOA)$")
    message(FATAL_ERROR "MPM_GRID_LAYOUT must be AOS or SOA")
endif()

function(mpm_configure_kernels target)
    target_compile_definitions(${target} PRIVATE
        MPM_GRID_SOA=$<STREQUAL:${MPM_GRID_LAYOUT},SOA>
        MPM_COMPACT_G2P=$<BOOL:${MPM_COMPACT_G2P}>
        MPM_P2G_THREADS=${MPM_P2G_THREADS})
endfunction()
