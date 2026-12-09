# Kernel build options.
include_guard(GLOBAL)
option(MPM_COMPACT_G2P "Use scalar common-case G2P stencil weights" ON)
set(MPM_P2G_THREADS "128" CACHE STRING "CUDA threads per P2G block (128 or 256)")
set_property(CACHE MPM_P2G_THREADS PROPERTY STRINGS 128 256)
if(NOT MPM_P2G_THREADS MATCHES "^(128|256)$")
    message(FATAL_ERROR "MPM_P2G_THREADS must be 128 or 256")
endif()
# Grid node storage: AOS (one gpu::Node record per node; the reference) or SOA (one
# contiguous array per scalar field). Same simulation either way.
set(MPM_GRID_LAYOUT "AOS" CACHE STRING "Grid node storage layout (AOS or SOA)")
set_property(CACHE MPM_GRID_LAYOUT PROPERTY STRINGS AOS SOA)
if(NOT MPM_GRID_LAYOUT MATCHES "^(AOS|SOA)$")
    message(FATAL_ERROR "MPM_GRID_LAYOUT must be AOS or SOA (got '${MPM_GRID_LAYOUT}')")
endif()
message(STATUS "MPM kernels: grid layout ${MPM_GRID_LAYOUT}, compact G2P ${MPM_COMPACT_G2P}, "
               "P2G threads ${MPM_P2G_THREADS}")

function(mpm_configure_kernels target)
    if(MPM_GRID_LAYOUT STREQUAL "SOA")
        set(grid_soa 1)
    else()
        set(grid_soa 0)
    endif()
    target_compile_definitions(${target} PRIVATE
        MPM_COMPACT_G2P=$<BOOL:${MPM_COMPACT_G2P}>
        MPM_P2G_THREADS=${MPM_P2G_THREADS}
        MPM_GRID_SOA=${grid_soa})
endfunction()
