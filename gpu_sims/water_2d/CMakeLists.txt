cmake_minimum_required(VERSION 3.23)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES all-major)
endif()
project(mpm_water LANGUAGES C CXX)

# Find the toolkit before enabling CUDA so standard installations work off PATH.
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}"
        CACHE FILEPATH "NVIDIA CUDA compiler" FORCE)
endif()
enable_language(CUDA)
option(MPM_FETCH_SDL "Download SDL2 if development files are missing" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Prefer a platform-provided SDL2 package.
find_package(SDL2 QUIET CONFIG)
if(NOT TARGET SDL2::SDL2 AND NOT TARGET SDL2::SDL2-static)
    find_path(SDL2_INCLUDE_DIR SDL.h PATH_SUFFIXES SDL2)
    find_library(SDL2_LIBRARY NAMES SDL2 SDL2-2.0 libSDL2-2.0.so.0)
    if(SDL2_INCLUDE_DIR AND SDL2_LIBRARY)
        add_library(SDL2::SDL2 UNKNOWN IMPORTED)
        set_target_properties(SDL2::SDL2 PROPERTIES
            IMPORTED_LOCATION "${SDL2_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${SDL2_INCLUDE_DIR}")
    elseif(MPM_FETCH_SDL)
        include(FetchContent)
        if(POLICY CMP0135)
            cmake_policy(SET CMP0135 NEW)
        endif()
        set(SDL_SHARED OFF CACHE BOOL "" FORCE)
        set(SDL_STATIC ON CACHE BOOL "" FORCE)
        set(SDL_TEST OFF CACHE BOOL "" FORCE)
        set(SDL2_SUBDIR ".")
        if(SDL2_LIBRARY)
            # An installed runtime only needs matching public headers.
            set(SDL2_SUBDIR "headers-only")
        endif()
        FetchContent_Declare(SDL2
            URL https://www.libsdl.org/release/SDL2-2.32.10.tar.gz
            URL_HASH SHA256=5f5993c530f084535c65a6879e9b26ad441169b3e25d789d83287040a9ca5165
            SOURCE_SUBDIR "${SDL2_SUBDIR}")
        FetchContent_MakeAvailable(SDL2)
        if(SDL2_LIBRARY)
            add_library(SDL2::SDL2 UNKNOWN IMPORTED)
            set_target_properties(SDL2::SDL2 PROPERTIES
                IMPORTED_LOCATION "${SDL2_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${sdl2_SOURCE_DIR}/include")
        elseif(UNIX AND NOT APPLE AND NOT SDL_X11 AND NOT SDL_WAYLAND)
            message(FATAL_ERROR "SDL needs a desktop video backend. Install your distribution's SDL2 development package, then configure again.")
        endif()
    else()
        message(FATAL_ERROR "Install SDL2 development files or enable MPM_FETCH_SDL.")
    endif()
endif()

add_executable(mpm_water main.cu)
set_target_properties(mpm_water PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)

target_compile_features(mpm_water PRIVATE cxx_std_17)
target_compile_definitions(mpm_water PRIVATE NOMINMAX)
if(TARGET SDL2::SDL2-static)
    target_link_libraries(mpm_water PRIVATE SDL2::SDL2-static)
else()
    target_link_libraries(mpm_water PRIVATE SDL2::SDL2)
    get_target_property(SDL2_TYPE SDL2::SDL2 TYPE)
    if(WIN32 AND SDL2_TYPE STREQUAL "SHARED_LIBRARY")
        add_custom_command(TARGET mpm_water POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:SDL2::SDL2>" "$<TARGET_FILE_DIR:mpm_water>")
    endif()
endif()

enable_testing()
add_test(NAME water_smoke COMMAND mpm_water --headless --frames 80)
set_tests_properties(water_smoke PROPERTIES TIMEOUT 120)
