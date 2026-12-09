# CMake generated Testfile for 
# Source directory: /home/rohitm06/cs599a1/spatially-adaptive-gpu-mpm/gpu_sims/sa_gimp_water_2d
# Build directory: /home/rohitm06/cs599a1/spatially-adaptive-gpu-mpm/gpu_sims/sa_gimp_water_2d/build-v100-grid-aos
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[grid_layout_check_warp]=] "/home/rohitm06/cs599a1/spatially-adaptive-gpu-mpm/gpu_sims/sa_gimp_water_2d/build-v100-grid-aos/grid_layout_check" "--tiling" "on")
set_tests_properties([=[grid_layout_check_warp]=] PROPERTIES  _BACKTRACE_TRIPLES "/home/rohitm06/cs599a1/spatially-adaptive-gpu-mpm/gpu_sims/sa_gimp_water_2d/CMakeLists.txt;55;add_test;/home/rohitm06/cs599a1/spatially-adaptive-gpu-mpm/gpu_sims/sa_gimp_water_2d/CMakeLists.txt;0;")
add_test([=[grid_layout_check_atomic]=] "/home/rohitm06/cs599a1/spatially-adaptive-gpu-mpm/gpu_sims/sa_gimp_water_2d/build-v100-grid-aos/grid_layout_check" "--tiling" "off")
set_tests_properties([=[grid_layout_check_atomic]=] PROPERTIES  _BACKTRACE_TRIPLES "/home/rohitm06/cs599a1/spatially-adaptive-gpu-mpm/gpu_sims/sa_gimp_water_2d/CMakeLists.txt;56;add_test;/home/rohitm06/cs599a1/spatially-adaptive-gpu-mpm/gpu_sims/sa_gimp_water_2d/CMakeLists.txt;0;")
