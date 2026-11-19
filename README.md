Spatially-adaptive, GPU-accelerated material point method. More to come. 

To visualize CPU baselines, make sure to have ffmpeg installed for rendering with `sudo apt install ffmpeg`. Run the binary as `./binary frames steps-per-frame` to generate frames and `ffmpeg -framerate 30 -i frames/frame_%04d.ppm -c:v libx264 -pix_fmt yuv420p binary_name.mp4`. Replace `frames`, `steps-per-frame`, and `binary_name.mp4` with desired numbers and output name. 

To run the spatially adaptive gimp:

After running `make` in the directory `cpu_sims/sa_gimp_water_2d`, run `./gimp_water [-n frames] [--mode adaptive|coarse|fine]`
