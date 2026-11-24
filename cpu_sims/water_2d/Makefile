CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra
LDFLAGS  ?=

BIN  := water_2d
SRCS := main.cpp

# Benchmark arguments: `make run FRAMES=60 STEPS=45`
FRAMES ?= 180
STEPS  ?= 45

all: $(BIN)

$(BIN): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

# Debug build with assertions and sanitizers
debug: CXXFLAGS := -O1 -g -std=c++20 -Wall -Wextra -fsanitize=address,undefined
debug: LDFLAGS  := -fsanitize=address,undefined
debug: clean $(BIN)

# Writes benchmark.csv and frames/<particles>/frame_*.ppm
run: $(BIN)
	./$(BIN) $(FRAMES) $(STEPS)

# Encode frames to video, e.g. `make video COUNT=10000` (requires ffmpeg)
COUNT ?= 1000
video:
	ffmpeg -y -framerate 30 -i frames/$(COUNT)/frame_%04d.ppm -c:v libx264 -pix_fmt yuv420p water_2d_$(COUNT).mp4

clean:
	rm -f $(BIN)

clean-frames:
	rm -rf frames water_2d_*.mp4

.PHONY: all debug run video clean clean-frames
