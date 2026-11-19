CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
LDFLAGS  ?=

BIN  := gimp_water
SRCS := main.cpp adaptive_grid.cpp water_sim.cpp render.cpp
OBJS := $(SRCS:.cpp=.o)
HDRS := $(wildcard *.h)

all: $(BIN)

$(BIN): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Debug build with assertions and sanitizers
debug: CXXFLAGS := -O1 -g -std=c++17 -Wall -Wextra -fsanitize=address,undefined
debug: LDFLAGS  := -fsanitize=address,undefined
debug: clean $(BIN)

run: $(BIN)
	./$(BIN)

# Encode frames to video, e.g. `make video MODE=coarse` (requires ffmpeg)
MODE ?= adaptive
video:
	ffmpeg -y -framerate 60 -i frames_$(MODE)/frame_%04d.ppm -pix_fmt yuv420p water_$(MODE).mp4

clean:
	rm -f $(OBJS) $(BIN)

clean-frames:
	rm -rf frames_* water_*.mp4

.PHONY: all debug run video clean clean-frames
