// 2D MLS-MPM water: CUDA simulation, SDL2 display.
// Algorithm reference: https://github.com/taichi-dev/taichi/blob/master/python/taichi/examples/simulation/mpm88.py
// Density-based fluid transfer: https://nialltl.neocities.org/articles/mpm_guide
#define SDL_MAIN_HANDLED
#include <SDL.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

// Fixed grid and water volume.
constexpr int grid_size = 128, default_particles = 10000;
constexpr int grid_count = grid_size * grid_size, threads = 256;
constexpr int window_size = 800, substeps = 160;
constexpr float dx = 1.0f / grid_size, dt = 0.0001f;
constexpr float water_width = 0.3125f, water_height = 0.5f;
constexpr float rest_density = 1.0f, bulk_modulus = 400.0f, gravity = 9.8f;
constexpr float wall = 3 * dx;

struct Particle {
    float2 x, v;
    float4 C; // 2x2 affine velocity matrix, row-major: xx, xy, yx, yy
    float density; // reconstructed from grid mass in P2G2
};
struct Node { float2 v; float mass; }; // momentum during P2G; velocity afterwards

void cuda_check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void sdl_check(int result) {
    if (result < 0) throw std::runtime_error(SDL_GetError());
}

// Quadratic B-spline weights for the 3x3 stencil.
__device__ void weights(float f, float w[3]) {
    w[0] = 0.5f * (1.5f - f) * (1.5f - f);
    w[1] = 0.75f - (f - 1.0f) * (f - 1.0f);
    w[2] = 0.5f * (f - 0.5f) * (f - 0.5f);
}

__global__ void initialize(Particle* particles, int count, int columns, int rows) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    Particle p{};
    // Jitter the initial lattice to reduce striping.
    unsigned h = (unsigned(id) + 1) * 747796405u + 2891336453u;
    h = (h ^ (h >> 16)) * 2246822519u;
    float jx = (float(h & 65535u) / 65536 - 0.5f) * 0.6f;
    float jy = (float(h >> 16) / 65536 - 0.5f) * 0.6f;
    p.x = make_float2(0.12f + (id % columns + 0.5f + jx) * water_width / columns,
                     0.22f + (id / columns + 0.5f + jy) * water_height / rows);
    p.density = rest_density;
    particles[id] = p;
}

// P2G1: scatter mass and APIC momentum.
__global__ void p2g1(const Particle* particles, Node* grid, int count, float particle_volume) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    float particle_mass = particle_volume * rest_density;
    Particle p = particles[id];
    int bx = int(floorf(p.x.x / dx - 0.5f));
    int by = int(floorf(p.x.y / dx - 0.5f));
    float fx = p.x.x / dx - bx, fy = p.x.y / dx - by;
    float wx[3], wy[3];
    weights(fx, wx); weights(fy, wy);

    float4 A = make_float4(particle_mass * p.C.x, particle_mass * p.C.y,
                          particle_mass * p.C.z, particle_mass * p.C.w);
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            float w = wx[i] * wy[j];
            float rx = (i - fx) * dx, ry = (j - fy) * dx;
            Node& n = grid[(by + j) * grid_size + bx + i];
            // Shared grid nodes require atomic updates.
            atomicAdd(&n.mass, w * particle_mass);
            atomicAdd(&n.v.x, w * (particle_mass * p.v.x + A.x * rx + A.y * ry));
            atomicAdd(&n.v.y, w * (particle_mass * p.v.y + A.z * rx + A.w * ry));
        }
    }
}

// P2G2: gather density from the completed mass grid, then scatter pressure forces.
__global__ void p2g2(Particle* particles, Node* grid, int count, float particle_volume) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    float2 x = particles[id].x;
    int bx = int(floorf(x.x / dx - 0.5f));
    int by = int(floorf(x.y / dx - 0.5f));
    float fx = x.x / dx - bx, fy = x.y / dx - by;
    float wx[3], wy[3];
    weights(fx, wx); weights(fy, wy);

    float density = 0;
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
            density += wx[i] * wy[j] * grid[(by + j) * grid_size + bx + i].mass;
    density /= dx * dx;
    particles[id].density = density;

    // Linear equation of state; no attraction where the fluid is under-dense.
    float pressure = fmaxf(0.0f, bulk_modulus * (density / rest_density - 1.0f));
    float volume = particle_volume * rest_density / fmaxf(density, 1e-8f);
    float stress = dt * 4 * volume * pressure / (dx * dx);
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            float w = wx[i] * wy[j];
            Node& n = grid[(by + j) * grid_size + bx + i];
            atomicAdd(&n.v.x, w * stress * (i - fx) * dx);
            atomicAdd(&n.v.y, w * stress * (j - fy) * dx);
        }
    }
}

// Grid velocity, gravity, and slip boundaries.
__global__ void update_grid(Node* grid) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= grid_count || grid[id].mass <= 0) return;
    Node& n = grid[id];
    n.v.x /= n.mass;
    n.v.y = n.v.y / n.mass - dt * gravity;
    int x = id % grid_size, y = id / grid_size;
    if ((x < 3 && n.v.x < 0) || (x >= grid_size - 3 && n.v.x > 0)) n.v.x = 0;
    if ((y < 3 && n.v.y < 0) || (y >= grid_size - 3 && n.v.y > 0)) n.v.y = 0;
}

// Grid-to-particle transfer and advection.
__global__ void grid_to_particles(Particle* particles, const Node* grid, int count) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    Particle p = particles[id];
    int bx = int(floorf(p.x.x / dx - 0.5f));
    int by = int(floorf(p.x.y / dx - 0.5f));
    float fx = p.x.x / dx - bx, fy = p.x.y / dx - by;
    float wx[3], wy[3];
    weights(fx, wx); weights(fy, wy);
    p.v = make_float2(0, 0);
    p.C = make_float4(0, 0, 0, 0);
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            float w = wx[i] * wy[j];
            float2 v = grid[(by + j) * grid_size + bx + i].v;
            float rx = i - fx, ry = j - fy;
            p.v.x += w * v.x; p.v.y += w * v.y;
            float a = 4 * w / dx;
            p.C.x += a * v.x * rx; p.C.y += a * v.x * ry;
            p.C.z += a * v.y * rx; p.C.w += a * v.y * ry;
        }
    }
    p.x.x += dt * p.v.x;
    p.x.y += dt * p.v.y;
    // Keep the interpolation stencil inside the grid.
    if (p.x.x < wall) { p.x.x = wall; p.v.x = fmaxf(p.v.x, 0); }
    if (p.x.x > 1 - wall) { p.x.x = 1 - wall; p.v.x = fminf(p.v.x, 0); }
    if (p.x.y < wall) { p.x.y = wall; p.v.y = fmaxf(p.v.y, 0); }
    if (p.x.y > 1 - wall) { p.x.y = 1 - wall; p.v.y = fminf(p.v.y, 0); }
    particles[id] = p;
}

struct Simulation {
    int count;
    float volume;
    Particle* particles = nullptr;
    Node* grid = nullptr;
    std::vector<Particle> host;
    explicit Simulation(int count) : count(count), volume(water_width * water_height / count), host(count) {
        cuda_check(cudaMalloc(&particles, count * sizeof(Particle)));
        try {
            cuda_check(cudaMalloc(&grid, grid_count * sizeof(Node)));
            reset();
        } catch (...) { cudaFree(grid); cudaFree(particles); throw; }
    }
    ~Simulation() {
        cudaFree(grid);
        cudaFree(particles);
    }
    void reset() {
        int columns = std::max(1, int(std::ceil(std::sqrt(count * water_width / water_height))));
        int rows = (count + columns - 1) / columns;
        initialize<<<(count + threads - 1) / threads, threads>>>(particles, count, columns, rows);
        cuda_check(cudaGetLastError());
        download();
    }
    void advance(int steps) {
        for (int i = 0; i < steps; ++i) {
            cuda_check(cudaMemset(grid, 0, grid_count * sizeof(Node)));
            p2g1<<<(count + threads - 1) / threads, threads>>>(particles, grid, count, volume);
            cuda_check(cudaGetLastError());
            // Same-stream kernel ordering completes all grid mass writes before P2G2.
            p2g2<<<(count + threads - 1) / threads, threads>>>(particles, grid, count, volume);
            cuda_check(cudaGetLastError());
            update_grid<<<(grid_count + threads - 1) / threads, threads>>>(grid);
            cuda_check(cudaGetLastError());
            grid_to_particles<<<(count + threads - 1) / threads, threads>>>(particles, grid, count);
            cuda_check(cudaGetLastError());
        }
    }
    void download() {
        cuda_check(cudaMemcpy(host.data(), particles, count * sizeof(Particle), cudaMemcpyDeviceToHost));
    }
    std::vector<Node> grid_snapshot() const {
        std::vector<Node> result(grid_count);
        cuda_check(cudaMemcpy(result.data(), grid, grid_count * sizeof(Node), cudaMemcpyDeviceToHost));
        return result;
    }
};

// Check particle state and bounds.
void validate(const std::vector<Particle>& particles) {
    for (const Particle& p : particles) {
        if (!std::isfinite(p.x.x) || !std::isfinite(p.x.y) ||
            !std::isfinite(p.v.x) || !std::isfinite(p.v.y) ||
            !std::isfinite(p.C.x) || !std::isfinite(p.C.y) ||
            !std::isfinite(p.C.z) || !std::isfinite(p.C.w) ||
            !std::isfinite(p.density) || p.density <= 0 ||
            p.x.x < wall || p.x.x > 1 - wall || p.x.y < wall || p.x.y > 1 - wall)
            throw std::runtime_error("Unstable particle or particle outside the box");
    }
}

void check_mass(const Simulation& sim) {
    std::vector<Node> grid = sim.grid_snapshot();
    double mass = 0;
    for (const Node& n : grid) mass += n.mass;
    double expected = water_width * water_height * rest_density;
    if (!std::isfinite(mass) || std::abs(mass - expected) > 1e-4 * expected)
        throw std::runtime_error("Particle-to-grid transfer did not conserve mass");
}

void benchmark() {
    constexpr int warmup = 2048, steps = 2048, trials = 5;
    cudaEvent_t start, stop;
    cuda_check(cudaEventCreate(&start));
    cuda_check(cudaEventCreate(&stop));
    std::puts("particles,grid_size,warmup_steps,timed_steps,trials,gpu_ms_per_step,wall_ms_per_step,min_gpu_ms_per_step,max_gpu_ms_per_step,million_particle_steps_per_second,simulation_fps,device_memory_mib");
    for (int count : {100, 1000, 10000, 100000, 1000000}) {
        Simulation sim(count);
        float gpu[trials];
        double wall_time[trials];
        for (int trial = 0; trial < trials; ++trial) {
            sim.reset();
            sim.advance(warmup);
            cuda_check(cudaDeviceSynchronize());
            auto begin = std::chrono::steady_clock::now();
            cuda_check(cudaEventRecord(start));
            sim.advance(steps);
            cuda_check(cudaEventRecord(stop));
            cuda_check(cudaEventSynchronize(stop));
            wall_time[trial] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / steps;
            cuda_check(cudaEventElapsedTime(&gpu[trial], start, stop));
            gpu[trial] /= steps;
            sim.download();
            validate(sim.host);
            check_mass(sim);
        }
        std::sort(gpu, gpu + trials);
        std::sort(wall_time, wall_time + trials);
        double ms = gpu[trials / 2];
        double memory = (count * sizeof(Particle) + grid_count * sizeof(Node)) / (1024.0 * 1024.0);
        std::printf("%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f\n",
            count, grid_size, warmup, steps, trials, ms, wall_time[trials / 2], gpu[0], gpu[trials - 1],
            count / (ms * 1000), 1000 / (ms * substeps), memory);
        std::fflush(stdout);
    }
    cuda_check(cudaEventDestroy(stop));
    cuda_check(cudaEventDestroy(start));
}

struct Display {
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    std::vector<SDL_Rect> dots;
    ~Display() { SDL_DestroyRenderer(renderer); SDL_DestroyWindow(window); SDL_Quit(); }
    void open() {
        SDL_SetMainReady();
        sdl_check(SDL_Init(SDL_INIT_VIDEO));
        window = SDL_CreateWindow("MPM water | Space: pause | R: reset | Esc: quit",
            SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, window_size, window_size,
            SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
        if (!window) throw std::runtime_error(SDL_GetError());
        renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
        if (!renderer) renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_SOFTWARE);
        if (!renderer) throw std::runtime_error(SDL_GetError());
        sdl_check(SDL_RenderSetLogicalSize(renderer, window_size, window_size));
    }
    void draw(const std::vector<Particle>& particles) {
        sdl_check(SDL_SetRenderDrawColor(renderer, 10, 18, 30, 255));
        sdl_check(SDL_RenderClear(renderer));
        sdl_check(SDL_SetRenderDrawColor(renderer, 48, 174, 244, 255));
        dots.resize(particles.size());
        for (size_t i = 0; i < particles.size(); ++i) {
            const float2 p = particles[i].x;
            dots[i] = {int(p.x * (window_size - 1)) - 1,
                       int((1 - p.y) * (window_size - 1)) - 1, 3, 3};
        }
        sdl_check(SDL_RenderFillRects(renderer, dots.data(), int(dots.size())));
        int inset = int(wall * (window_size - 1));
        SDL_Rect box{inset-2, inset-2, window_size-2*inset+4, window_size-2*inset+4};
        sdl_check(SDL_SetRenderDrawColor(renderer, 76, 94, 116, 255));
        sdl_check(SDL_RenderDrawRect(renderer, &box));
        SDL_RenderPresent(renderer);
    }
};

// Writes the same picture as Display::draw to a binary PPM.
void save_frame(const std::string& path, const std::vector<Particle>& particles) {
    std::vector<unsigned char> image(window_size * window_size * 3);
    auto plot = [&](int x, int y, unsigned char r, unsigned char g, unsigned char b) {
        if (x < 0 || y < 0 || x >= window_size || y >= window_size) return;
        unsigned char* pixel = &image[(size_t(y) * window_size + x) * 3];
        pixel[0] = r; pixel[1] = g; pixel[2] = b;
    };
    for (size_t i = 0; i < image.size(); i += 3) { image[i] = 10; image[i+1] = 18; image[i+2] = 30; }
    for (const Particle& p : particles) {
        int x = int(p.x.x * (window_size - 1)) - 1, y = int((1 - p.x.y) * (window_size - 1)) - 1;
        for (int dy = 0; dy < 3; ++dy)
            for (int dx = 0; dx < 3; ++dx) plot(x + dx, y + dy, 48, 174, 244);
    }
    int inset = int(wall * (window_size - 1)), lo = inset - 2, hi = window_size - inset + 1;
    for (int t = lo; t <= hi; ++t) {
        plot(t, lo, 76, 94, 116); plot(t, hi, 76, 94, 116);
        plot(lo, t, 76, 94, 116); plot(hi, t, 76, 94, 116);
    }
    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) throw std::runtime_error("Cannot write " + path);
    std::fprintf(file, "P6\n%d %d\n255\n", window_size, window_size);
    std::fwrite(image.data(), 1, image.size(), file);
    std::fclose(file);
}

int main(int argc, char** argv) {
    try {
        std::string record_dir;
        bool headless = false, run_benchmark = false;
        int particle_count = default_particles;
        int frames = 0; // zero means interactive until closed
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--headless") headless = true;
            else if (arg == "--benchmark") run_benchmark = true;
            else if (arg == "--record" && i+1 < argc) { record_dir = argv[++i]; headless = true; }
            else if ((arg == "--frames" || arg == "--particles") && i+1 < argc) {
                std::string value = argv[++i];
                size_t used = 0;
                int number = std::stoi(value, &used);
                if (number <= 0 || used != value.size()) throw std::runtime_error(arg + " must be a positive integer");
                if (arg == "--frames") frames = number;
                else {
                    if (number > 1000000) throw std::runtime_error("--particles supports 1 to 1000000");
                    particle_count = number;
                }
            }
            else if (arg == "--help") {
                std::puts("mpm_water [--particles N] [--headless] [--frames N] [--record DIR] [--benchmark]\n"
                          "Space: pause/resume. R: reset. Esc: quit.\n"
                          "--headless defaults to 240 frames. --record DIR runs headless and writes DIR/frame_NNNN.ppm.\n"
                          "--benchmark requires CUDA and runs five particle counts.");
                return 0;
            } else throw std::runtime_error("Unknown or incomplete argument: " + arg);
        }
        if (headless && !frames) frames = 240;
        if (!record_dir.empty()) std::filesystem::create_directories(record_dir);
        cudaDeviceProp device{};
        cuda_check(cudaGetDeviceProperties(&device, 0));
        cuda_check(cudaSetDevice(0));
        std::fprintf(stderr, "GPU: %s\n", device.name);
        if (run_benchmark) {
            benchmark();
            return 0;
        }
        Simulation sim(particle_count);
        Display display;
        if (!headless) display.open();
        bool running = true, paused = false;
        int frame = 0;
        while (running && (!frames || frame < frames)) {
            Uint64 tick = SDL_GetPerformanceCounter();
            SDL_Event event;
            if (!headless) while (SDL_PollEvent(&event)) {
                if (event.type == SDL_QUIT) running = false;
                if (event.type == SDL_KEYDOWN && !event.key.repeat) {
                    if (event.key.keysym.sym == SDLK_ESCAPE) running = false;
                    if (event.key.keysym.sym == SDLK_SPACE) paused = !paused;
                    if (event.key.keysym.sym == SDLK_r) sim.reset();
                }
            }
            if (!running) break;
            if (!paused) {
                sim.advance(substeps);
                sim.download();
                validate(sim.host);
                ++frame;
                if (!record_dir.empty()) {
                    char name[32];
                    std::snprintf(name, sizeof name, "/frame_%04d.ppm", frame);
                    save_frame(record_dir + name, sim.host);
                }
            }
            if (!headless) {
                display.draw(sim.host);
                double elapsed = double(SDL_GetPerformanceCounter() - tick) / SDL_GetPerformanceFrequency();
                if (elapsed < 1.0/60) SDL_Delay(Uint32((1.0/60 - elapsed) * 1000));
            }
        }
        double mean_y = 0;
        for (const Particle& p : sim.host) {
            mean_y += p.x.y / particle_count;
        }
        if (headless && frame >= 60 && mean_y >= 0.46)
            throw std::runtime_error("Water did not fall under gravity");
        if (headless) check_mass(sim);
        std::printf("OK: %d particles, %d frames\n", particle_count, frame);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }
    return 0;
}
