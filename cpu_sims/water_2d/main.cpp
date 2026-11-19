
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

// 2D weakly-compressible water MLS-MPM
// g++ -O3 -std=c++20 main.cpp -o water_2d
// ./water_2d 
// ffmpeg -framerate 30 -i frames/frame_%04d.ppm -c:v libx264 -pix_fmt yuv420p water_2d.mp4

constexpr int N = 128;
constexpr double DX = 1.0 / N;
constexpr double INV_DX = double(N);
constexpr double DT = 0.00015;
constexpr double GRAVITY = -9.81;
constexpr double RHO0 = 1.0;
constexpr double BULK = 40.0;
constexpr double GAMMA = 7.0;
constexpr double VISCOSITY = 0.002;
constexpr double SPACING = 0.55 * DX;
double VOLUME = SPACING * SPACING;
double MASS = RHO0 * VOLUME;

struct Vec2 {
    double x = 0, y = 0;

    Vec2 operator+(Vec2 b) const { return {x+b.x, y+b.y}; }
    Vec2 operator-(Vec2 b) const { return {x-b.x, y-b.y}; }
    Vec2 operator*(double s) const { return {x*s, y*s}; }
    Vec2 operator/(double s) const { return {x/s, y/s}; }
    Vec2& operator+=(Vec2 b) {
        x += b.x;
        y += b.y;
        return *this;
    }
};

struct Mat2 {
    double a=0, b=0, c=0, d=0;

    Vec2 operator*(Vec2 v) const {return {a*v.x+b*v.y, c*v.x+d*v.y};}
};

struct Particle {
    Vec2 x, v;
    Mat2 C;
    double J = 1.0;
};

struct Node {
    Vec2 v;  // Momentum in P2G, velocity after update
    double mass = 0;
};

std::vector<Particle> particles;
std::vector<Node> grid(N*N);

int index(int x, int y) { return x + N*y; }

// Initialize an arbitrary number of particles
// within the original water column
void initialize(int count) {
    particles.clear();
    particles.reserve(count);

    int cols = std::max(1, int(std::round(std::sqrt(count * 0.65))));
    int rows = (count + cols - 1) / cols;

    double sx = 64.0 * SPACING / std::max(1, cols - 1);
    double sy = 99.0 * SPACING / std::max(1, rows - 1);

    // Preserve original total water mass
    VOLUME = 6500.0 * SPACING * SPACING / count;
    MASS = RHO0 * VOLUME;

    for (int k = 0; k < count; ++k) {
        int i = k % cols;
        int j = k / cols;

        particles.push_back({
            {0.10 + i*sx, 0.065 + j*sy},
            {0, 0},
            {},
            1.0
        });
    }
}

void step() {
    // Clear grid
    std::fill(grid.begin(), grid.end(), Node{});

    // P2G
    for (const Particle& p : particles) {
        Vec2 cell = p.x * INV_DX;

        int bx = int(std::floor(cell.x - 0.5));
        int by = int(std::floor(cell.y - 0.5));

        Vec2 fx = cell - Vec2{double(bx), double(by)};

        double wx[3] = {
            0.5 * std::pow(1.5-fx.x, 2),
            0.75 - std::pow(fx.x-1.0, 2),
            0.5 * std::pow(fx.x-0.5, 2)
        };

        double wy[3] = {
            0.5 * std::pow(1.5-fx.y, 2),
            0.75 - std::pow(fx.y-1.0, 2),
            0.5 * std::pow(fx.y-0.5, 2)
        };

        double pressure = BULK * (std::pow(1.0 / p.J, GAMMA) - 1.0);

        Mat2 sigma{
            -pressure + 2*VISCOSITY*p.C.a,
            VISCOSITY*(p.C.b+p.C.c),
            VISCOSITY*(p.C.b+p.C.c),
            -pressure + 2*VISCOSITY*p.C.d
        };

        double scale = -DT * 4 * INV_DX * INV_DX * VOLUME * p.J;

        Mat2 affine{
            MASS*p.C.a + scale*sigma.a,
            MASS*p.C.b + scale*sigma.b,
            MASS*p.C.c + scale*sigma.c,
            MASS*p.C.d + scale*sigma.d
        };

        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) {
                int gx = bx+i;
                int gy = by+j;

                if (gx<0 || gx>=N || gy<0 || gy>=N)
                    continue;

                double w = wx[i]*wy[j];

                Vec2 dpos{
                    (i-fx.x)*DX,
                    (j-fx.y)*DX
                };

                Node& node = grid[index(gx,gy)];

                node.mass += w*MASS;
                node.v += (p.v*MASS + affine*dpos)*w;
            }
        }
    }

    // Grid update
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            Node& node = grid[index(x,y)];

            if (node.mass <= 0)
                continue;

            node.v = node.v / node.mass;
            node.v.y += DT * GRAVITY;

            if (x<3 && node.v.x<0) node.v.x=0;
            if (x>N-4 && node.v.x>0) node.v.x=0;
            if (y<3 && node.v.y<0) node.v.y=0;
            if (y>N-4 && node.v.y>0) node.v.y=0;
        }
    }

    // G2P
    for (Particle& p : particles) {
        Vec2 cell = p.x * INV_DX;

        int bx = int(std::floor(cell.x-0.5));
        int by = int(std::floor(cell.y-0.5));

        Vec2 fx = cell - Vec2{double(bx), double(by)};

        double wx[3] = {
            0.5*std::pow(1.5-fx.x,2),
            0.75-std::pow(fx.x-1.0,2),
            0.5*std::pow(fx.x-0.5,2)
        };

        double wy[3] = {
            0.5*std::pow(1.5-fx.y,2),
            0.75-std::pow(fx.y-1.0,2),
            0.5*std::pow(fx.y-0.5,2)
        };

        Vec2 new_v{};
        Mat2 new_C{};

        for (int j=0; j<3; ++j) {
            for (int i=0; i<3; ++i) {
                int gx=bx+i, gy=by+j;

                if (gx<0 || gx>=N || gy<0 || gy>=N)
                    continue;

                double w=wx[i]*wy[j];
                Vec2 v=grid[index(gx,gy)].v;

                new_v += v*w;

                double k=4*INV_DX*w;

                new_C.a += k*v.x*(i-fx.x);
                new_C.b += k*v.x*(j-fx.y);
                new_C.c += k*v.y*(i-fx.x);
                new_C.d += k*v.y*(j-fx.y);
            }
        }

        p.v = new_v;
        p.C = new_C;

        p.J *= std::exp(DT*(new_C.a+new_C.d));
        p.x += p.v*DT;

        double lo=2*DX;
        double hi=1-2*DX;

        if (p.x.x<lo) {
            p.x.x=lo;
            p.v.x=std::max(0.0,p.v.x);
        }
        if (p.x.x>hi) {
            p.x.x=hi;
            p.v.x=std::min(0.0,p.v.x);
        }
        if (p.x.y<lo) {
            p.x.y=lo;
            p.v.y=std::max(0.0,p.v.y);
        }
        if (p.x.y>hi) {
            p.x.y=hi;
            p.v.y=std::min(0.0,p.v.y);
        }
    }
}


// Rendering
void render(int frame, int count) {
    constexpr int W=640, H=640;
    std::vector<unsigned char> img(W*H*3);

    // Background
    for (int y=0; y<H; ++y) {
        for (int x=0; x<W; ++x) {
            int k=3*(x+W*y);
            img[k]=14;
            img[k+1]=20;
            img[k+2]=34;
        }
    }

    // Draw particles
    constexpr int R=3;

    for (const Particle& p : particles) {
        int cx=int(p.x.x*(W-1));
        int cy=int((1-p.x.y)*(H-1));

        for (int dy=-R; dy<=R; ++dy) {
            for (int dx=-R; dx<=R; ++dx) {
                if (dx*dx+dy*dy>R*R)
                    continue;

                int x=cx+dx, y=cy+dy;

                if (x<0 || x>=W || y<0 || y>=H)
                    continue;

                int k=3*(x+W*y);

                img[k]=std::max(img[k], (unsigned char)43);
                img[k+1]=std::max(img[k+1], (unsigned char)172);
                img[k+2]=std::max(img[k+2], (unsigned char)236);
            }
        }
    }

    std::ostringstream name;
    name << "frames/" << count << "/frame_"
         << std::setfill('0') << std::setw(4) << frame << ".ppm";

    std::ofstream out(name.str(), std::ios::binary);
    out << "P6\n" << W << " " << H << "\n255\n";
    out.write(reinterpret_cast<const char*>(img.data()),
              std::streamsize(img.size()));
}

int main(int argc, char** argv) {
    int frames = argc>1 ? std::max(1,std::atoi(argv[1])) : 180;
    int steps_per_frame = argc>2 ? std::max(1,std::atoi(argv[2])) : 45;

    std::vector<int> counts = {
        1000, 10000, 100000
    };

    std::ofstream csv("benchmark.csv");
    csv << "particles,frame,time_ms\n";

    for (int count : counts) {
        initialize(count);

        std::filesystem::create_directories(
            "frames/" + std::to_string(count)
        );

        std::cout << "Benchmarking " << count << " particles\n";

        for (int f = 0; f < frames; ++f) {
            // Time only the simulation
            auto start = std::chrono::steady_clock::now();

            for (int s = 0; s < steps_per_frame; ++s)
                step();

            auto end = std::chrono::steady_clock::now();

            double ms = std::chrono::duration<double, std::milli>(
                end - start
            ).count();

            csv << count << "," << f << "," << ms << "\n";

            // Render AFTER timing
            render(f, count);
        }
    }

    std::cout << "Done. Results saved to benchmark.csv\n";
}
