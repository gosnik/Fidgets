#pragma once
#include "maths.h"
#include <array>
#include <vector>

namespace fidgets {
using avbd::float3;
struct SurfaceVertex {
    float3 position, normal;
    float u = 0, v = 0;
};
struct Grain {
    float3 position{}, velocity{}, spin{};
    float radius = .065f;
    int color = 0;
};

// Dry DEM: cell-linked neighbours, compliant normal contacts, dissipative
// tangential Coulomb friction and sphere rotation. No fluid solver is involved.
class SandToy {
  public:
    static constexpr float dt = 1.0f / 720;
    static constexpr int capacity = 1400;
    std::vector<Grain> grains;
    float tilt_x = 0, tilt_y = 0;
    bool sieve = false, held = false;
    int tool = 0, color = 0; // rake, dig, pour
    float3 target{}, previous_target{};
    void reset();
    void pour(float3 position);
    void step();
    void advance(double elapsed, bool paused);

  private:
    double accumulator_ = 0;
    std::vector<int> heads_, next_;
};

struct MpmParticle {
    float3 position{}, velocity{};
    avbd::float3x3 affine{}, strain = avbd::diagonal(1, 1, 1);
    float volume = 1;
    float grip_weight = 0;
    float3 grip_offset{};
};
// Explicit quadratic B-spline APIC/MPM. A compressible neo-Hookean stress with
// deviatoric relaxation gives a viscoelastic flowing material, not a rigid blob.
class SlimeToy {
  public:
    static constexpr float dt = 1.0f / 480;
    static constexpr int resolution = 26;
    static constexpr float dx = .2f;
    std::vector<MpmParticle> particles;
    bool held = false;
    int tool = 0; // pull, poke, twist
    float3 target{}, previous_target{};
    void reset();
    bool begin_grab(float3 origin, float3 direction);
    void move_grab(float3 origin, float3 direction);
    void step();
    void advance(double elapsed, bool paused);
    std::vector<SurfaceVertex> surface() const;

  private:
    struct Cell {
        float3 velocity{};
        float mass = 0;
    };
    std::vector<Cell> grid_;
    float3 plane_point_{}, plane_normal_{};
    double accumulator_ = 0;
};

// Tetrahedral 3D XPBD with distance and signed-volume constraints. The same
// material supports the open lattice and the two blocks under the press.
class ElasticToy {
  public:
    enum class LatticeShape { cube, tower, mat, arch, ring, twist, pyramid, hourglass, dome, helix, count };
    static constexpr std::array<const char *, static_cast<size_t>(LatticeShape::count)> shape_names = {
        "Cube", "Tower", "Wide mat", "Arch", "Ring", "Twist", "Pyramid", "Hourglass", "Dome", "Helix"};
    LatticeShape lattice_shape = LatticeShape::cube;
    struct Node {
        float3 position, previous, velocity;
        float inverse_mass = 1;
    };
    struct Edge {
        int a, b;
        float rest, lambda = 0;
    };
    struct Tet {
        std::array<int, 4> nodes;
        float rest, lambda = 0;
    };
    static constexpr float dt = 1.0f / 120;
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<Tet> tets;
    std::vector<std::array<int, 3>> faces;
    bool press = false, held = false;
    float platen = 1.7f;
    float3 target{};
    int grabbed = -1;
    void reset(bool with_press);
    bool begin_grab(float3 origin, float3 direction);
    void move_grab(float3 origin, float3 direction);
    void step();
    void advance(double elapsed, bool paused);
    std::vector<SurfaceVertex> surface() const;

  private:
    float3 plane_point_{}, plane_normal_{};
    double accumulator_ = 0;
};
} // namespace fidgets
