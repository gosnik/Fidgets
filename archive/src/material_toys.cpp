#include "material_toys.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace fidgets {
using namespace avbd;
namespace {
float3 bounded(float3 v, float limit) {
    float l = length(v);
    return l > limit ? v * (limit / l) : v;
}
float det(float3x3 m) { return dot(m[0], cross(m[1], m[2])); }
float volume(float3 a, float3 b, float3 c, float3 d) { return dot(b - a, cross(c - a, d - a)) / 6; }
int index3(int x, int y, int z, int n) { return (z * n + y) * n + x; }
} // namespace

void SandToy::reset() {
    grains.clear();
    held = false;
    tilt_x = tilt_y = 0;
    sieve = false;
    accumulator_ = 0;
    for (int z = 0; z < 5; ++z)
        for (int y = 0; y < 10; ++y)
            for (int x = 0; x < 13; ++x) {
                float r = .057f + .009f * ((x * 17 + y * 7 + z * 3) % 4);
                const float jitter = .018f * std::sin(float(x * 71 + y * 131 + z * 257));
                grains.push_back(
                    {{(x - 6) * .17f + jitter, (y - 4.5f) * .17f - jitter, .22f + z * .17f + jitter},
                     {},
                     {},
                     r,
                     z % 6});
            }
}
void SandToy::pour(float3 p) {
    if (grains.size() >= capacity)
        return;
    int i = int(grains.size());
    p.x = std::clamp(p.x, -1.8f, 1.8f);
    p.y = std::clamp(p.y, -1.4f, 1.4f);
    p.z = std::clamp(p.z, 1.0f, 3.5f);
    p.x += (i % 3 - 1) * .16f;
    p.y += ((i / 3) % 3 - 1) * .16f;
    grains.push_back({p, {0, 0, -.2f}, {}, .057f + .009f * (i % 4), color});
}
void SandToy::step() {
    constexpr int n = 32;
    constexpr float cell = .18f;
    heads_.assign(n * n * n, -1);
    next_.resize(grains.size());
    const auto coords = [](float3 p) {
        return std::array<int, 3>{std::clamp(int((p.x + 2.8f) / cell), 0, n - 1),
                                  std::clamp(int((p.y + 2.8f) / cell), 0, n - 1),
                                  std::clamp(int(p.z / cell), 0, n - 1)};
    };
    for (int i = 0; i < int(grains.size()); ++i) {
        auto c = coords(grains[i].position);
        int k = index3(c[0], c[1], c[2], n);
        next_[i] = heads_[k];
        heads_[k] = i;
    }
    std::vector<float3> forces(grains.size(), float3{tilt_y * 4, -tilt_x * 4, -4}), torques(grains.size());
    const auto contact = [&](int i, int j, float3 normal, float overlap) {
        auto &a = grains[i];
        float3 rel = a.velocity + cross(a.spin, -normal * a.radius);
        if (j >= 0)
            rel -= grains[j].velocity + cross(grains[j].spin, normal * grains[j].radius);
        float vn = dot(rel, normal);
        float fn = std::max(0.0f, overlap * 3500 - vn * 28);
        float3 tangent = rel - normal * vn;
        float3 friction = bounded(tangent * (-18), fn * .65f);
        float3 f = normal * fn + friction;
        forces[i] += f;
        torques[i] += cross(-normal * a.radius, friction) / (.4f * a.radius * a.radius);
        if (j >= 0) {
            forces[j] -= f;
            torques[j] +=
                cross(normal * grains[j].radius, -friction) / (.4f * grains[j].radius * grains[j].radius);
        }
    };
    for (int i = 0; i < int(grains.size()); ++i) {
        const auto &a = grains[i];
        auto c = coords(a.position);
        for (int z = std::max(0, c[2] - 1); z <= std::min(n - 1, c[2] + 1); ++z)
            for (int y = std::max(0, c[1] - 1); y <= std::min(n - 1, c[1] + 1); ++y)
                for (int x = std::max(0, c[0] - 1); x <= std::min(n - 1, c[0] + 1); ++x)
                    for (int j = heads_[index3(x, y, z, n)]; j >= 0; j = next_[j])
                        if (j > i) {
                            float3 delta = a.position - grains[j].position;
                            float d = length(delta), r = a.radius + grains[j].radius;
                            if (d < r)
                                contact(i, j, d > 1e-6f ? delta / d : float3{1, 0, 0}, r - d);
                        }
        if (a.position.z - a.radius < .12f)
            contact(i, -1, {0, 0, 1}, .12f - a.position.z + a.radius);
        for (int axis = 0; axis < 2; ++axis) {
            float bound = axis == 0 ? 2.0f : 1.6f;
            float overlap = std::abs(a.position[axis]) + a.radius - bound;
            if (overlap > 0) {
                float3 normal{};
                normal[axis] = a.position[axis] > 0 ? -1.0f : 1.0f;
                contact(i, -1, normal, overlap);
            }
        }
        // A real sieve made of crossing round bars: smaller grains can fall
        // through .15-wide openings; the largest grains are retained.
        if (sieve)
            for (int axis = 0; axis < 2; ++axis) {
                const float bar = std::round(a.position[axis] / .2f) * .2f;
                float3 delta{};
                delta[axis] = a.position[axis] - bar;
                delta.z = a.position.z - 1.4f;
                float d = length(delta), r = a.radius + .025f;
                if (d < r)
                    contact(i, -1, d > 1e-6f ? delta / d : float3{0, 0, 1}, r - d);
            }
        if (held && tool != 2) {
            float3 delta = a.position - target;
            float d = length(delta);
            if (d < .4f) {
                float3 force = tool == 1 ? float3{delta.x, delta.y, 1} * 22
                                         : bounded(target - previous_target, .03f) * 1300;
                forces[i] += force * (1 - d / .4f);
            }
        }
    }
    for (int i = 0; i < int(grains.size()); ++i) {
        auto &p = grains[i];
        p.velocity = bounded(p.velocity + forces[i] * dt, 8);
        p.spin = bounded((p.spin + torques[i] * dt) * .999f, 150);
        p.position += p.velocity * dt;
    }
}
void SandToy::advance(double elapsed, bool paused) {
    if (paused || !std::isfinite(elapsed) || elapsed <= 0)
        return;
    accumulator_ += std::min(elapsed, .05);
    if (held && tool == 2)
        pour({target.x, target.y, 2.8f});
    while (accumulator_ + 1e-12 >= dt) {
        step();
        accumulator_ -= dt;
    }
}

void SlimeToy::reset() {
    particles.clear();
    grid_.resize(resolution * resolution * resolution);
    accumulator_ = 0;
    held = false;
    for (int z = 0; z < 9; ++z)
        for (int y = 0; y < 15; ++y)
            for (int x = 0; x < 15; ++x) {
                float3 p{(x - 7) * .12f, (y - 7) * .12f, .4f + z * .12f};
                if ((p.x * p.x + p.y * p.y) / .85f + (p.z - .82f) * (p.z - .82f) / .5f < 1)
                    particles.push_back({p});
            }
}
bool SlimeToy::begin_grab(float3 origin, float3 direction) {
    float best = INFINITY;
    int picked = -1;
    for (int i = 0; i < int(particles.size()); ++i) {
        float3 d = particles[i].position - origin;
        float t = dot(d, direction);
        if (t > 0 && t < best && length(d - direction * t) < .2f) {
            best = t;
            picked = i;
        }
    }
    held = picked >= 0;
    if (!held)
        return false;
    target = previous_target = plane_point_ = particles[picked].position;
    plane_normal_ = direction;
    for (auto &p : particles) {
        p.grip_offset = p.position - target;
        p.grip_weight = std::max(0.0f, 1 - length(p.grip_offset) / .5f);
    }
    return true;
}
void SlimeToy::move_grab(float3 origin, float3 direction) {
    float denominator = dot(direction, plane_normal_);
    if (!held || std::abs(denominator) < 1e-6f)
        return;
    float t = dot(plane_point_ - origin, plane_normal_) / denominator;
    if (t < 0)
        return;
    previous_target = target;
    target = origin + direction * t;
    target.x = std::clamp(target.x, -1.8f, 1.8f);
    target.y = std::clamp(target.y, -1.8f, 1.8f);
    target.z = std::clamp(target.z, .25f, 3.3f);
}
void SlimeToy::step() {
    constexpr int n = resolution;
    constexpr float inv = 1 / dx;
    const float3 offset{2.6f, 2.6f, .4f};
    const float3x3 identity = diagonal(1, 1, 1);
    std::fill(grid_.begin(), grid_.end(), Cell{});
    const auto stencil = [&](const MpmParticle &p, auto visit) {
        float3 xp = (p.position + offset) * inv;
        int base[3] = {int(std::floor(xp.x - .5f)), int(std::floor(xp.y - .5f)), int(std::floor(xp.z - .5f))};
        float w[3][3];
        for (int d = 0; d < 3; ++d) {
            float f = xp[d] - base[d];
            w[d][0] = .5f * (1.5f - f) * (1.5f - f);
            w[d][1] = .75f - (f - 1) * (f - 1);
            w[d][2] = .5f * (f - .5f) * (f - .5f);
        }
        for (int z = 0; z < 3; ++z)
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x) {
                    int ix = base[0] + x, iy = base[1] + y, iz = base[2] + z;
                    if (ix < 0 || iy < 0 || iz < 0 || ix >= n || iy >= n || iz >= n)
                        continue;
                    float3 delta = float3{float(ix), float(iy), float(iz)} * dx - offset - p.position;
                    visit(grid_[index3(ix, iy, iz, n)], w[0][x] * w[1][y] * w[2][z], delta);
                }
    };
    for (auto &p : particles) {
        if (held && tool == 0)
            p.velocity += (bounded(target + p.grip_offset - p.position, 1) * 120 - p.velocity * 8) *
                          (dt * p.grip_weight);
        float3x3 stress = (p.strain - identity) * 8 + identity * (45 * std::log(p.volume));
        // APIC affine momentum plus stress divergence (particle mass = 1).
        float3x3 affine = p.affine - stress * (dt * 4 * inv * inv);
        stencil(p, [&](Cell &c, float w, float3 d) {
            c.mass += w;
            c.velocity += (p.velocity + affine * d) * w;
        });
    }
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                auto &c = grid_[index3(x, y, z, n)];
                if (c.mass < 1e-8f)
                    continue;
                c.velocity = c.velocity / c.mass + float3{0, 0, -4} * dt;
                float3 pos = float3{float(x), float(y), float(z)} * dx - offset;
                if (held && tool != 0) {
                    float3 delta = pos - target;
                    float dist = length(delta);
                    if (dist < .65f) {
                        float3 desired = bounded((target - previous_target) / dt, 5);
                        if (tool == 1)
                            desired = {0, 0, -2};
                        if (tool == 2)
                            desired = {-delta.y * 8, delta.x * 8, .2f};
                        c.velocity += (desired - c.velocity) * (.18f * (1 - dist / .65f));
                    }
                }
                if (x < 4)
                    c.velocity.x = std::max(0.0f, c.velocity.x);
                if (x > n - 5)
                    c.velocity.x = std::min(0.0f, c.velocity.x);
                if (y < 4)
                    c.velocity.y = std::max(0.0f, c.velocity.y);
                if (y > n - 5)
                    c.velocity.y = std::min(0.0f, c.velocity.y);
                if (z < 4 && c.velocity.z < 0) {
                    c.velocity.z = 0;
                    c.velocity.x *= .98f;
                    c.velocity.y *= .98f;
                }
                if (z > n - 4)
                    c.velocity.z = std::min(0.0f, c.velocity.z);
                c.velocity = bounded(c.velocity, 8);
            }
    for (auto &p : particles) {
        p.velocity = {};
        p.affine = {};
        stencil(p, [&](Cell &c, float w, float3 d) {
            p.velocity += c.velocity * w;
            p.affine += outer(c.velocity, d) * (w * 4 * inv * inv);
        });
        float3x3 a = identity + p.affine * dt;
        p.volume = std::clamp(p.volume * det(a), .4f, 2.0f);
        p.strain = a * p.strain * transpose(a);
        // Maxwell relaxation retains short-time elasticity, then allows flow.
        float3x3 relaxed = identity * std::pow(p.volume, 2.0f / 3);
        p.strain = p.strain * (1 - dt * .65f) + relaxed * (dt * .65f);
        p.position += p.velocity * dt;
        p.position.x = std::clamp(p.position.x, -1.94f, 1.94f);
        p.position.y = std::clamp(p.position.y, -1.94f, 1.94f);
        p.position.z = std::clamp(p.position.z, .22f, 4.0f);
    }
    previous_target = target;
}
void SlimeToy::advance(double elapsed, bool paused) {
    if (paused || !std::isfinite(elapsed) || elapsed <= 0)
        return;
    accumulator_ += std::min(elapsed, .05);
    while (accumulator_ + 1e-12 >= dt) {
        step();
        accumulator_ -= dt;
    }
}

std::vector<SurfaceVertex> SlimeToy::surface() const {
    // Smooth implicit skin reconstructed from material points. Particle state
    // stays in MPM; the tetrahedra here are only a rendering tessellation.
    constexpr int n = 31;
    constexpr float h = .15f;
    std::vector<float> field(n * n * n);
    const float3 origin{-2.25f, -2.25f, 0};
    for (const auto &p : particles) {
        float3 q = (p.position - origin) / h;
        for (int z = std::max(0, int(q.z) - 2); z <= std::min(n - 1, int(q.z) + 2); ++z)
            for (int y = std::max(0, int(q.y) - 2); y <= std::min(n - 1, int(q.y) + 2); ++y)
                for (int x = std::max(0, int(q.x) - 2); x <= std::min(n - 1, int(q.x) + 2); ++x) {
                    float3 d = float3{float(x), float(y), float(z)} - q;
                    float v = std::max(0.0f, 1 - dot(d, d) / 4);
                    field[index3(x, y, z, n)] += v * v * v;
                }
    }
    const int corners[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
                               {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
    const int tets[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
                            {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
    const int edges[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    std::vector<SurfaceVertex> result;
    for (int z = 0; z < n - 1; ++z)
        for (int y = 0; y < n - 1; ++y)
            for (int x = 0; x < n - 1; ++x) {
                float values[8];
                float3 positions[8], normals[8];
                bool inside = false, outside = false;
                for (int c = 0; c < 8; ++c) {
                    int ix = x + corners[c][0], iy = y + corners[c][1], iz = z + corners[c][2];
                    values[c] = field[index3(ix, iy, iz, n)] - 1.3f;
                    inside |= values[c] >= 0;
                    outside |= values[c] < 0;
                    positions[c] = origin + float3{float(ix), float(iy), float(iz)} * h;
                    auto value = [&](int a, int b, int d) {
                        return field[index3(std::clamp(a, 0, n - 1), std::clamp(b, 0, n - 1),
                                            std::clamp(d, 0, n - 1), n)];
                    };
                    normals[c] = {value(ix - 1, iy, iz) - value(ix + 1, iy, iz),
                                  value(ix, iy - 1, iz) - value(ix, iy + 1, iz),
                                  value(ix, iy, iz - 1) - value(ix, iy, iz + 1)};
                }
                if (!inside || !outside)
                    continue;
                for (auto &tet : tets) {
                    SurfaceVertex points[4];
                    int count = 0;
                    for (auto &e : edges) {
                        int a = tet[e[0]], b = tet[e[1]];
                        if ((values[a] >= 0) == (values[b] >= 0))
                            continue;
                        float t = values[a] / (values[a] - values[b]);
                        float3 p = positions[a] + (positions[b] - positions[a]) * t,
                               normal = normals[a] + (normals[b] - normals[a]) * t;
                        points[count++] = {p, lengthSq(normal) > 1e-12f ? normalize(normal) : float3{0, 0, 1},
                                           p.x + p.z * .67f, p.y + p.z * .43f};
                    }
                    if (count < 3)
                        continue;
                    if (count == 4) {
                        float3 center{};
                        for (auto &p : points) {
                            center += p.position * .25f;
                        }
                        float3 normal = cross(points[1].position - points[0].position,
                                              points[2].position - points[0].position);
                        if (lengthSq(normal) < 1e-14f || lengthSq(points[0].position - center) < 1e-14f)
                            continue;
                        normal = normalize(normal);
                        float3 u = normalize(points[0].position - center), v = cross(normal, u);
                        std::sort(points, points + 4, [&](const SurfaceVertex &a, const SurfaceVertex &b) {
                            auto da = a.position - center, db = b.position - center;
                            return std::atan2(dot(da, v), dot(da, u)) < std::atan2(dot(db, v), dot(db, u));
                        });
                    }
                    for (int i = 1; i < count - 1; ++i) {
                        auto a = points[0], b = points[i], c = points[i + 1];
                        if (dot(cross(b.position - a.position, c.position - a.position),
                                a.normal + b.normal + c.normal) < 0)
                            std::swap(b, c);
                        result.insert(result.end(), {a, b, c});
                    }
                }
            }
    return result;
}

void ElasticToy::reset(bool with_press) {
    press = with_press;
    held = false;
    grabbed = -1;
    platen = 1.7f;
    accumulator_ = 0;
    nodes.clear();
    edges.clear();
    tets.clear();
    faces.clear();
    if (lattice_shape < LatticeShape::cube || lattice_shape >= LatticeShape::count)
        throw std::invalid_argument("Unknown elastic lattice shape");
    const int pattern[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
                               {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
    const bool arch = !press && lattice_shape == LatticeShape::arch;
    const bool ring = !press && lattice_shape == LatticeShape::ring;
    const bool curved = arch || ring;
    const bool tower = !press && lattice_shape == LatticeShape::tower;
    const bool mat = !press && lattice_shape == LatticeShape::mat;
    const bool twist = !press && lattice_shape == LatticeShape::twist;
    const bool pyramid = !press && lattice_shape == LatticeShape::pyramid;
    const bool hourglass = !press && lattice_shape == LatticeShape::hourglass;
    const bool dome = !press && lattice_shape == LatticeShape::dome;
    const bool helix = !press && lattice_shape == LatticeShape::helix;
    const int nx = press ? 4 : helix ? 13 : ring ? 12 : arch ? 9 : mat || dome ? 5 : 3;
    const int ny = press ? 4 : curved || helix ? 2 : dome ? 5 : 3;
    const int nz = press ? 4 : curved || mat || dome || helix ? 2 : tower || pyramid || hourglass ? 5 : 3;
    const auto index = [=](int x, int y, int z) { return (x % nx) + nx * (y + ny * z); };
    for (int block = 0; block < (press ? 2 : 1); ++block) {
        int offset = int(nodes.size());
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x) {
                    const float spacing = press ? .3f : tower ? .5f : mat ? .55f : .75f;
                    float3 p{(x - (nx - 1) * .5f) * spacing + (press ? (block - .5f) * 1.3f : 0),
                             (y - (ny - 1) * .5f) * spacing,
                             .22f + z * (tower ? .55f
                                         : mat ? .45f
                                               : spacing)};
                    bool pinned = !press && z == 0;
                    if (mat)
                        pinned = z == 0 && (x == 0 || x == nx - 1);
                    if (twist) {
                        const float angle = z * .5f;
                        p = {p.x * std::cos(angle) - p.y * std::sin(angle),
                             p.x * std::sin(angle) + p.y * std::cos(angle), p.z};
                    }
                    if (pyramid || hourglass) {
                        const float height = float(z) / (nz - 1);
                        // Keep a small flat cap so the tip has finite tetrahedral volume.
                        const float width = pyramid ? 1.0f - .75f * height
                                                    : .4f + .6f * std::abs(2 * height - 1);
                        p = {(x - 1) * .85f * width, (y - 1) * .85f * width, .22f + 2 * height};
                    }
                    if (dome) {
                        const float u = (x - 2) * .5f, v = (y - 2) * .5f;
                        p = {1.15f * u, 1.15f * v, .22f + .3f * z + 1.05f * (1 - u * u) * (1 - v * v)};
                        pinned = z == 0 && (x == 0 || x == nx - 1 || y == 0 || y == ny - 1);
                    }
                    if (helix) {
                        const float angle = x * (6.28318530718f / (nx - 1));
                        const float radius = .8f + .32f * y;
                        p = {radius * std::cos(angle), radius * std::sin(angle), .22f + .18f * x + .32f * z};
                        pinned = x == 0;
                    }
                    if (curved) {
                        const float angle = x * (ring ? 6.28318530718f / nx : 3.14159265359f / (nx - 1));
                        const float radius = .8f + .4f * z;
                        p = {radius * std::cos(angle), (y - .5f) * .55f,
                             (ring ? 1.42f : .22f) + radius * std::sin(angle)};
                        pinned = ring ? (x == 9 && z == 1) : (x == 0 || x == nx - 1);
                    }
                    nodes.push_back({p, p, {}, pinned ? 0.0f : 1.0f});
                }
        for (int z = 0; z < nz - 1; ++z)
            for (int y = 0; y < ny - 1; ++y)
                for (int x = 0; x < (ring ? nx : nx - 1); ++x) {
                    int c[8];
                    for (int k = 0; k < 8; ++k)
                        c[k] = offset + index(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1));
                    for (auto &pattern_tet : pattern) {
                        std::array<int, 4> t{c[pattern_tet[0]], c[pattern_tet[1]], c[pattern_tet[2]],
                                             c[pattern_tet[3]]};
                        tets.push_back({t, volume(nodes[t[0]].position, nodes[t[1]].position,
                                                  nodes[t[2]].position, nodes[t[3]].position)});
                    }
                }
    }
    std::set<std::pair<int, int>> unique;
    std::map<std::array<int, 3>, std::pair<int, std::array<int, 3>>> boundary;
    for (auto &t : tets) {
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b)
                unique.insert(std::minmax(t.nodes[a], t.nodes[b]));
        for (int opposite = 0; opposite < 4; ++opposite) {
            std::array<int, 3> face;
            int k = 0;
            for (int i = 0; i < 4; ++i)
                if (i != opposite)
                    face[k++] = t.nodes[i];
            float3 a = nodes[face[0]].position, b = nodes[face[1]].position, c = nodes[face[2]].position;
            if (dot(cross(b - a, c - a), nodes[t.nodes[opposite]].position - a) > 0)
                std::swap(face[1], face[2]);
            auto key = face;
            std::sort(key.begin(), key.end());
            auto &entry = boundary[key];
            ++entry.first;
            entry.second = face;
        }
    }
    for (auto [a, b] : unique)
        edges.push_back({a, b, length(nodes[a].position - nodes[b].position)});
    for (auto &entry : boundary)
        if (entry.second.first == 1)
            faces.push_back(entry.second.second);
}
bool ElasticToy::begin_grab(float3 origin, float3 direction) {
    grabbed = -1;
    float best = INFINITY;
    for (int i = 0; i < int(nodes.size()); ++i)
        if (nodes[i].inverse_mass > 0) {
            float t = dot(nodes[i].position - origin, direction);
            if (t < 0)
                continue;
            float d = length(nodes[i].position - origin - direction * t);
            if (d < (press ? .3f : .22f) && t < best) {
                best = t;
                grabbed = i;
            }
        }
    held = grabbed >= 0;
    if (held) {
        target = plane_point_ = nodes[grabbed].position;
        plane_normal_ = direction;
    }
    return held;
}
void ElasticToy::move_grab(float3 origin, float3 direction) {
    float d = dot(direction, plane_normal_);
    if (!held || std::abs(d) < 1e-6f)
        return;
    float t = dot(plane_point_ - origin, plane_normal_) / d;
    if (t > 0)
        target = origin + direction * t;
    target.x = std::clamp(target.x, -3.0f, 3.0f);
    target.y = std::clamp(target.y, -2.0f, 2.0f);
    target.z = std::clamp(target.z, .15f, 4.0f);
}
void ElasticToy::step() {
    for (auto &p : nodes) {
        p.previous = p.position;
        if (p.inverse_mass > 0) {
            p.velocity.z -= 4 * dt;
            p.position += p.velocity * dt;
        }
    }
    for (auto &e : edges)
        e.lambda = 0;
    for (auto &t : tets)
        t.lambda = 0;
    for (int iteration = 0; iteration < 12; ++iteration) {
        for (auto &e : edges) {
            auto &a = nodes[e.a];
            auto &b = nodes[e.b];
            float3 delta = b.position - a.position;
            float l = length(delta);
            if (l < 1e-7f)
                continue;
            float alpha = (press ? .0008f : .0003f) / (dt * dt);
            float dl = (-(l - e.rest) - alpha * e.lambda) / (a.inverse_mass + b.inverse_mass + alpha);
            e.lambda += dl;
            a.position -= delta * (a.inverse_mass * dl / l);
            b.position += delta * (b.inverse_mass * dl / l);
        }
        for (auto &t : tets) {
            auto a = nodes[t.nodes[0]].position, b = nodes[t.nodes[1]].position,
                 c = nodes[t.nodes[2]].position, d = nodes[t.nodes[3]].position;
            float3 g[4];
            g[1] = cross(c - a, d - a) / 6;
            g[2] = cross(d - a, b - a) / 6;
            g[3] = cross(b - a, c - a) / 6;
            g[0] = -g[1] - g[2] - g[3];
            float alpha = .0000001f / (dt * dt), denom = alpha;
            for (int i = 0; i < 4; ++i)
                denom += nodes[t.nodes[i]].inverse_mass * lengthSq(g[i]);
            float dl = (-(volume(a, b, c, d) - t.rest) - alpha * t.lambda) / denom;
            t.lambda += dl;
            for (int i = 0; i < 4; ++i)
                nodes[t.nodes[i]].position += g[i] * (nodes[t.nodes[i]].inverse_mass * dl);
        }
        if (held && grabbed >= 0)
            nodes[grabbed].position += (target - nodes[grabbed].position) * .18f;
        for (auto &p : nodes)
            if (p.inverse_mass > 0) {
                p.position.z = std::max(.18f, p.position.z);
                if (press && std::abs(p.position.x) < 1.85f && std::abs(p.position.y) < 1.1f)
                    p.position.z = std::min(platen, p.position.z);
            }
    }
    for (auto &p : nodes) {
        p.velocity = (p.position - p.previous) * (std::exp(-dt * (press ? 2.2f : .8f)) / dt);
        if (p.position.z <= .181f) {
            p.velocity.x *= .85f;
            p.velocity.y *= .85f;
        }
    }
}
void ElasticToy::advance(double elapsed, bool paused) {
    if (paused || !std::isfinite(elapsed) || elapsed <= 0)
        return;
    accumulator_ += std::min(elapsed, .05);
    while (accumulator_ + 1e-12 >= dt) {
        step();
        accumulator_ -= dt;
    }
}
std::vector<SurfaceVertex> ElasticToy::surface() const {
    std::vector<float3> normals(nodes.size());
    for (auto &f : faces) {
        float3 n =
            cross(nodes[f[1]].position - nodes[f[0]].position, nodes[f[2]].position - nodes[f[0]].position);
        for (int i : f)
            normals[i] += n;
    }
    std::vector<SurfaceVertex> result;
    result.reserve(faces.size() * 3);
    for (auto &f : faces)
        for (int i : f) {
            auto p = nodes[i].position;
            auto n = normals[i];
            result.push_back({p, lengthSq(n) > 1e-12f ? normalize(n) : float3{0, 0, 1}, p.x, p.z});
        }
    return result;
}
} // namespace fidgets
