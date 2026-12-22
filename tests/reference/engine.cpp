// Runs scenes in the archived coupled CPU world and prints their states.
// tests/cpu_world.rs builds the same scenes.
#include "physics_engine/world.hpp"
#include <cmath>
#include <cstdio>
#include <functional>

using namespace fidgets;
using namespace fidgets::physics;
using avbd::float3;
using avbd::quat;

static void print(float3 v) { std::printf(" %.9g %.9g %.9g", v.x, v.y, v.z); }
static void print(quat q) { std::printf(" %.9g %.9g %.9g %.9g", q.x, q.y, q.z, q.w); }

static void state(const PhysicsWorld &w) {
    std::printf("state %zu", std::size_t(w.step_count()));
    for (auto id : w.bodies()) {
        const auto s = w.state(id);
        print(s.position); print(s.velocity); print(s.angular_velocity); print(s.rotation);
    }
    for (auto id : w.grains()) {
        const auto s = w.state(id);
        print(s.position); print(s.velocity); print(s.angular_velocity); print(s.rotation);
    }
    for (auto id : w.deformables())
        for (const auto &n : w.deformable(id).nodes()) { print(n.position); print(n.velocity); }
    for (auto id : w.mpm_domains())
        for (const auto &p : w.mpm(id).points()) {
            print(p.position); print(p.velocity); std::printf(" %.9g", p.volume_ratio);
        }
    std::printf("\ncounts %u %u %zu %zu %zu %zu %zu %zu\n", w.last_step_report().committed_substeps,
                w.last_step_report().attempts, w.granular_statistics().contacts,
                w.granular_statistics().retained_histories, w.surface_contact_count(),
                w.warmstarted_surface_contacts(), w.swept_surface_hits(), w.mpm_contacts().size());
}

static void scene(const char *name, int rate, int steps, int every,
                  const std::function<void(PhysicsWorld &)> &build) {
    WorldConfig config;
    config.timestep = 1.0 / rate;
    PhysicsWorld world(config);
    build(world);
    std::printf("scene %s %d\n", name, rate);
    for (int i = 0; i < steps; ++i) {
        try {
            world.step();
        } catch (const std::exception &error) {
            // A rejected step leaves the state as it was.
            std::printf("rejected %d %u %s\n", i, world.last_step_report().attempts, error.what());
            state(world);
            return;
        }
        if ((i + 1) % every == 0) state(world);
    }
}

static BodyId floor_box(PhysicsWorld &w, float friction = .6f) {
    BodyDesc d;
    d.motion = Motion::fixed; d.size = {8, 8, 1}; d.position = {0, 0, -.5f}; d.friction = friction;
    return w.create_body(d);
}
static BodyId body(PhysicsWorld &w, Shape shape, float3 size, float3 position, float density = 200,
                   float3 velocity = {}, float3 spin = {}, quat rotation = {0, 0, 0, 1}) {
    BodyDesc d;
    d.shape = shape; d.size = size; d.position = position; d.density = density;
    d.velocity = velocity; d.angular_velocity = spin; d.rotation = rotation;
    return w.create_body(d);
}
static GrainId grain(PhysicsWorld &w, float3 position, float radius = .06f, float3 velocity = {},
                     float3 spin = {}) {
    GrainDesc d;
    d.position = position; d.radius = radius; d.velocity = velocity; d.angular_velocity = spin;
    d.material = {20000, 8000, 15, 8, .5f};
    return w.create_grain(d);
}
static void pile(PhysicsWorld &w, int nx, int ny, int nz, float3 base) {
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                grain(w, base + float3{x * .115f + z * .02f, y * .115f - z * .015f, z * .112f},
                      .05f + .005f * ((x + 2 * y + z) % 3));
}
static DeformableDesc mat(int n, float spacing, float3 base, bool pinned) {
    DeformableDesc d;
    d.collision = DeformableDesc::Collision::frictional_shapes;
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            const bool edge = x == 0 || y == 0 || x == n - 1 || y == n - 1;
            d.nodes.push_back({base + float3{x * spacing, y * spacing, 0}, {}, pinned && edge ? 0.f : 2.f});
        }
    const auto at = [n](int x, int y) { return std::uint32_t(y * n + x); };
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            if (x + 1 < n) d.edges.push_back({at(x, y), at(x + 1, y)});
            if (y + 1 < n) d.edges.push_back({at(x, y), at(x, y + 1)});
            if (x + 1 < n && y + 1 < n) {
                d.edges.push_back({at(x, y), at(x + 1, y + 1)});
                d.surface.push_back({at(x, y), at(x + 1, y), at(x + 1, y + 1)});
                d.surface.push_back({at(x, y), at(x + 1, y + 1), at(x, y + 1)});
            }
        }
    return d;
}
static std::vector<MpmPoint> block(int nx, int ny, int nz, float3 base, float3 velocity = {}) {
    std::vector<MpmPoint> points;
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                MpmPoint p;
                p.position = base + float3{x * .1f, y * .1f, z * .1f};
                p.velocity = velocity;
                p.mass = 1;
                p.rest_volume = .001f;
                p.material.shear_modulus = 800;
                p.material.lame_lambda = 4500;
                points.push_back(p);
            }
    return points;
}

int main() {
    // Rigid bodies.
    scene("rigid_stack", 120, 60, 10, [](PhysicsWorld &w) {
        floor_box(w);
        for (int i = 0; i < 4; ++i)
            body(w, Shape::box, {.6f, .5f, .4f}, {.05f * i, -.03f * i, .21f + .41f * i}, 1);
        body(w, Shape::sphere, {.5f, .5f, .5f}, {-2, .1f, .26f}, 3, {4, 0, 0}, {0, 8, 0});
        body(w, Shape::box, {.3f, .3f, .9f}, {1.5f, 0, 1}, 2, {-1, 0, 0}, {2, 3, 1}, {.2f, .3f, .1f, .9f});
    });
    scene("rigid_joints", 120, 60, 10, [](PhysicsWorld &w) {
        const auto base = floor_box(w);
        const auto a = body(w, Shape::box, {.4f, .2f, .2f}, {0, 0, 2}, 2);
        const auto b = body(w, Shape::box, {.4f, .2f, .2f}, {.45f, 0, 2}, 2, {}, {0, 0, 1});
        const auto c = body(w, Shape::box, {.5f, .5f, .2f}, {2, 0, .8f}, 4, {.4f, 0, 0});
        const auto d = body(w, Shape::sphere, {.4f, .4f, .4f}, {-2, 0, 1}, 1);
        const auto e = body(w, Shape::sphere, {.4f, .4f, .4f}, {-2.7f, 0, 1}, 1, {}, {0, 0, 5});
        w.create_joint({{}, a, {-.2f, 0, 2}, {-.2f, 0, 0}});
        w.create_joint({a, b, {.225f, 0, 0}, {-.225f, 0, 0}, INFINITY, INFINITY});
        w.create_mounted_spring({base, c, {2, 0, .5f}, {0, 0, -.1f}, 60, .8f}, 20, .4f);
        w.create_gear(d, e, 1.5f);
        w.create_joint({{}, d, {-2, 0, 1}, {}});
        w.create_joint({{}, e, {-2.7f, 0, 1}, {}, 400, 0});
        w.create_spring({{}, b, {1, 1, 3}, {.2f, 0, 0}, 5, -1});
        // Zero stiffness only stops collisions.
        const auto f = body(w, Shape::box, {.4f, .4f, .4f}, {0, 2, .5f}, 1);
        const auto g = body(w, Shape::box, {.4f, .4f, .4f}, {.2f, 2, .6f}, 1);
        w.create_joint({f, g, {}, {}, 0, 0});
    });
    scene("commands", 120, 40, 10, [](PhysicsWorld &w) {
        floor_box(w);
        const auto a = body(w, Shape::box, {.4f, .4f, .4f}, {0, 0, .2f}, 2);
        BodyDesc d; d.motion = Motion::kinematic; d.size = {.4f, .4f, .4f}; d.position = {-1.2f, 0, .25f};
        const auto k = w.create_body(d);
        w.enqueue_kinematic_velocity({k, {2, 0, 0}, {0, 0, 1}, 3});
        w.enqueue({a, {.3f, .1f, .2f}, {.1f, .1f, .3f}, 5});
        w.enqueue({a, {0, .1f, 0}, {.2f, 0, 0}, 9, PointSpace::local});
        // Fast enough to need smaller substeps.
        body(w, Shape::box, {.3f, .2f, .1f}, {2, 0, 2}, 2, {}, {90, 30, 0});
    });
    // Grains.
    scene("grain_pair", 960, 200, 20, [](PhysicsWorld &w) {
        grain(w, {0, 0, 1}, .06f, {.5f, 0, 0}, {0, 0, 10});
        grain(w, {.145f, .03f, 1}, .08f, {-.3f, 0, 0}, {5, 0, -4});
    });
    scene("grain_shapes", 960, 600, 60, [](PhysicsWorld &w) {
        floor_box(w);
        body(w, Shape::box, {.5f, .5f, .3f}, {0, 0, .22f}, 300, {}, {}, {.1f, 0, 0, 1});
        body(w, Shape::sphere, {.4f, .4f, .4f}, {.8f, 0, .2f}, 300);
        grain(w, {.05f, 0, .45f}, .06f, {.2f, 0, 0});
        grain(w, {.26f, .1f, .45f});
        grain(w, {.82f, .03f, .5f});
        grain(w, {-.8f, 0, .06f}, .06f, {.8f, .2f, 0}, {0, -6, 0});
    });
    scene("grain_pile", 960, 400, 100, [](PhysicsWorld &w) {
        floor_box(w);
        pile(w, 4, 4, 4, {-.2f, -.2f, .058f});
        GrainDesc d; d.position = {0, 0, 1}; d.radius = .06f; d.filter.mask = 0;
        w.create_grain(d);
    });
    scene("grain_target", 120, 40, 10, [](PhysicsWorld &w) {
        GrainDesc d; d.position = {0, 0, 1};
        const auto a = w.create_grain(d);
        w.set_grain_targets({{a, {.1f, .05f, 1.1f}, {0, .03f, 0}, 60, 4}});
    });
    // Default grains are too soft for this impact, so the step is refused.
    scene("grain_refused", 120, 60, 60, [](PhysicsWorld &w) {
        floor_box(w);
        body(w, Shape::box, {.4f, .4f, .4f}, {1, 0, .3f}, 2, {1, 0, 0}, {0, 1, 0});
        GrainDesc d; d.position = {0, 0, .4f};
        w.create_grain(d);
    });
    // Material points.
    scene("mpm_fall", 120, 40, 20, [](PhysicsWorld &w) {
        floor_box(w);
        w.create_mpm({{-1.5f, -1.5f, -.6f}, {16, 16, 16}, .2f}, block(5, 5, 4, {-.2f, -.2f, .15f}, {.2f, 0, -.5f}));
    });
    scene("mpm_solids", 120, 40, 20, [](PhysicsWorld &w) {
        floor_box(w);
        body(w, Shape::box, {.5f, .5f, .3f}, {0, 0, .8f}, 400, {}, {0, 0, 1});
        GrainDesc d; d.position = {.5f, .1f, .8f}; d.radius = .2f;
        w.create_grain(d);
        const auto m = w.create_mpm({{-1.5f, -1.5f, -.6f}, {16, 16, 16}, .2f}, block(6, 5, 4, {-.2f, -.2f, .15f}));
        w.set_mpm_targets({{m, 0, {-.4f, -.4f, .3f}}, {m, 7, {-.3f, -.3f, .4f}, 20, 90}});
    });
    // Soft bodies with everything else.
    scene("soft_contacts", 120, 60, 10, [](PhysicsWorld &w) {
        const auto id = w.create_deformable(mat(6, .3f, {-.75f, -.75f, 1}, true));
        body(w, Shape::sphere, {.4f, .4f, .4f}, {.03f, .05f, 1.25f}, 30, {.3f, 0, -1}, {0, 2, 0});
        body(w, Shape::box, {.3f, .3f, .2f}, {-.4f, .3f, 1.12f}, 30, {}, {0, 0, 1}, {.1f, .05f, 0, 1});
        BodyDesc d; d.motion = Motion::kinematic; d.shape = Shape::sphere; d.size = {.3f, .3f, .3f};
        d.position = {.4f, -.4f, .7f}; d.velocity = {0, 0, .5f}; d.angular_velocity = {0, 3, 0};
        w.create_body(d);
        w.set_node_targets({{id, 14, {-.1f, .1f, 1.1f}, 40}});
    });
    scene("soft_sweep", 120, 20, 5, [](PhysicsWorld &w) {
        w.create_deformable(mat(6, .3f, {-.75f, -.75f, 1}, true));
        body(w, Shape::sphere, {.2f, .2f, .2f}, {.03f, .05f, 1.4f}, 100, {0, 0, -30});
    });
    scene("soft_attached", 120, 60, 10, [](PhysicsWorld &w) {
        floor_box(w);
        auto cloth = mat(4, .3f, {-.45f, -.45f, 1.5f}, false);
        cloth.collision = DeformableDesc::Collision::disabled;
        const auto id = w.create_deformable(cloth);
        const auto a = body(w, Shape::box, {.3f, .3f, .3f}, {-.45f, -.45f, 1.3f}, 20);
        BodyDesc d; d.motion = Motion::kinematic; d.size = {.2f, .2f, .2f}; d.position = {.45f, .45f, 1.6f};
        d.velocity = {.3f, 0, .2f};
        const auto k = w.create_body(d);
        w.attach(id, 0, a, {0, 0, .15f});
        w.attach(id, 15, k, {0, 0, -.1f});
    });
    scene("soft_grains", 960, 300, 50, [](PhysicsWorld &w) {
        auto cloth = mat(5, .2f, {-.4f, -.4f, .5f}, true);
        cloth.friction = .8f;
        w.create_deformable(cloth);
        pile(w, 3, 3, 2, {-.12f, -.11f, .57f});
    });
    // Everything a world without material can hold.
    scene("mixed", 960, 400, 100, [](PhysicsWorld &w) {
        floor_box(w);
        w.create_deformable(mat(5, .25f, {-.5f, -.5f, .6f}, true));
        body(w, Shape::sphere, {.3f, .3f, .3f}, {.1f, .1f, .8f}, 40);
        body(w, Shape::box, {.3f, .3f, .3f}, {1.2f, 0, .16f}, 200);
        pile(w, 2, 3, 2, {-.3f, -.2f, .67f});
        pile(w, 2, 2, 3, {1.13f, -.05f, .37f});
    });
}
