// Picks and drags in the archived coupled CPU world.
// tests/cpu_pointer.rs builds the same scenes.
#include "physics_engine/pointer.hpp"
#include <cmath>
#include <cstdio>

using namespace fidgets;
using namespace fidgets::physics;
using avbd::float3;
using avbd::quat;

static void print(float3 v) { std::printf(" %.9g %.9g %.9g", v.x, v.y, v.z); }

static void solid(PhysicsWorld &w, Shape shape, Motion motion, float3 size, float3 position,
                  quat rotation = {0, 0, 0, 1}) {
    BodyDesc d;
    d.shape = shape; d.motion = motion; d.size = size; d.position = position; d.rotation = rotation;
    d.density = 40;
    w.create_body(d);
}

static void objects(PhysicsWorld &w) {
    solid(w, Shape::box, Motion::fixed, {8, 8, 1}, {0, 0, -.5f});
    solid(w, Shape::box, Motion::dynamic, {.6f, .4f, .4f}, {-1, 0, .5f}, avbd::normalize(quat{.1f, .2f, .3f, .9f}));
    solid(w, Shape::sphere, Motion::dynamic, {.5f, .5f, .5f}, {0, 1, .6f});
    DeformableDesc mat;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
            mat.nodes.push_back({{.8f + x * .3f, y * .3f - .4f, .9f}, {}, x == 0 ? 0.f : .5f});
    for (unsigned y = 0; y < 4; ++y)
        for (unsigned x = 0; x < 4; ++x) {
            const unsigned i = 4 * y + x;
            if (x < 3) mat.edges.push_back({i, i + 1u});
            if (y < 3) mat.edges.push_back({i, i + 4});
            if (x < 3 && y < 3) {
                mat.edges.push_back({i, i + 5});
                mat.surface.push_back({i, i + 1, i + 5});
                mat.surface.push_back({i, i + 5, i + 4});
            }
        }
    w.create_deformable(mat);
    for (int i = 0; i < 4; ++i) {
        GrainDesc d;
        d.position = {-.4f + .2f * i, -1.2f, .3f}; d.radius = .07f;
        d.material = {4000, 2000, 5, 3, .5f};
        w.create_grain(d);
    }
}

static void material(PhysicsWorld &w) {
    solid(w, Shape::box, Motion::fixed, {3, 3, .4f}, {0, 0, -.2f});
    std::vector<MpmPoint> points;
    for (int z = 0; z < 5; ++z)
        for (int y = 0; y < 6; ++y)
            for (int x = 0; x < 6; ++x) {
                MpmPoint p;
                p.position = {x * .08f - .2f, y * .08f - .2f, .05f + z * .08f};
                p.mass = .5f; p.rest_volume = .000512f;
                p.material.shear_modulus = 400; p.material.lame_lambda = 2000;
                points.push_back(p);
            }
    w.create_mpm({{-1, -1, -.6f}, {16, 16, 16}, .16f}, points);
}

static void state(const PhysicsWorld &w) {
    for (auto id : w.bodies()) { print(w.state(id).position); print(w.state(id).velocity); }
    for (auto id : w.grains()) { print(w.state(id).position); print(w.state(id).velocity); }
    for (auto id : w.deformables())
        for (const auto &n : w.deformable(id).nodes()) print(n.position);
    for (auto id : w.mpm_domains())
        for (const auto &p : w.mpm(id).points()) print(p.position);
}

template <class T> static int place(const std::vector<T> &ids, T id) {
    for (std::size_t i = 0; i < ids.size(); ++i) if (ids[i] == id) return int(i);
    return -1;
}

static void picks(void (*build)(PhysicsWorld &)) {
    PhysicsWorld w{WorldConfig{}};
    build(w);
    for (int i = 0; i < 24; ++i)
        for (int j = 0; j < 16; ++j) {
            const float3 through{-1.5f + .14f * i, -1.6f + .2f * j, .4f};
            const auto hit = pick_world(w, {{.3f, -4, 5}, through - float3{.3f, -4, 5}});
            int index = -1;
            switch (hit.kind) {
            case PointerHit::rigid: case PointerHit::fixed_rigid: index = place(w.bodies(), hit.body); break;
            case PointerHit::grain: index = place(w.grains(), hit.grain_id); break;
            case PointerHit::surface: index = int(hit.face_index); break;
            case PointerHit::miss: break;
            default: index = int(hit.node_index);
            }
            std::printf("pick %d %d", int(hit.kind), index);
            if (hit.kind != PointerHit::miss) {
                print(hit.point); print(hit.local); std::printf(" %.9g", hit.distance);
            }
            std::printf("\n");
        }
}

static void drag(const char *name, void (*build)(PhysicsWorld &), int rate, float3 at) {
    WorldConfig config;
    config.timestep = 1.0 / rate;
    PhysicsWorld w(config);
    build(w);
    WorldPointer pointer;
    const float3 eye{0, -4, 5};
    pointer.begin(w, {eye, at - eye});
    std::printf("drag %s %d %d\n", name, rate, int(pointer.selection().kind));
    for (int i = 0; i < 160; ++i) {
        if (i == 5) pointer.move({eye, at + float3{.2f, .1f, .5f} - eye});
        if (i == 120) pointer.release();
        pointer.advance(1.f / rate);
        w.step();
        if (i % 40 == 39) { std::printf("state %d", i + 1); state(w); std::printf("\n"); }
    }
}

int main() {
    picks(objects);
    picks(material);
    drag("body", objects, 480, {-1.1f, 0, .6f});
    drag("node", objects, 480, {1.7f, .2f, .9f});
    drag("grain", objects, 480, {-.2f, -1.2f, .3f});
    drag("material", material, 240, {0, 0, .35f});
}
