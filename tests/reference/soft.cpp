// Prints states of the archived XPBD soft bodies and the AVBD cord.
#include "avbd_cord.hpp"
#include "material_toys.hpp"
#include "physics_engine/solvers/deformable.hpp"
#include <cstdio>

using namespace fidgets;
using avbd::float3;

static void print(float3 v) { std::printf(" %.9g %.9g %.9g", v.x, v.y, v.z); }

static void lattice(int shape) {
    ElasticToy toy;
    const bool press = shape == 10;
    if (!press) toy.lattice_shape = static_cast<ElasticToy::LatticeShape>(shape);
    toy.reset(press);
    std::printf("lattice %d %zu %zu %zu %zu\n", shape, toy.nodes.size(), toy.edges.size(),
                toy.tets.size(), toy.faces.size());
    const float3 direction = avbd::normalize(float3{0, 1, -.1f});
    for (int step = 0; step < 90; ++step) {
        const auto free = toy.nodes[toy.nodes.size() / 2 + 1].position;
        if (step == 20) toy.begin_grab(free - direction * 5, direction);
        if (step == 30) toy.move_grab(free + float3{.5f, 0, .4f} - direction * 5, direction);
        if (step == 60) toy.held = false;
        if (press) toy.platen = 1.7f - .01f * step;
        toy.step();
        if (step == 29 || step == 59 || step == 89) {
            std::printf("state %d", step + 1);
            for (auto &node : toy.nodes) print(node.position);
            std::printf("\n");
        }
    }
    std::printf("surface");
    auto surface = toy.surface();
    for (std::size_t i = 0; i < 6; ++i) { print(surface[i].position); print(surface[i].normal); }
    std::printf("\n");
}

static void domain() {
    physics::DeformableDesc d;
    d.nodes = {{{0, 0, 0}, {}, 0}, {{1, 0, 0}, {.5f, 0, 0}, .5f}, {{0, 1, 0}, {0, .1f, 0}, 1}, {{0, 0, 1}, {}, 2}};
    d.edges = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    d.tetrahedra = {{0, 1, 2, 3}};
    d.surface = {{1, 2, 3}};
    d.edge_compliances = {.001f, .0002f, 0, .0005f, .0003f, .01f};
    physics::DeformableDomain body(d);
    const std::vector<float3> forces{{1, 2, 3}, {0, .5f, 0}, {.2f, 0, 0}, {0, 0, 1}};
    for (int step = 0; step < 40; ++step) {
        std::vector<physics::NodeTarget> targets{{3, {.2f, .1f, 1.1f}, 200}};
        std::vector<physics::SurfaceTarget> contacts{
            {{1, 2, 3}, {.2f, .3f, .5f}, avbd::normalize(float3{1, 1, 1}), .5f, 1e4f, 0, {.3f, .3f, .3f}, 1e-3f}};
        body.predict(1.f / 120, -4, &forces);
        body.solve(1.f / 120, 12, targets, contacts);
        body.solve(1.f / 120, 5, targets, contacts);
        body.finish(1.f / 120, .15f);
        if (step == 0 || step == 39) {
            std::printf("domain %d", step + 1);
            for (auto &node : body.nodes()) { print(node.position); print(node.velocity); }
            print(targets[0].lambda);
            print(contacts[0].tangent_lambda);
            std::printf(" %.9g\n", contacts[0].lambda);
        }
    }
}

int main() {
    for (int shape = 0; shape <= 10; ++shape) lattice(shape);
    domain();
    AvbdCord cord;
    for (int step = 0; step < 240; ++step) {
        cord.held = step >= 60 && step < 150;
        cord.target = {.3f, .4f, 1.6f};
        cord.step();
        if ((step + 1) % 60 == 0) {
            std::printf("cord %d", step + 1);
            for (int i = 0; i < AvbdCord::count; ++i) {
                const auto p = cord.position(i);
                print({p.x, p.y, p.z});
            }
            std::printf("\n");
        }
    }
}
