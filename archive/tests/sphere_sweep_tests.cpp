#include "physics_engine/collision/sphere_sweep.hpp"
#include "physics_engine/world.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool condition, const char *message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
void analytic_traces() {
    const std::array<avbd::float3, 3> triangle{{{0, 0, 0}, {2, 0, 0}, {0, 2, 0}}};
    auto face = sweep_sphere_triangle({.5f, .5f, 2}, {.5f, .5f, -2}, triangle, triangle, .25f);
    require(face.status == SweepStatus::hit && std::abs(face.time - .4375f) < 2e-5f && face.normal.z > .999f,
            "Sweep missed the analytic face time of impact");
    auto reverse = sweep_sphere_triangle({.5f, .5f, -2}, {.5f, .5f, 2}, triangle, triangle, .25f);
    require(reverse.status == SweepStatus::hit && std::abs(reverse.time - .4375f) < 2e-5f &&
                reverse.normal.z < -.999f,
            "Sweep lost the other side of a thin triangle");
    auto edge = sweep_sphere_triangle({1, -.2f, 1}, {1, -.2f, -1}, triangle, triangle, .3f);
    float expected = (1 - std::sqrt(.3f * .3f - .2f * .2f)) / 2;
    require(edge.status == SweepStatus::hit && std::abs(edge.time - expected) < 1e-4f &&
                edge.surface.weights[2] == 0,
            "Sweep missed an edge impact");
    auto vertex = sweep_sphere_triangle({-.15f, -.2f, 1}, {-.15f, -.2f, -1}, triangle, triangle, .3f);
    expected = (1 - std::sqrt(.3f * .3f - .25f * .25f)) / 2;
    require(vertex.status == SweepStatus::hit && std::abs(vertex.time - expected) < 1e-4f &&
                vertex.surface.weights[0] == 1,
            "Sweep missed a vertex impact");
    auto grazing = sweep_sphere_triangle({-.3f, 0, 1}, {-.3f, 0, -1}, triangle, triangle, .3f);
    require(grazing.status == SweepStatus::hit && std::abs(grazing.time - .5f) < .003f,
            "Sweep missed grazing contact within its spatial tolerance");
    auto miss = sweep_sphere_triangle({-.301f, 0, 1}, {-.301f, 0, -1}, triangle, triangle, .3f);
    require(miss.status == SweepStatus::miss, "Sweep converted a near miss into a collision");
    auto parallel = sweep_sphere_triangle({.1f, .1f, .5001f}, {1, .1f, .5001f}, triangle, triangle, .5f);
    require(parallel.status == SweepStatus::miss && parallel.iterations < 3,
            "Tangential flight exhausted the advancement budget");
    auto exhausted = sweep_sphere_triangle({.5f, .5f, 2}, {.5f, .5f, -2}, triangle, triangle, .25f, 1);
    require(exhausted.status == SweepStatus::unresolved,
            "Unfinished sweep incorrectly reported no collision");
    auto from = triangle, to = triangle;
    for (int i = 0; i < 3; ++i) {
        from[i].z = -2;
        to[i].z = 2;
    }
    auto moving = sweep_sphere_triangle({.5f, .5f, 0}, {.5f, .5f, 0}, from, to, .25f);
    require(moving.status == SweepStatus::hit && std::abs(moving.time - .4375f) < 2e-5f,
            "Sweep ignored triangle motion");
}
void sampled_deforming_traces() {
    std::mt19937 rng(9371);
    std::uniform_real_distribution<float> random(-1.5f, 1.5f);
    int sampled_hits = 0;
    for (int trial = 0; trial < 200; ++trial) {
        std::array<avbd::float3, 3> from{{{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}}}, to;
        for (int i = 0; i < 3; ++i)
            to[i] = from[i] + avbd::float3{random(rng), random(rng), random(rng)};
        avbd::float3 start{random(rng), random(rng), 1.5f}, end{random(rng), random(rng), -1.5f};
        auto result = sweep_sphere_triangle(start, end, from, to, .2f);
        bool overlap = false;
        for (int sample = 0; sample <= 600; ++sample) {
            float t = sample / 600.f;
            std::array<avbd::float3, 3> vertices;
            for (int i = 0; i < 3; ++i)
                vertices[i] = from[i] + (to[i] - from[i]) * t;
            auto centre = start + (end - start) * t;
            if (avbd::length(centre - closest_triangle(centre, vertices).point) < .1999f)
                overlap = true;
        }
        if (result.status == SweepStatus::unresolved) {
            std::cerr << "unresolved trial " << trial << " time " << result.time << " iterations "
                      << result.iterations << '\n';
            for (auto v : to)
                std::cerr << v.x << ' ' << v.y << ' ' << v.z << '\n';
            std::cerr << "sphere " << start.x << ' ' << start.y << ' ' << start.z << " -> " << end.x << ' '
                      << end.y << ' ' << end.z << '\n';
            auto centre = start + (end - start) * result.time;
            std::cerr.precision(10);
            std::cerr << "distance " << avbd::length(centre - result.surface.point) << '\n';
            for (int i = 0; i < 3; ++i)
                std::cerr << "plane "
                          << avbd::dot(result.normal, centre - (from[i] + (to[i] - from[i]) * result.time))
                          << '\n';
        }
        require(result.status != SweepStatus::unresolved, "Ordinary deforming sweep exhausted its budget");
        if (overlap) {
            ++sampled_hits;
            require(result.status == SweepStatus::hit,
                    "Sweep missed a sampled deforming-triangle intersection");
        }
        if (result.status == SweepStatus::hit) {
            auto centre = start + (end - start) * result.time;
            require(avbd::length(centre - result.surface.point) <= .200025f,
                    "Reported sweep hit lies outside the spatial tolerance");
        }
    }
    std::cout << "deforming traces with sampled intersections " << sampled_hits << '\n';
    require(sampled_hits > 30, "Random trace fixture did not exercise enough intersections");
}
void boundary_traces() {
    const std::array<avbd::float3, 3> point{{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};
    auto hit = sweep_sphere_triangle({0, 0, 1}, {0, 0, -1}, point, point, .25f);
    require(hit.status == SweepStatus::hit && std::abs(hit.time - .375f) < 2e-5f,
            "Collapsed triangle lost its vertex collision");
    const std::array<avbd::float3, 3> segment{{{-1, 0, 0}, {1, 0, 0}, {0, 0, 0}}};
    hit = sweep_sphere_triangle({0, 0, 1}, {0, 0, .25f}, segment, segment, .25f);
    require(hit.status == SweepStatus::hit && std::abs(hit.time - 1) < 5e-5f,
            "Collapsed triangle lost its endpoint-time segment collision");
    hit = sweep_sphere_triangle({0, 0, .1f}, {0, 0, 1}, segment, segment, .25f);
    require(hit.status == SweepStatus::hit && hit.time == 0, "Initial overlap did not report time zero");
    hit = sweep_sphere_triangle({0, 0, .3f}, {0, 0, 1}, segment, segment, .25f);
    require(hit.status == SweepStatus::miss, "Receding sphere generated a sweep impact");
    for (float scale : {.01f, 1.f, 100.f}) {
        avbd::float3 shift{3 * scale, -5 * scale, 2 * scale};
        std::array<avbd::float3, 3> triangle{
            {shift, shift + avbd::float3{2 * scale, 0, 0}, shift + avbd::float3{0, 2 * scale, 0}}};
        hit = sweep_sphere_triangle(shift + avbd::float3{.5f, .5f, 2} * scale,
                                    shift + avbd::float3{.5f, .5f, -2} * scale, triangle, triangle,
                                    .25f * scale);
        require(hit.status == SweepStatus::hit && std::abs(hit.time - .4375f) < 5e-5f,
                "Translated or scaled analytic impact changed its time");
    }
    bool rejected = false;
    try {
        sweep_sphere_triangle({NAN, 0, 0}, {}, point, point, .25f);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Non-finite sweep input was accepted");
}
void fast_world_contact() {
    for (bool dynamic_mesh : {false, true}) {
        WorldConfig config;
        config.gravity_z = config.damping = 0;
        PhysicsWorld world(config);
        world.set_coupling_iterations(128);
        DeformableDesc desc;
        desc.collision = DeformableDesc::Collision::frictionless_spheres;
        desc.nodes = {{{-2, -1, 0}, {}, dynamic_mesh ? 1.f : 0.f},
                      {{2, -1, 0}, {}, dynamic_mesh ? 1.f : 0.f},
                      {{0, 2, 0}, {}, dynamic_mesh ? 1.f : 0.f}};
        desc.surface = {{0, 1, 2}};
        auto mesh = world.create_deformable(desc);
        BodyDesc sphere;
        sphere.shape = Shape::sphere;
        sphere.density = 1 / .5235987756f;
        sphere.position = {0, 0, 2};
        sphere.velocity = {0, 0, -480}; // Entire sphere crosses the zero-thickness sheet in one step.
        auto body = world.create_body(sphere);
        world.step();
        const auto state = world.state(body);
        const auto &nodes = world.deformable(mesh).nodes();
        float surface_z = (nodes[0].position.z + nodes[1].position.z + nodes[2].position.z) / 3;
        std::cout << "fast impact mesh " << dynamic_mesh << " gap " << state.position.z - surface_z - .5f
                  << '\n';
        require(world.swept_surface_hits() == 1 && world.surface_contact_count() == 1,
                "World failed to create swept contact for a through-flight");
        require(state.position.z - surface_z >= .49999f, "Swept contact failed to retain the arrival side");
        if (dynamic_mesh) {
            auto momentum = state.velocity * state.mass;
            for (const auto &node : nodes)
                momentum += node.velocity;
            require(avbd::length(momentum - sphere.velocity) < .01f,
                    "Swept contact lost the opposite deformable momentum reaction");
            require(surface_z < -.5f, "Fast ball did not transfer motion into the free sheet");
        }
    }
}
} // namespace
int main() {
    analytic_traces();
    boundary_traces();
    sampled_deforming_traces();
    fast_world_contact();
    std::cout << "Sphere sweep checks passed\n";
}
