#pragma once
#include "physics_engine/compute/dem_contacts.hpp"
#include "physics_engine/coupling/dem_contact.hpp"
#include "rigid_integration_fixture.hpp"
namespace fidgets::tests {
constexpr unsigned dem_case_count = 20;
struct DemCase {
    unsigned capacity = 1, repeats = 1, error = 0;
    std::vector<Record> kinematics, materials, history, forces, diagnostics;
    Record settings{}, metadata{};
};
inline DemCase dem_case(unsigned c, unsigned op) {
    using namespace physics;
    DemCase f;
    f.capacity = op == 0 ? 1 : op == 1 ? 129 : 257;
    f.repeats = op == 2 ? 8 : 1;
    f.settings = pack({.001f, 0, 0, 0});
    f.metadata = {f.capacity, f.capacity, 0, 0};
    for (unsigned i = 0; i < f.capacity; ++i) {
        float scale = 1 + .001f * i;
        DemMaterial m{1000 * scale, 400, 2, 1, .6f};
        DemKinematics k{{0, 0, 1}, {.02f, 0, -.1f}, .01f, 0};
        DemHistory h;
        if (c == 1)
            k.relative_velocity = {100, 0, 0};
        if (c == 2) {
            k.relative_velocity = {0, 0, 10};
            h = {{0, 0, 1}, {.001f, 0, 0}, true};
        }
        if (c == 3)
            k.overlap = -.01f;
        if (c == 4) {
            k.normal = {1, 0, 0};
            k.relative_velocity = {};
            h = {{0, 0, 1}, {.001f, 0, 0}, true};
        }
        if (c == 5) {
            k.twist_rate = 100;
            k.relative_velocity = {};
            h = {{0, 0, 1}, {.001f, 0, 0}, true};
        }
        if (c == 6)
            m.normal_stiffness = op == 0 ? 0 : op == 1 ? -1 : INFINITY;
        if (c == 7)
            k.normal = {0, 0, op == 0 ? 0.f : op == 1 ? 2.f : NAN};
        if (c == 8)
            h = {{0, 0, 2}, {.001f, 0, 0}, true};
        if (c == 15)
            k.relative_velocity.x = NAN;
        if (c == 16) {
            k.normal = {.6f, 0, .8f};
            k.relative_velocity = {.02f, -.04f, .01f};
            k.twist_rate = -30;
            h = {k.normal, {.0008f, 0, -.0006f}, true};
        }
        if (c == 17) {
            k.overlap = i % 3 == 0 ? -.01f : .01f;
            k.relative_velocity = i % 3 == 1 ? avbd::float3{100, 0, 0} : avbd::float3{.02f, 0, -.1f};
            m.friction = i % 2 ? .1f : .9f;
        }
        if (c == 19) {
            h = {{0, 0, -1}, {.001f, 0, 0}, true};
        }
        f.kinematics.push_back(pack({k.normal.x, k.normal.y, k.normal.z, k.overlap}));
        f.kinematics.push_back(
            pack({k.relative_velocity.x, k.relative_velocity.y, k.relative_velocity.z, k.twist_rate}));
        f.materials.push_back(
            pack({m.normal_stiffness, m.tangent_stiffness, m.normal_damping, m.tangent_damping}));
        f.materials.push_back(pack({m.friction, 0, 0, 0}));
        auto normal = pack({h.normal.x, h.normal.y, h.normal.z, 0});
        normal.w = h.active ? 1 : 0;
        f.history.push_back(normal);
        f.history.push_back(pack({h.displacement.x, h.displacement.y, h.displacement.z, 0}));
    }
    if (c == 9) {
        f.metadata.y = 0;
        std::fill(f.kinematics.begin(), f.kinematics.end(),
                  Record{0x7fc00011u, 0x7fc00011u, 0x7fc00011u, 0x7fc00011u});
    }
    if (c == 10) {
        ++f.metadata.x;
        f.error = 1;
    }
    if (c == 11) {
        ++f.metadata.y;
        f.error = 1;
    }
    if (c == 12) {
        f.metadata.z = f.error = 8;
    }
    if (c == 13) {
        f.error = 8;
    } // An external rejection gate, after successful evaluation.
    if (c == 14) {
        f.settings.x = op == 0 ? 0 : op == 1 ? 0xbf800000u : 0x7fc00011u;
    }
    if (c == 18)
        f.history[0].w = 2;
    if (c == 6 || c == 7 || c == 8 || c == 14 || c == 15 || c == 18)
        f.error = compute::invalid_dem_state;
    if (c == 19)
        f.error = compute::dem_step_exceeded;
    return f;
}
inline DemCase dem_reference(DemCase f) {
    using namespace physics;
    f.forces.assign(f.capacity, {});
    f.diagnostics.assign(f.capacity, {});
    if (f.error)
        return f;
    for (unsigned step = 0; step < f.repeats; ++step)
        for (unsigned i = 0; i < f.capacity; ++i) {
            if (i >= f.metadata.y) {
                f.history[2 * i] = {};
                f.history[2 * i + 1] = {};
                continue;
            }
            const auto n = unpack(f.kinematics[2 * i]), v = unpack(f.kinematics[2 * i + 1]),
                       m = unpack(f.materials[2 * i]), mu = unpack(f.materials[2 * i + 1]);
            const auto hn = unpack(f.history[2 * i]), hd = unpack(f.history[2 * i + 1]);
            const auto r = evaluate_dem_contact(
                {m[0], m[1], m[2], m[3], mu[0]}, {{n[0], n[1], n[2]}, {v[0], v[1], v[2]}, n[3], v[3]},
                {{hn[0], hn[1], hn[2]}, {hd[0], hd[1], hd[2]}, f.history[2 * i].w != 0},
                unpack(f.settings)[0]);
            f.forces[i] = pack({r.force.x, r.force.y, r.force.z, r.normal_force});
            f.history[2 * i] = pack({r.history.normal.x, r.history.normal.y, r.history.normal.z, 0});
            f.history[2 * i].w = r.history.active ? 1 : 0;
            f.history[2 * i + 1] =
                pack({r.history.displacement.x, r.history.displacement.y, r.history.displacement.z, 0});
            f.diagnostics[i] = pack({r.elastic_energy, 0, 0, 0});
            f.diagnostics[i].y = r.sliding ? 1 : 0;
        }
    return f;
}
} // namespace fidgets::tests
