#pragma once
#include "physics_engine/compute/dem_grains.hpp"
#include "physics_engine/world.hpp"
#include "rigid_integration_fixture.hpp"
#include <memory>
namespace fidgets::tests {
constexpr unsigned dem_grain_case_count = 70;
struct DemGrainCase {
    physics::compute::DemNeighborConfig config;
    unsigned count = 0, steps = 1, error = 0, contacts = 0;
    bool seed = false, conserves = false, energy = false, external = false;
    std::vector<Record> spheres, motion, rotation, materials, identities, filters, expected_spheres,
        expected_motion, expected_rotation, external_values, external_variant, targets;
    std::array<Record, 2> settings{};
    Record metadata{};
};
inline DemGrainCase dem_grain_case(unsigned c, unsigned op) {
    using namespace physics;
    DemGrainCase f;
    unsigned n = op == 0 ? 2 : op == 1 ? 129 : 257;
    if (c >= 66) {
        // Existing contact crosses the overlap limit; a new mixed-radius contact
        // crosses it during legal individual travel; filtering; admissible drift.
        f.config = {n, 8 * n, 4096};
        f.count = n;
        f.steps = 1;
        f.error = c < 68 ? 8388608 : 0;
        f.settings = {pack({.00025f, 0, 0, 0}), pack({0, .2f, .25f, .125f})};
        f.metadata = {n, 0, 0, 0xabcdu};
        WorldConfig cfg;
        cfg.timestep = .00025f;
        cfg.gravity_z = cfg.damping = 0;
        cfg.max_step_halvings = 0;
        cfg.granular.max_grains = n;
        cfg.granular.max_contacts = 8 * n;
        cfg.granular.max_neighbors = 4096;
        PhysicsWorld reference(cfg);
        std::vector<GrainId> ids;
        for (unsigned i = 0; i < n; ++i) {
            GrainDesc d;
            d.radius = c == 67 && i % 2 ? .8f : .2f;
            d.density = 50;
            const float separation = c == 67 ? 1.001f : .351f;
            d.position = {float(i / 2) * 3 + (i % 2 ? separation : 0), 0, 0};
            d.velocity = {i % 2 ? (c == 67 ? -320.f : -8.f) : 0.f, 0, 0};
            if (c == 69)
                d.velocity = {};
            d.material.normal_stiffness = d.material.tangent_stiffness = 1;
            d.material.normal_damping = d.material.tangent_damping = 0;
            if (c == 68)
                d.filter.mask = 0;
            ids.push_back(reference.create_grain(d));
            const auto &g = reference.state(ids.back());
            f.spheres.push_back(pack({g.position.x, g.position.y, g.position.z, g.radius}));
            f.motion.push_back(pack({g.velocity.x, 0, 0, g.mass}));
            f.motion.push_back(pack({0, 0, 0, g.inertia}));
            f.rotation.push_back(pack({0, 0, 0, 1}));
            f.materials.push_back(pack({1, 1, 0, 0}));
            f.materials.push_back(pack({d.material.friction, 0, 0, 0}));
            f.identities.push_back({1, 1, 0, 0});
            f.filters.push_back({d.filter.category, d.filter.mask, 0, 0});
        }
        f.expected_spheres = f.spheres;
        f.expected_motion = f.motion;
        f.expected_rotation = f.rotation;
        bool rejected = false;
        try {
            reference.step();
        } catch (const StepRejected &) {
            rejected = true;
        }
        if (rejected != bool(f.error))
            throw std::runtime_error("Proposal overlap CPU oracle rejection");
        if (!f.error) {
            f.contacts = reference.granular_statistics().contacts;
            for (unsigned i = 0; i < n; ++i) {
                const auto &g = reference.state(ids[i]);
                f.expected_spheres[i] = pack({g.position.x, g.position.y, g.position.z, g.radius});
                f.expected_motion[2 * i] = pack({g.velocity.x, g.velocity.y, g.velocity.z, g.mass});
            }
        }
        return f;
    }
    if (c == 4)
        n = std::max(15u, n);
    if (c == 25)
        n = std::max(4u, n);
    f.config = {n, c == 25 ? 1u : 8 * n, c == 26 ? 1u : 4096u};
    f.external = c >= 37 && c < 55;
    const bool external_flight = c == 37 || c == 39;
    f.count = c == 0 ? 0 : c == 32 || c == 39 ? n / 2 : n;
    float dt = c == 30 ? .00025f : c == 33 ? .00005f : c == 4 ? .000125f : .00025f;
    float gravity = c == 1 ? -4.f : 0.f, damping = c == 7 ? 6.f : 0.f;
    f.steps = c == 30 ? 600 : c == 1 ? 100 : (op == 0 ? 1 : op == 1 ? 8 : 32);
    f.error = c == 12 || c == 13 || c == 14 || c == 15 || c == 16 || c == 17 || c == 18 || c == 24 || c == 34
                  ? 4194304
              : c == 19 || c == 20 || c == 21 || c == 22 || c == 23 || c == 35 ? 8388608
              : c == 25                                                        ? 512
              : c == 26                                                        ? 128
              : c == 27                                                        ? 8
                                                                               : 0;
    if (c >= 40 && c <= 42)
        f.error = 4194304;
    if (c >= 43 && c <= 47)
        f.error = 8388608;
    if (c == 48)
        f.error = 8;
    if (c == 57 || c == 58 || c == 65)
        f.error = 4194304;
    if (c == 59 || c == 60)
        f.error = 8388608;
    if (c == 61)
        f.error = 8;
    if (f.error)
        f.steps = 1;
    f.seed = (c >= 27 && c <= 29) || (c >= 48 && c <= 50) || c == 61;
    if (f.seed)
        f.steps = 1;
    f.energy = c == 30;
    f.conserves = c < 55 && gravity == 0 && damping == 0 && c != 31 && (!f.external || c == 51);
    f.settings = {pack({dt, 0, 0, gravity}), pack({damping, .2f, .25f, .125f})};
    if (c == 31 || external_flight)
        f.settings[0] = pack({dt, 1, -2, -4});
    if (external_flight)
        f.settings[1] = pack({op == 2 ? 6.f : 0.f, .2f, .25f, .125f});
    f.metadata = {f.count, 0, 0, 0xabcdu};
    WorldConfig config;
    config.timestep = dt;
    config.gravity_z = gravity;
    config.damping = damping;
    config.max_step_halvings = 0;
    config.granular.max_neighbors = 4096;
    config.granular.max_contacts = 8 * n;
    config.granular.max_grains = n;
    auto world = std::make_unique<PhysicsWorld>(config);
    std::vector<GrainId> ids(n);
    std::vector<WorldGrainTarget> targets;
    const Record poison{0x7fc00011u, 0x7fc00011u, 0x7fc00011u, 0x7fc00011u};
    for (unsigned i = 0; i < n; ++i) {
        GrainDesc d;
        d.radius = .2f;
        d.density = 50;
        float base = float((i / 2) % 16) * 2, y = float(i / 32) * 2;
        d.position = {base + (i % 2 ? .195f : -.195f), y, 0};
        d.velocity = {i % 2 ? -.1f : .1f, i % 2 ? -.1f : .2f, 0};
        d.angular_velocity = {0, 0, i % 2 ? .2f : -.3f};
        if (c == 1 || c == 31 || external_flight) {
            d.position = {float(i % 16) * 2, float(i / 16) * 2, 1};
            d.velocity = {.1f, -.2f, .3f};
            d.angular_velocity = {};
        }
        if (c == 4) {
            if (i == 0) {
                d.radius = .4f;
                d.position = {};
                d.velocity = d.angular_velocity = {};
            } else if (i < 15) {
                d.radius = .1f;
                avbd::float3 normal;
                if (i <= 6) {
                    normal = {};
                    normal[(i - 1) / 2] = (i % 2) ? 1.f : -1.f;
                } else {
                    unsigned k = i - 7;
                    normal = {k & 1 ? 1.f : -1.f, k & 2 ? 1.f : -1.f, k & 4 ? 1.f : -1.f};
                    normal = normal / avbd::length(normal);
                }
                d.position = normal * .495f;
                d.velocity = d.angular_velocity = {};
            } else
                d.position.x += 4;
        }
        if (c == 5) {
            d.radius = i % 2 ? .3f : .1f;
            d.density = i % 2 ? 100.f : 50.f;
        }
        if (c == 6)
            d.material.friction = 0;
        if (c == 8 || c == 53 || c == 54)
            d.filter.mask = 0;
        if (c == 9)
            d.filter = {0, 0, 7};
        if (c == 10)
            d.filter.group = -7;
        if (c == 19)
            d.position.x = base + (i % 2 ? .05f : -.05f);
        if (c == 20)
            d.velocity = {200, 0, 0};
        if (c == 21) {
            d.position.x = base + (i % 2 ? .1755f : -.1755f);
            d.velocity = {i % 2 ? 0.f : -100.f, 0, 0};
            d.angular_velocity = {};
            d.material.normal_damping = d.material.tangent_damping = 0;
        }
        if (c == 22)
            d.material.normal_stiffness = 1e9;
        if (c == 23 || c == 35)
            d.angular_velocity = c == 23 ? avbd::float3{0, 0, 1000} : avbd::float3{1000, 0, 0};
        if (c == 30) {
            d.position.x = base + (i % 2 ? .205f : -.205f);
            d.velocity = {i % 2 ? -.2f : .2f, 0, 0};
            d.angular_velocity = {};
            d.material.normal_damping = d.material.tangent_damping = 0;
            d.material.friction = 0;
        }
        if (c == 33)
            d.density = i % 2 ? 1000.f : 1.f;
        if (c == 36) {
            d.position = {base + (i % 2 ? (op == 2 ? .4f : std::nextafter(.4f, 0.f)) : 0.f),
                          y + (i % 2 ? (op == 0   ? .0001f
                                        : op == 1 ? .00005f
                                                  : 0.f)
                                     : 0.f),
                          0};
            d.velocity = d.angular_velocity = {};
        }
        if (c >= 55 && c != 56) {
            d.position = {float(i % 16) * 2, float(i / 16) * 2, 1};
            d.rotation = {0, .258819045f, 0, .965925826f};
        }
        const bool alive = i < f.count && !((c == 11 || c == 39 || c == 63) && i % 3 == 0);
        auto state = make_grain_state(d);
        f.spheres.push_back(pack({state.position.x, state.position.y, state.position.z, state.radius}));
        f.motion.push_back(pack({state.velocity.x, state.velocity.y, state.velocity.z, state.mass}));
        f.motion.push_back(pack(
            {state.angular_velocity.x, state.angular_velocity.y, state.angular_velocity.z, state.inertia}));
        f.rotation.push_back(pack({state.rotation.x, state.rotation.y, state.rotation.z, state.rotation.w}));
        f.materials.push_back(pack({d.material.normal_stiffness, d.material.tangent_stiffness,
                                    d.material.normal_damping, d.material.tangent_damping}));
        f.materials.push_back(pack({d.material.friction, 0, 0, 0}));
        f.identities.push_back({1, alive ? 1u : 0u, 0, 0});
        f.filters.push_back({d.filter.category, d.filter.mask, std::uint32_t(d.filter.group), 0});
        if (f.external) {
            // A spatially uniform acceleration preserves all pair relative motion.
            // Free-flight cases also have a constant torque, and use an independent
            // discrete trajectory/orientation reference below.
            f.external_values.push_back(
                pack({.5f * state.mass, -.75f * state.mass, 2.f * state.mass, .125f}));
            f.external_values.push_back(pack({0, 0, external_flight ? 3.f * state.inertia : 0.f, 0}));
            f.external_values.push_back(pack({100.f, .25f, 0, 0}));
            if (c == 51)
                for (unsigned k = 0; k < 3; ++k)
                    f.external_values[3 * i + k] = {};
            if (!alive)
                for (unsigned k = 0; k < 3; ++k)
                    f.external_values[3 * i + k] = poison;
        }
        if (alive && (!f.error || f.seed) && c != 31 && !external_flight)
            ids[i] = world->create_grain(d);
        if (c >= 55) {
            const avbd::float3 local{0, 0, .15f};
            const auto aim = state.position + avbd::rotate(state.rotation, local) + avbd::float3{.05f, 0, 0};
            const float k = c == 59 ? 1e10f : 350.f, damping = c == 60 ? 1e10f : 3.f;
            f.targets.push_back(pack({aim.x, aim.y, aim.z, k}));
            f.targets.push_back(pack({local.x, local.y, local.z, damping}));
            f.targets.push_back({c == 57 ? 2u : 1u, 1, 0, 0});
            if (c == 58)
                f.targets[3 * i + 1] = op == 0 ? poison : op == 1 ? pack({1, 0, 0, 3}) : pack({0, 0, 0, -1});
            if (!alive) {
                f.targets[3 * i] = f.targets[3 * i + 1] = poison;
            }
            if (c == 64 && i + 1 < n) {
                f.targets[3 * i] = f.targets[3 * i + 1] = poison;
                f.targets[3 * i + 2] = {0, 0, 0, 0};
            }
            if (c == 65)
                f.targets[3 * i + 2] = op == 0   ? Record{1, 2, 0, 0}
                                       : op == 1 ? Record{1, 1, 1, 0}
                                                 : Record{1, 1, 0, 1};
            if (ids[i].world && (c != 64 || i + 1 == n))
                targets.push_back({ids[i], aim, local, k, damping});
        }
        if (!alive) {
            f.spheres[i] = f.rotation[i] = poison;
            f.motion[2 * i] = f.motion[2 * i + 1] = f.materials[2 * i] = f.materials[2 * i + 1] =
                f.filters[i] = poison;
        }
    }
    if (c == 23 || c == 35)
        for (unsigned i = 0; i < n; ++i) {
            auto o = unpack(f.motion[2 * i + 1]);
            o[c == 23 ? 2 : 0] = 3000;
            f.motion[2 * i + 1] = pack(o);
        }
    if (c == 12)
        f.motion[2 * (n - 1)].x = 0x7fc00011u;
    if (c == 13)
        f.motion[2 * (n - 1)].w = 0;
    if (c == 14)
        f.motion[2 * (n - 1) + 1].w = pack({0, 0, 0, 1}).w;
    if (c == 15)
        f.rotation[n - 1] = op == 0 ? Record{} : op == 1 ? poison : Record{0x7f800000u, 0, 0, 0};
    if (c == 16)
        f.materials[2 * (n - 1)].x = 0;
    if (c == 17)
        f.settings[0].x = op == 0 ? 0 : op == 1 ? 0xbf800000u : 0x7fc00011u;
    if (c == 18)
        f.settings[1].w = pack({0, 0, 0, .5f}).w;
    if (c == 24)
        f.spheres[n - 1].x = pack({1025, 0, 0, 0}).x;
    if (c == 34)
        f.settings[1].x = 0x7fc00011u;
    if (f.external) {
        unsigned last = 3 * (n - 1);
        if (c == 40)
            f.external_values[last] = op == 0   ? poison
                                      : op == 1 ? Record{0x7f800000u, 0, 0, 0}
                                                : pack({0, 0, 0, -1});
        if (c == 41)
            f.external_values[last + 1] = op == 0   ? poison
                                          : op == 1 ? Record{0, 0x7f800000u, 0, 0}
                                                    : pack({0, 0, 0, 1});
        if (c == 42)
            f.external_values[last + 2] = op == 0   ? pack({-1, 0, 0, 0})
                                          : op == 1 ? poison
                                                    : pack({0, 0, 1, 0});
        for (unsigned i = 0; i < n; ++i) {
            if (c == 43)
                f.external_values[3 * i + 2] = pack({1e10f, 0, 0, 0});
            if (c == 44 || c == 53)
                f.external_values[3 * i + 2] = pack({318000.f, 0, 0, 0});
            if (c == 45 || c == 54)
                f.external_values[3 * i + 2] = pack({0, 392.f, 0, 0});
            if (c == 46)
                f.external_values[3 * i] = pack({1e9f, 0, 0, 0});
            if (c == 47)
                f.external_values[3 * i + 1] = pack({0, 0, unpack(f.motion[2 * i + 1])[3] * 3000.f / dt, 0});
        }
        f.external_variant = f.external_values;
        for (unsigned i = 0; i < n; ++i) {
            if (c == 49) {
                auto force = unpack(f.external_variant[3 * i]);
                for (unsigned k = 0; k < 3; ++k)
                    force[k] *= 2;
                f.external_variant[3 * i] = pack(force);
            }
            if (c == 50 || c == 52)
                f.external_variant[3 * i] = poison;
        }
    }
    if (c >= 55 && (!f.error || f.seed))
        world->set_grain_targets(targets);
    f.expected_spheres = f.spheres;
    f.expected_motion = f.motion;
    f.expected_rotation = f.rotation;
    if (!f.error || f.seed) {
        const unsigned accepted = (f.seed ? 1 : 0) + (f.error ? 0 : f.steps);
        if (external_flight) {
            const auto settings = unpack(f.settings[0]);
            const double decay = std::exp(-double(unpack(f.settings[1])[0]) * dt);
            for (unsigned i = 0; i < f.count; ++i) {
                if (!f.identities[i].y)
                    continue;
                auto p = unpack(f.spheres[i]), v = unpack(f.motion[2 * i]), o = unpack(f.motion[2 * i + 1]);
                auto force = unpack(f.external_values[3 * i]), torque = unpack(f.external_values[3 * i + 1]);
                std::array<double, 3> position{p[0], p[1], p[2]}, velocity{v[0], v[1], v[2]};
                double spin = 0, angle = 0;
                for (unsigned step = 0; step < accepted; ++step) {
                    for (unsigned k = 0; k < 3; ++k) {
                        velocity[k] += (double(force[k]) / v[3] + settings[k + 1]) * dt;
                        position[k] += velocity[k] * dt;
                        velocity[k] *= decay;
                    }
                    spin += double(torque[2]) / o[3] * dt;
                    angle += 2 * std::atan(.5 * spin * dt);
                    spin *= decay;
                }
                f.expected_spheres[i] =
                    pack({float(position[0]), float(position[1]), float(position[2]), p[3]});
                f.expected_motion[2 * i] =
                    pack({float(velocity[0]), float(velocity[1]), float(velocity[2]), v[3]});
                f.expected_motion[2 * i + 1] = pack({0, 0, float(spin), o[3]});
                f.expected_rotation[i] =
                    pack({0, 0, float(std::sin(.5 * angle)), float(std::cos(.5 * angle))});
            }
        } else if (c == 31) {
            auto g = unpack(f.settings[0]);
            for (unsigned i = 0; i < f.count; ++i) {
                auto p = unpack(f.spheres[i]), v = unpack(f.motion[2 * i]);
                for (unsigned k = 0; k < 3; ++k) {
                    p[k] +=
                        v[k] * dt * accepted + g[k + 1] * dt * dt * (float(accepted) * (accepted + 1) / 2);
                    v[k] += g[k + 1] * dt * accepted;
                }
                f.expected_spheres[i] = pack(p);
                f.expected_motion[2 * i] = pack(v);
            }
        } else {
            for (unsigned step = 0; step < accepted; ++step)
                world->step();
            f.contacts = world->granular_statistics().contacts;
            for (unsigned i = 0; i < n; ++i)
                if (ids[i].world) {
                    auto s = world->state(ids[i]);
                    if (f.external && c != 51) {
                        const auto force = unpack(f.external_values[3 * i]);
                        for (unsigned k = 0; k < 3; ++k) {
                            double acceleration = double(force[k]) / s.mass;
                            s.position[k] += float(acceleration * dt * dt * accepted * (accepted + 1) / 2);
                            s.velocity[k] += float(acceleration * dt * accepted);
                        }
                    }
                    f.expected_spheres[i] = pack({s.position.x, s.position.y, s.position.z, s.radius});
                    f.expected_motion[2 * i] = pack({s.velocity.x, s.velocity.y, s.velocity.z, s.mass});
                    f.expected_motion[2 * i + 1] =
                        pack({s.angular_velocity.x, s.angular_velocity.y, s.angular_velocity.z, s.inertia});
                    f.expected_rotation[i] = pack({s.rotation.x, s.rotation.y, s.rotation.z, s.rotation.w});
                }
        }
    }
    return f;
}
} // namespace fidgets::tests
