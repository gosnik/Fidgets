#pragma once
#include "physics_engine/compute/dem_rigid.hpp"
#include "physics_engine/world.hpp"
#include "rigid_integration_fixture.hpp"
#include <map>
#include <memory>
namespace fidgets::tests {
constexpr unsigned dem_rigid_case_count = 42;
struct DemRigidCase {
    physics::compute::DemRigidConfig config;
    unsigned steps = 1, error = 0, contacts = 0;
    bool seed = false;
    std::vector<Record> spheres, motion, rotation, grain_materials, grain_ids, grain_filters, poses,
        velocities, properties, shapes, body_ids, body_filters, body_materials, next_ids, next_filters;
    std::array<Record, 2> grain_settings, body_settings;
    Record grain_meta, body_meta;
    std::vector<Record> expected_grains, expected_bodies, expected_keys, expected_history, expected_forces,
        body_torque_tolerance, grain_force_tolerance;
};
inline DemRigidCase dem_rigid_case(unsigned c, unsigned op) {
    using namespace physics;
    using avbd::float3;
    DemRigidCase f;
    unsigned n = op == 0   ? 2
                 : op == 1 ? 129
                           : 257,
             m = (c == 11 || c == 12)   ? 1
                 : (c == 37 || c == 38) ? 2
                                        : n;
    f.config = {n, m, c == 27 ? 1u : 4 * n, c == 28 ? 1u : 4096u, 4096};
    f.steps = op == 0 ? 1 : op == 1 ? 4 : 8;
    f.error = (c >= 18 && c <= 23) || c == 26 ? 4194304
              : (c == 24 || c == 25 || c == 41)          ? 8388608
              : c == 27                       ? 64
              : c == 28                       ? 128
              : (c == 29 || c == 30)          ? 8
                                              : 0;
    if (c == 39) f.error = 1;
    f.seed = c >= 29 && c <= 34;
    if (f.error)
        f.steps = 1;
    float dt = c == 12 ? .00005f : .000125f;
    f.grain_settings = {pack({dt, 0, 0, 0}), pack({0, .2f, .25f, .125f})};
    f.body_settings = {pack({dt, 0, 0, 0}), pack({.5f, 1e-7f, 100, 100})};
    f.grain_meta = {c == 0 ? 0u : c == 16 ? n / 2 : n, 0, 0, 0xabcdu};
    f.body_meta = {c == 0 ? 0u : c == 16 ? m / 2 : m, 0, 0, 0xdcba};
    if (c == 39) { if (op != 1) ++f.grain_meta.x; if (op != 0) ++f.body_meta.x; }
    f.spheres.resize(n);
    f.motion.resize(2 * n);
    f.rotation.resize(n);
    f.grain_materials.resize(2 * n);
    f.grain_ids.resize(n);
    f.grain_filters.resize(n);
    f.poses.resize(2 * m);
    f.velocities.resize(3 * m);
    f.properties.resize(m);
    f.shapes.resize(m);
    f.body_ids.resize(m);
    f.body_filters.resize(m);
    f.body_materials.resize(m);
    f.expected_grains.resize(3 * n);
    f.expected_bodies.resize(3 * m);
    f.body_torque_tolerance.resize(m);
    f.grain_force_tolerance.resize(n);
    WorldConfig wc;
    wc.timestep = dt;
    wc.gravity_z = 0;
    wc.damping = 0;
    wc.max_step_halvings = 0;
    wc.granular.max_grains = n;
    wc.granular.max_contacts = 8 * n;
    wc.granular.max_neighbors = 4096;
    auto world = std::make_unique<PhysicsWorld>(wc);
    std::vector<BodyDesc> bd(m);
    std::vector<GrainDesc> gd(n);
    std::vector<BodyState> bs(m);
    std::vector<GrainState> gs(n);
    std::map<unsigned, unsigned> body_slots, grain_slots;
    const Record poison{0x7fc00011u, 0x7fc00011u, 0x7fc00011u, 0x7fc00011u};
    const bool valid = !f.error || f.seed;
    const auto rotation = avbd::normalize(avbd::quat{.3f, -.2f, .1f, 1});
    for (unsigned i = 0; i < m; ++i) {
        auto &d = bd[i];
        d.shape = (c == 1 || c == 6 || c == 10 || c == 24 || c == 36) ? Shape::sphere : Shape::box;
        d.size = d.shape == Shape::sphere ? float3{.4f, .4f, .4f} : float3{.6f, .8f, 1};
        d.position = {float(i % 16) * 2, float(i / 16) * 2, 0};
        d.motion = (c == 6 || c == 7 || c == 12 || c == 20) ? Motion::dynamic
                   : (c >= 8 && c <= 10 || c == 25 || c >= 40)         ? Motion::kinematic
                                                            : Motion::fixed;
        d.density = d.motion == Motion::dynamic ? 2.f : 0.f;
        d.friction = .6f;
        d.filter = {2, 1, 0};
        if (c == 3 || c == 7 || c == 9 || c == 10)
            d.rotation = rotation;
        if (d.motion != Motion::fixed) {
            d.velocity = {-.1f, .05f, .02f};
            d.angular_velocity = {.2f, -.1f, .15f};
        }
        // Fast distant bodies may move; a swept path reaching grains must reject.
        if (c >= 40) { d.velocity = c == 40 ? float3{1000,0,0} : float3{0,0,80000}; d.angular_velocity = {}; }
        if (c == 8)
            d.angular_velocity = {};
        if (c == 11 || c == 12) {
            d.position = {0, 0, 0};
            d.size = {8, 8, 1};
            d.velocity = d.angular_velocity = {};
        }
        if (c == 14)
            d.filter = {0, 0, 7};
        if (c == 15)
            d.filter.group = -7;
        if (c == 37 || c == 38) {
            d.position = {i == 0 ? -.15f : .15f, float(n - 1) * .2f, 0};
            d.size = {.04f, float(n) * .4f + 1, .04f};
            if (c == 38) {
                d.rotation = rotation;
                d.position = avbd::rotate(rotation, d.position);
            }
        }
        bool alive = i < f.body_meta.x && !(c == 16 && i % 5 == 0);
        f.body_ids[i] = {0xf0000001u + i, alive ? 1u : 0u, 0, 0};
        f.body_filters[i] = {d.filter.category, d.filter.mask, std::uint32_t(d.filter.group), 0};
        f.poses[i] = pack({d.position.x, d.position.y, d.position.z, 0});
        f.poses[m + i] = pack({d.rotation.x, d.rotation.y, d.rotation.z, d.rotation.w});
        f.velocities[i] = pack({d.velocity.x, d.velocity.y, d.velocity.z, 0});
        f.velocities[i].w = d.motion == Motion::dynamic ? 1u : d.motion == Motion::kinematic ? 2u : 0u;
        f.velocities[m + i] = pack({d.angular_velocity.x, d.angular_velocity.y, d.angular_velocity.z, 0});
        f.body_materials[i] = pack({d.friction, 0, 0, 0});
        f.shapes[i] = pack({d.size.x, d.size.y, d.size.z, 0});
        f.shapes[i].w = c == 17 ? 2u : d.shape == Shape::sphere ? 0u : 1u;
        // CPU construction supplies the physical principal moments independently.
        if (valid && alive && c != 17) {
            auto id = world->create_body(d);
            body_slots[id.slot] = i;
            bs[i] = world->state(id);
        } else {
            bs[i].position = d.position;
            bs[i].rotation = d.rotation;
            bs[i].velocity = d.velocity;
            bs[i].angular_velocity = d.angular_velocity;
            bs[i].mass = 1;
            bs[i].inertia = {1, 1, 1};
        }
        f.properties[i] = pack({bs[i].mass, bs[i].inertia.x, bs[i].inertia.y, bs[i].inertia.z});
        if (!alive) {
            f.poses[i] = f.poses[m + i] = f.properties[i] = f.shapes[i] = f.body_materials[i] =
                f.body_filters[i] = poison;
            for (unsigned k = 0; k < 3; ++k)
                f.velocities[k * m + i] = poison;
        }
    }
    for (unsigned i = 0; i < n; ++i) {
        auto &d = gd[i];
        d.radius = .2f;
        d.density = 50;
        d.filter = {1, 2, 0};
        const auto &b = bd[(c == 11 || c == 12 || c == 37 || c == 38) ? 0 : i];
        float3 local{.12f, .08f, .69f};
        if (b.shape == Shape::sphere)
            local = {.39f, 0, 0};
        if (c == 4)
            local = {.43f, .53f, .1f};
        if (c == 5)
            local = {.41f, .51f, .61f};
        if (c >= 40) local = {0,0,10};
        d.position = b.position + avbd::rotate(b.rotation, local);
        d.velocity = {.1f, -.1f, .05f};
        d.angular_velocity = {0, .2f, -.1f};
        if (c == 11 || c == 12)
            d.position = {float(i % 16) * .42f - 3.15f, float(i / 16) * .42f - 3.15f, .69f};
        if (c == 13)
            d.filter.mask = 0;
        if (c == 14)
            d.filter = {0, 0, 7};
        if (c == 15)
            d.filter.group = -7;
        if (c == 24)
            d.position = b.position;
        if (c == 36) {
            d.position = b.position + float3{op == 2 ? .4f : std::nextafter(.4f, 0.f),
                                             op == 0   ? .0001f
                                             : op == 1 ? .00005f
                                                       : 0,
                                             0};
            d.velocity = d.angular_velocity = {};
        }
        if (c == 37 || c == 38) {
            d.radius = op == 0 ? .1f : op == 1 ? .14f : i % 2 ? .14f : .1f;
            d.position = {0, float(i) * .4f, 0};
            d.velocity = d.angular_velocity = {};
            if (c == 38)
                d.position = avbd::rotate(rotation, d.position);
        }
        bool alive = i < f.grain_meta.x && !(c == 16 && i % 3 == 0);
        gs[i] = make_grain_state(d);
        const auto &s = gs[i];
        f.grain_ids[i] = {123u + i, alive ? 1u : 0u, 0, 0};
        f.grain_filters[i] = {d.filter.category, d.filter.mask, std::uint32_t(d.filter.group), 0};
        f.spheres[i] = pack({s.position.x, s.position.y, s.position.z, s.radius});
        f.motion[2 * i] = pack({s.velocity.x, s.velocity.y, s.velocity.z, s.mass});
        f.motion[2 * i + 1] =
            pack({s.angular_velocity.x, s.angular_velocity.y, s.angular_velocity.z, s.inertia});
        f.rotation[i] = pack({s.rotation.x, s.rotation.y, s.rotation.z, s.rotation.w});
        f.grain_materials[2 * i] = pack({d.material.normal_stiffness, d.material.tangent_stiffness,
                                         d.material.normal_damping, d.material.tangent_damping});
        f.grain_materials[2 * i + 1] = pack({d.material.friction, 0, 0, 0});
        if (valid && alive) {
            auto id = world->create_grain(d);
            grain_slots[id.slot] = i;
        }
        if (!alive) {
            f.spheres[i] = f.rotation[i] = f.motion[2 * i] = f.motion[2 * i + 1] = f.grain_materials[2 * i] =
                f.grain_materials[2 * i + 1] = f.grain_filters[i] = poison;
        }
    }
    f.next_ids = c == 33 ? f.body_ids : f.grain_ids;
    for (auto &id : f.next_ids)
        ++id.x;
    f.next_filters = f.grain_filters;
    for (auto &filter : f.next_filters)
        filter.y = 0;
    if (c == 18)
        f.shapes.back().w = 3;
    if (c == 19)
        f.poses.back() = op == 0 ? Record{} : poison;
    if (c == 20)
        f.properties.back().x = op == 0 ? 0 : op == 1 ? 0x7fc00011u : 0x7f800000u;
    if (c == 21)
        f.body_materials.back().x = op == 0 ? 0xbf800000u : op == 1 ? 0x7fc00011u : 0x7f800000u;
    if (c == 22)
        f.grain_materials[2 * (n - 1)].x = 0;
    if (c == 23)
        f.body_settings[0].x = pack({dt * 2, 0, 0, 0}).x;
    if (c == 25)
        f.velocities[m - 1].x = pack({3000, 0, 0, 0}).x;
    if (c == 26)
        f.motion[2 * (n - 1)].x = 0x7fc00011u;
    if (c == 35) {
        for (unsigned i=0;i<m;++i) {
            f.properties[i]=poison;
            for (unsigned k=0;k<3;++k) f.velocities[k*m+i]=poison;
            f.velocities[i].w=0;
        }
    }
    if (valid) {
        world->step();
        struct Contact {
            unsigned a, b;
            std::array<unsigned, 9> key;
            float3 point, normal, ra, rb;
            DemKinematics kin;
            DemMaterial material;
        };
        std::vector<Contact> contacts;
        for (const auto &value : world->granular_contacts()) {
            if (value.key[2] != 1)
                throw std::runtime_error("Unexpected reference grain pair");
            Contact r{};
            r.a = grain_slots.at(value.key[0]);
            r.b = body_slots.at(value.key[3]);
            r.key = value.key;
            r.key[0] = r.a;
            r.key[1] = f.grain_ids[r.a].x;
            r.key[3] = r.b;
            r.key[4] = f.body_ids[r.b].x;
            r.point = value.point;
            r.normal = value.history.normal;
            r.ra = r.point - gs[r.a].position;
            float3 centre = bd[r.b].position;
            if (bd[r.b].motion == Motion::kinematic)
                centre += bd[r.b].velocity * dt;
            r.rb = r.point - centre;
            r.material = gd[r.a].material;
            r.material.friction = std::sqrt(r.material.friction * bd[r.b].friction);
            const auto va = gd[r.a].velocity + avbd::cross(gd[r.a].angular_velocity, r.ra),
                       vb = bd[r.b].velocity + avbd::cross(bd[r.b].angular_velocity, r.rb);
            // Recover normal overlap from the CPU force law's first normal impulse,
            // which is untruncated for all authored contacts in this fixture.
            float fn = avbd::dot(value.impulse / dt, r.normal), vn = avbd::dot(va - vb, r.normal);
            float overlap = (fn + r.material.normal_damping * vn) / r.material.normal_stiffness;
            r.kin = {r.normal, va - vb, overlap,
                     .5f * avbd::dot(gd[r.a].angular_velocity + bd[r.b].angular_velocity, r.normal)};
            contacts.push_back(r);
        }
        unsigned accepted = (f.seed ? 1u : 0u) + (f.error ? 0u : f.steps);
        if (c == 32 || c == 33)
            accepted = f.steps;
        if (c == 34)
            accepted = 0;
        std::vector<std::array<double, 12>> ga(n), ba(m);
        for (auto &r : contacts) {
            if (accepted == 0)
                break;
            if (c == 32)
                ++r.key[1];
            if (c == 33)
                ++r.key[4];
            DemHistory h;
            DemResponse result;
            for (unsigned step = 0; step < accepted; ++step) {
                result = evaluate_dem_contact(r.material, r.kin, h, dt);
                h = result.history;
            }
            f.expected_keys.push_back({r.key[0], r.key[1], r.key[2], r.key[3]});
            f.expected_keys.push_back({r.key[4], r.key[5], r.key[6], r.key[7]});
            f.expected_keys.push_back({r.key[8], 0, 0, 0});
            auto normal = pack({h.normal.x, h.normal.y, h.normal.z, 0});
            normal.w = h.active ? 1 : 0;
            f.expected_history.push_back(normal);
            f.expected_history.push_back(pack({h.displacement.x, h.displacement.y, h.displacement.z, 0}));
            auto &a = ga[r.a], &b = ba[r.b];
            const auto &sa = gs[r.a];
            bool dynamic = bd[r.b].motion == Motion::dynamic;
            double response = 1 / double(sa.mass) + avbd::lengthSq(r.ra) / double(sa.inertia);
            if (dynamic)
                response += 1 / double(bs[r.b].mass) +
                            avbd::lengthSq(r.rb) /
                                double(std::min({bs[r.b].inertia.x, bs[r.b].inertia.y, bs[r.b].inertia.z}));
            f.expected_forces.push_back(
                pack({result.force.x, result.force.y, result.force.z, result.normal_force}));
            auto grain_tolerance = unpack(f.grain_force_tolerance[r.a]);
            for (unsigned k = 0; k < 3; ++k)
                grain_tolerance[k] += .006f + 1e-4f * std::abs(result.force[k]);
            f.grain_force_tolerance[r.a] = pack(grain_tolerance);
            auto tolerance = unpack(f.body_torque_tolerance[r.b]);
            // Reduction parity must account for cancellation of large, opposing
            // contact torques. Bound it by the separately checked per-contact
            // force errors and lever arms, not by the small final net torque.
            for (unsigned k = 0; k < 3; ++k) {
                unsigned j = (k + 1) % 3, l = (k + 2) % 3;
                tolerance[k] += std::abs(r.rb[j]) * (.006f + 1e-4f * std::abs(result.force[l])) +
                                std::abs(r.rb[l]) * (.006f + 1e-4f * std::abs(result.force[j]));
            }
            f.body_torque_tolerance[r.b] = pack(tolerance);
            auto ta = avbd::cross(r.ra, result.force), tb = avbd::cross(r.rb, -result.force);
            for (unsigned k = 0; k < 3; ++k) {
                a[k] += result.force[k];
                b[k] -= result.force[k];
                a[4 + k] += ta[k];
                b[4 + k] += tb[k];
            }
            a[3] += .5 * result.elastic_energy;
            b[3] += .5 * result.elastic_energy;
            a[8] += response * std::max(r.material.normal_stiffness, r.material.tangent_stiffness);
            a[9] += response * std::max(r.material.normal_damping, r.material.tangent_damping);
            if (dynamic) {
                b[8] += response * std::max(r.material.normal_stiffness, r.material.tangent_stiffness);
                b[9] += response * std::max(r.material.normal_damping, r.material.tangent_damping);
            }
        }
        f.contacts = f.expected_keys.size() / 3;
        for (unsigned i = 0; i < n; ++i)
            for (unsigned k = 0; k < 3; ++k)
                f.expected_grains[3 * i + k] = pack({float(ga[i][4 * k]), float(ga[i][4 * k + 1]),
                                                     float(ga[i][4 * k + 2]), float(ga[i][4 * k + 3])});
        for (unsigned i = 0; i < m; ++i)
            for (unsigned k = 0; k < 3; ++k)
                f.expected_bodies[3 * i + k] = pack({float(ba[i][4 * k]), float(ba[i][4 * k + 1]),
                                                     float(ba[i][4 * k + 2]), float(ba[i][4 * k + 3])});
    }
    return f;
}
} // namespace fidgets::tests
