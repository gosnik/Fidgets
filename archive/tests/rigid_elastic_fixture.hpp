#pragma once
#include "contacts_fixture.hpp"
#include "elastic_solve_fixture.hpp"
#include "physics_engine/compute/rigid_elastic_step.hpp"
#include "physics_engine/compute/surface_contact_slots.hpp"
#include "physics_engine/coupling/attachment.hpp"
#include "physics_engine/coupling/surface_contact.hpp"
#include "physics_engine/solvers/avbd_stages.hpp"
#include "physics_engine/world.hpp"

namespace fidgets::tests {
constexpr unsigned rigid_elastic_case_count = 98;
struct RigidElasticCase {
    physics::WorldConfig world;
    std::vector<physics::BodyDesc> bodies;
    physics::DeformableDesc mesh;
    std::vector<physics::compute::DeviceAttachment> attachments;
    std::vector<physics::compute::DeviceSurfaceContact> surfaces;
    std::vector<Record> surface_patches, surface_definitions;
    physics::compute::DynamicSurfacePoolConfig dynamic_config;
    Record surface_metadata{};
    unsigned surface_change = 0;
    bool owner_adapter = false;
    std::vector<Record> owner_contacts, owner_samples, owner_materials;
    Record owner_metadata{};
    unsigned steps = 1, accepted = 1, outer = 32, error = 0, inject = 0;
    bool assembly_only = false, deferred = false;
    unsigned late_gate = 0;
    std::vector<Record> node_forces, node_stability;
    unsigned joint_count = 0, contact_count = 0;
    std::vector<Record> joint_edges, joint_definitions, contact_cache;
    Record joint_settings, contact_settings;
    std::vector<Record> pose, velocity, properties, nodes, node_velocity;
    Record rigid_settings[2], primal_settings, elastic_settings[2], interface_settings, rigid_meta,
        elastic_meta;
};
inline RigidElasticCase rigid_elastic_case(unsigned c, unsigned op) {
    using namespace physics;
    if (c >= 87) {
        auto f = rigid_elastic_case(c == 94 || c == 97 ? 74 : c == 95 ? 75 : 40, op);
        f.deferred = true;
        f.inject = 0;
        f.error = 0;
        f.accepted = f.steps;
        f.node_forces.assign(f.nodes.size(), pack({.01f, -.02f, .03f, 0}));
        if (c != 87) {
            f.node_stability.assign(f.nodes.size(), pack({10, 1, 0, 0}));
            f.elastic_settings[1].w = elastic_bits(.2f);
        }
        if (c == 89) {
            f.node_stability.back().x = elastic_bits(1e8f);
            f.error = compute::dem_step_exceeded;
        }
        if (c == 90) {
            f.node_forces.back().x = 0x7fc00011u;
            f.error = compute::invalid_elastic_state;
        }
        if (c == 91) {
            f.node_stability.back().y = elastic_bits(-1.f);
            f.error = compute::invalid_dem_state;
        }
        if (f.error)
            f.accepted = 0;
        if (c >= 92 && c <= 96) {
            f.late_gate = c - 91;
            f.steps = std::max(3u, f.steps);
            f.accepted = 2;
            f.error = 8;
        }
        return f;
    }
    if (c >= 76) {
        auto f = rigid_elastic_case(c == 77 ? 45 : c == 78 ? 48 : c == 79 ? 53 : c == 86 ? 66 : 40, op);
        f.owner_adapter = true;
        const unsigned b = f.bodies.size(), n = f.nodes.size(), capacity = f.surfaces.size(), samples = b + n;
        f.owner_metadata = {2 * capacity, f.surface_metadata.y, 0, samples};
        f.owner_samples.resize(samples);
        // Reverse the collision sample layout to prove this is an owner lookup,
        // not an assumption that raw sample indices equal body/node indices.
        const auto sample = [=](unsigned i) { return samples - 1 - i; };
        for (unsigned i = 0; i < samples; ++i)
            f.owner_samples[sample(i)] = {i < b ? 1u : 2u, i < b ? i : i - b, 0xaabbccdd, i};
        for (unsigned i = 0; i < capacity; ++i) {
            const auto &slot = f.surfaces[i];
            const auto weights = unpack(f.surface_patches[3 * i]);
            f.owner_contacts.push_back({2 * i, 2 * i + 1, 0, 7});
            f.owner_contacts.push_back({sample(slot.body), sample(b + slot.nodes[0]),
                                        sample(b + slot.nodes[1]), sample(b + slot.nodes[2])});
            f.owner_contacts.push_back(pack({weights[0], weights[1], weights[2], 0}));
            f.owner_contacts.push_back(f.surface_patches[3 * i + 1]);
            f.owner_contacts.push_back(f.surface_patches[3 * i + 2]);
            avbd::float3 point{};
            for (unsigned k = 0; k < 3; ++k)
                point += f.mesh.nodes[slot.nodes[k]].position * weights[k];
            f.owner_contacts.push_back(pack({point.x, point.y, point.z, 0}));
            f.owner_materials.push_back(pack({.25f, 0, 0, 0}));
            f.owner_materials.push_back(pack({4 * weights[3] * weights[3], 0, 0, 0}));
        }
        if (c == 80) {
            if (op == 0)
                f.owner_samples[sample(0)].x = 2;
            if (op == 1)
                f.owner_samples[sample(0)].y = b;
            if (op == 2)
                f.owner_samples[sample(b + 1)].y = 0;
            f.error = op == 0 ? compute::unsupported_pair : compute::invalid_index;
        }
        if (c == 81) {
            if (op == 0)
                ++f.owner_metadata.x;
            if (op == 1)
                ++f.owner_metadata.y;
            if (op == 2)
                ++f.owner_metadata.w;
            f.error = compute::capacity_exceeded;
        }
        if (c == 82) {
            f.owner_materials[0].x = elastic_bits(op == 0 ? NAN : op == 1 ? -1.f : INFINITY);
            f.error = compute::invalid_elastic_state;
        }
        if (c == 83)
            f.surface_change = 1;
        if (c == 84)
            f.owner_metadata.z = f.error = 8;
        if (c == 85) {
            if (op == 0)
                f.owner_contacts[2].x = elastic_bits(-1);
            if (op == 1)
                f.owner_contacts[3].z = elastic_bits(2);
            if (op == 2)
                f.owner_contacts[4].w = 0;
            f.error = op == 2 ? compute::inconsistent_manifold : compute::invalid_elastic_state;
        }
        if (f.error)
            f.accepted = 0;
        return f;
    }
    if (c >= 40) {
        const unsigned base = c >= 74              ? c - 54
                              : c < 55             ? c - 15
                              : c >= 61 && c <= 64 ? 39
                              : c == 60            ? 32
                              : c == 68 || c == 72 ? 38
                              : c == 69 || c == 71 ? 34
                              : c == 70 || c == 73 ? 33
                                                   : 25;
        auto f = rigid_elastic_case(base, op);
        if (c == 66) {
            f.surfaces.resize(129, f.surfaces[0]);
            f.surface_patches.resize(3 * 129);
        }
        if (c >= 74) {
            for (auto position :
                 {avbd::float3{-1, -.5f, .53f}, avbd::float3{1, -.5f, .53f}, avbd::float3{0, .5f, .53f}}) {
                f.mesh.nodes.push_back({position, {}, .2f});
                f.nodes.push_back(pack({position.x, position.y, position.z, 5}));
                f.node_velocity.push_back({0, 0, 0, 0x73500000u ^ unsigned(f.nodes.size() - 1)});
            }
            f.mesh.edges.push_back({1, 3});
            f.elastic_meta.x = f.nodes.size();
            f.surfaces = {{1, {2, 3, 4}}};
            f.surface_patches = {pack({.15f, .35f, .5f, .3f}), pack({0, 0, 1, 0}), pack({.2f, 0, -.5f, 0})};
            f.surface_patches.back().w = 1;
        }
        f.dynamic_config = {unsigned(f.surfaces.size()), 4, 4, 4096, 4096};
        for (const auto &slot : f.surfaces)
            f.surface_definitions.push_back({slot.body, slot.nodes[0], slot.nodes[1], slot.nodes[2]});
        f.surface_metadata = {unsigned(f.bodies.size()), unsigned(f.surfaces.size()), 0,
                              unsigned(f.nodes.size())};
        if (c == 55)
            f.surface_definitions[0].x = f.bodies.size();
        if (c == 56)
            f.surface_definitions[0].y = f.nodes.size();
        if (c == 57)
            f.surface_definitions[0].z = f.surface_definitions[0].y;
        if (c == 58) {
            if (op == 0)
                ++f.surface_metadata.x;
            if (op == 1)
                ++f.surface_metadata.y;
            if (op == 2)
                ++f.surface_metadata.w;
        }
        if (c == 59)
            f.surface_metadata.z = 8;
        if (c >= 55 && c <= 59) {
            f.accepted = 0;
            f.error = c == 59 ? 8 : c == 58 && op == 1 ? 1 : 4;
        }
        if (c == 60) {
            f.surface_patches[2].w = 0;
            f.surface_patches[0].x = 0x7fc00011u;
            f.surface_definitions[0] = {~0u, ~0u, ~0u, ~0u};
        }
        if (c >= 61 && c <= 64) {
            if (c == 61)
                f.dynamic_config.max_body_contacts = 1;
            if (c == 62)
                f.dynamic_config.max_colors = 1;
            if (c == 63)
                f.dynamic_config.max_rounds = 1;
            if (c == 64)
                f.dynamic_config.max_visits = 1;
            f.error = compute::schedule_budget_exceeded;
            f.accepted = 0;
        }
        if (c == 65 || c == 66) {
            f.surface_metadata.y = c == 65 ? 0 : 1;
            for (unsigned i = f.surface_metadata.y; i < f.surfaces.size(); ++i) {
                f.surface_definitions[i] = {~0u, ~0u, ~0u, ~0u};
                f.surface_patches[3 * i].x = 0x7fc00011u;
                f.surface_patches[3 * i + 2].w = ~0u;
            }
        }
        if (c >= 67 && c <= 73) {
            f.surface_change = c - 66;
            if (c == 72)
                f.dynamic_config.max_body_contacts = 1;
            if (c == 73)
                f.dynamic_config.max_colors = 1;
            if (c == 69 || c >= 71) {
                if (f.steps > 2) {
                    f.accepted = 2;
                    f.error = c == 69 ? 4 : c == 71 ? 8 : compute::schedule_budget_exceeded;
                }
            }
        }
        return f;
    }
    RigidElasticCase f;
    f.world.timestep = .01;
    f.world.gravity_z = f.world.damping = 0;
    f.world.iterations = 8;
    f.world.max_step_halvings = 0;
    f.steps = op == 0 ? 1 : op == 1 ? 4 : 16;
    BodyDesc body;
    body.position = {0, 0, 2};
    body.density = 3;
    body.filter.mask = 0;
    f.bodies.push_back(body);
    f.mesh.nodes.push_back({body.position, {1, 0, 0}, 1});
    f.attachments.push_back({0, 0, {}});
    if (c == 0) {
        f.attachments.clear();
        f.world.gravity_z = -4;
    }
    if (c == 2) {
        f.bodies[0].density = op == 0 ? .01f : op == 1 ? 1.f : 100.f;
        f.outer = 128;
    }
    if (c == 3) {
        f.bodies[0].rotation = avbd::normalize(avbd::quat{.1f, .2f, -.1f, .95f});
        f.bodies[0].angular_velocity = {.05f, -.1f, .08f};
        f.attachments[0].local = {.35f, .2f, .1f};
        f.mesh.nodes[0].position =
            f.bodies[0].position + avbd::rotate(f.bodies[0].rotation, f.attachments[0].local);
        f.mesh.nodes[0].velocity = {0, .2f, .1f};
    }
    if (c == 4 || c == 5) {
        f.bodies[0].motion = c == 4 ? Motion::fixed : Motion::kinematic;
        f.bodies[0].velocity = c == 5 ? avbd::float3{.1f, 0, 0} : avbd::float3{};
        f.mesh.nodes[0].velocity = {};
        f.world.gravity_z = -1;
    }
    if (c == 6 || c == 7 || c == 11) {
        f.world.gravity_z = -4;
        f.world.damping = .8f;
        f.world.timestep = 1.0 / 120;
        f.mesh.nodes = {{{0, 0, 3}, {}, 0}, {{0, 0, 2}, {}, .1f}};
        f.mesh.edges = {{0, 1}};
        f.mesh.edge_compliance = .002f;
        f.attachments[0].node = 1;
        if (c == 6)
            f.steps = op == 0 ? 1 : op == 1 ? 30 : 120;
        if (c == 7) {
            f.mesh.nodes.clear();
            f.mesh.edges.clear();
            for (unsigned i = 0; i < 129; ++i) {
                f.mesh.nodes.push_back({{0, 0, 3 - float(i) / 128}, {}, i ? .001f : 0});
                if (i)
                    f.mesh.edges.push_back({i - 1, i});
            }
            f.mesh.edge_compliance = .00001f;
            f.attachments[0].node = 128;
        }
        if (c == 11)
            f.inject = 1;
    }
    if (c == 8) {
        f.bodies.clear();
        f.mesh.nodes.clear();
        f.attachments.clear();
        for (unsigned i = 0; i < 129; ++i) {
            body.position = {float(i) * 2, 0, 2};
            body.density = 1 + float(i % 3);
            f.bodies.push_back(body);
            f.mesh.nodes.push_back({body.position, {0, .1f, 0}, 1});
            f.attachments.push_back({i, i, {}});
        }
        f.steps = op == 0 ? 1 : op == 1 ? 2 : 8;
    }
    if (c == 9) {
        f.bodies[0].position = {-.5f, 0, 2};
        body.position = {.5f, 0, 2};
        body.density = 2;
        f.bodies.push_back(body);
        f.attachments = {{0, 0, {.5f, 0, 0}}, {1, 0, {-.5f, 0, 0}}};
        f.mesh.nodes[0].velocity = {0, .1f, 0};
        f.outer = 64;
    }
    if (c == 15)
        f.outer = op == 0 ? 1 : op == 1 ? 8 : 32;
    if (c == 16)
        f.inject = op == 1 ? 2 : 3;
    if (c == 17) {
        f.assembly_only = true;
        f.steps = 0;
        f.bodies[0].position = {.2f, -.3f, 2};
        f.bodies[0].rotation =
            op ? avbd::normalize(avbd::quat{.2f, -.1f, .3f, op == 2 ? -.9f : .9f}) : avbd::quat{0, 0, 0, 1};
        f.mesh.nodes.clear();
        f.attachments.clear();
        for (unsigned i = 0; i < 3; ++i) {
            avbd::float3 local{float(i) * .1f, .2f - float(i) * .2f, -.1f};
            const auto point = f.bodies[0].position + avbd::rotate(f.bodies[0].rotation, local);
            f.mesh.nodes.push_back(
                {point + avbd::float3{.03f, -.02f * float(i + 1), .01f}, {}, .3f + float(i)});
            f.attachments.push_back({0, i, local});
        }
    }
    if (c >= 18 && c <= 24) {
        f.bodies.clear();
        body.position = {0, 0, 0};
        body.motion = Motion::fixed;
        f.bodies.push_back(body);
        body.motion = Motion::dynamic;
        body.position = {0, 0, .99f};
        body.density = 3;
        f.bodies.push_back(body);
        if (c != 19) {
            body.position.x = 1;
            body.density = 2;
            f.bodies.push_back(body);
            f.joint_edges.push_back({1, 2, 1, 0});
            f.joint_definitions = {pack({.5f, 0, 0, 200}), pack({-.5f, 0, 0, 0}), pack({12, INFINITY, 0, 0})};
        }
        const unsigned attached = f.bodies.size() - 1;
        f.mesh.nodes = {{{float(attached - 1), 0, 2}, {}, 0}, {f.bodies[attached].position, {}, .1f}};
        f.mesh.edges = {{0, 1}};
        f.mesh.edge_compliance = .002f;
        f.attachments = {{attached, 1, {}}};
        f.world.gravity_z = -4;
        f.world.damping = .1f;
        if (c != 18) {
            f.contact_cache.resize(11);
            f.contact_cache[0] = {0, 1, 1, 1};
            f.contact_cache[1] = {0, 1, 1, 1};
            f.contact_cache[2] = cache_pack({0, 0, .5f}, 1);
            f.contact_cache[3] = cache_pack({0, 0, -.5f}, 1);
            f.contact_cache[4] = cache_pack({0, 0, .5f});
            f.contact_cache[5] = cache_pack({0, 0, -.5f});
            f.contact_cache[6] = cache_pack({0, 0, -1});
            f.contact_cache[7] = cache_pack({0, -1, 0});
            f.contact_cache[10] = pack({.5f, .01f, 0, 0});
        }
        if (c == 21)
            f.inject = 1;
    }
    if (c == 24) {
        const auto bodies = f.bodies;
        const auto mesh = f.mesh;
        const auto cache = f.contact_cache;
        const auto definitions = f.joint_definitions;
        f.bodies.clear();
        f.mesh.nodes.clear();
        f.mesh.edges.clear();
        f.attachments.clear();
        f.joint_edges.clear();
        f.joint_definitions.clear();
        f.contact_cache.clear();
        for (unsigned group = 0; group < 65; ++group) {
            const unsigned b = 3 * group, node = 2 * group;
            const float offset = 4.f * group;
            for (auto body : bodies) {
                body.position.x += offset;
                f.bodies.push_back(body);
            }
            for (auto p : mesh.nodes) {
                p.position.x += offset;
                f.mesh.nodes.push_back(p);
            }
            f.mesh.edges.push_back({node, node + 1});
            f.attachments.push_back({b + 2, node + 1, {}});
            f.joint_edges.push_back({b + 1, b + 2, 1, 0});
            f.joint_definitions.insert(f.joint_definitions.end(), definitions.begin(), definitions.end());
            auto records = cache;
            records[0] = {b, b + 1, 1, 1};
            records[1] = {b, b + 1, 1, 1};
            for (unsigned i = 2; i <= 3; ++i) {
                auto p = unpack(records[i]);
                p[0] += offset;
                records[i] = pack(p);
            }
            f.contact_cache.insert(f.contact_cache.end(), records.begin(), records.end());
        }
        f.steps = op == 0 ? 1 : op == 1 ? 2 : 8;
    }
    if (c >= 25) {
        f.bodies.clear();
        f.mesh = {};
        f.attachments.clear();
        f.outer = c == 37 && op < 2 ? 1 : 64;
        const unsigned count = c == 33 ? 129 : 1;
        for (unsigned i = 0; i < count; ++i) {
            body = {};
            body.filter.mask = 0;
            body.shape = Shape::sphere;
            body.size = {1, 1, 1};
            body.density = 3;
            body.position = {float(i) * 2, 0, 1.5f};
            body.velocity = {0, 0, -.2f};
            avbd::float3 local{0, 0, -.5f};
            float radius = .5f;
            if (c == 28 || c == 30) {
                body.shape = Shape::box;
                local = {.25f, 0, -.5f};
                radius = 0;
            }
            if (c == 27 || (c == 32 && op < 2)) {
                body.motion = Motion::fixed;
                body.velocity = {};
            }
            if (c == 29 || c == 30)
                body.velocity.x = .2f;
            if (c == 31)
                body.position.z += .1f, body.velocity.z = .2f;
            f.bodies.push_back(body);
            unsigned base = f.mesh.nodes.size();
            const float mass = c == 26 || (c == 32 && op == 0) ? 0 : 1;
            avbd::float3 velocity = c == 27 ? avbd::float3{0, 0, .2f} : avbd::float3{};
            // Barycentric contact point is (x + local.x, 0, 1).
            f.mesh.nodes.push_back({{body.position.x + local.x - .5f, -.5f, 1}, velocity, mass});
            f.mesh.nodes.push_back({{body.position.x + local.x + .5f, -.5f, 1}, velocity, mass ? 2.f : 0.f});
            f.mesh.nodes.push_back({{body.position.x + local.x, .5f, 1}, velocity, mass ? .5f : 0.f});
            f.surfaces.push_back({i, {base, base + 1, base + 2}});
            f.surface_patches.push_back(pack({.25f, .25f, .5f, c == 29 || c == 30 ? .5f : 0}));
            f.surface_patches.push_back(pack({0, 0, 1, radius}));
            f.surface_patches.push_back(pack({local.x, local.y, local.z, 0}));
            f.surface_patches.back().w = c == 32 && op > 0 ? 0 : 1;
        }
        if (c == 32 && op == 2)
            f.surface_patches[0].x = 0x7fc00011u;
        if (c == 34 || c == 36) {
            body = {};
            body.filter.mask = 0;
            body.motion = Motion::fixed;
            body.position = f.mesh.nodes[0].position;
            f.bodies.push_back(body);
            f.attachments.push_back({1, 0, {}});
            f.mesh.edges = {{0, 1}, {1, 2}, {2, 0}};
            f.mesh.edge_compliance = .001f;
            f.world.gravity_z = -1;
        }
        if (c == 35) {
            if (op == 0)
                f.surface_patches[0].x = 0x7fc00011u;
            if (op == 1)
                f.surface_patches[1].w = elastic_bits(-.5f);
            if (op == 2)
                f.surface_patches[2].w = 2;
        }
        if (c == 36)
            f.inject = 1;
        if (c == 38 || c == 39) {
            body = f.bodies[0];
            body.size = c == 38 ? avbd::float3{.2f, .2f, .2f} : avbd::float3{.8f, .8f, .4f};
            body.shape = c == 38 ? Shape::sphere : Shape::box;
            body.position = {c == 38 ? -.2f : 0, 0, c == 38 ? 1.1f : 1.2f};
            f.bodies = {body};
            if (c == 38) {
                body.position.x = .2f;
                f.bodies.push_back(body);
            }
            f.mesh.nodes = {{{-.5f, -.5f, 1}, {}, 1}, {{.5f, -.5f, 1}, {}, 2}, {{0, .5f, 1}, {}, .5f}};
            f.surfaces = {{0, {0, 1, 2}}, {c == 38 ? 1u : 0u, {0, 1, 2}}};
            f.surface_patches.clear();
            for (unsigned i = 0; i < 2; ++i) {
                f.surface_patches.push_back(pack({i ? .05f : .45f, i ? .45f : .05f, .5f, 0}));
                f.surface_patches.push_back(pack({0, 0, 1, c == 38 ? .1f : 0}));
                auto local = pack({c == 38 ? 0.f : i ? .2f : -.2f, 0, c == 38 ? -.1f : -.2f, 0});
                local.w = 1;
                f.surface_patches.push_back(local);
            }
        }
    }
    f.joint_count = f.joint_edges.size();
    f.contact_count = f.contact_cache.size() / 11;
    f.joint_edges.resize(std::max(1u, f.joint_count));
    f.joint_definitions.resize(3 * f.joint_edges.size());
    f.contact_cache.resize(11 * std::max(1u, f.contact_count));
    f.joint_settings = pack({.85f, 10000, 100, .999f});
    f.contact_settings = pack({.85f, 10000, .999f, 1e-5f});
    f.accepted = f.steps;
    if (c == 35)
        f.error = compute::invalid_elastic_state, f.accepted = 0;
    if (c == 37 && op < 2)
        f.error = compute::interface_residual_exceeded, f.accepted = 0;
    if (c == 10)
        f.error = compute::rigid_step_exceeded, f.accepted = 0;
    if (c == 12)
        f.error = op == 2 ? compute::invalid_rigid_state : compute::invalid_elastic_state, f.accepted = 0;
    if (c == 13)
        f.error = compute::invalid_elastic_state, f.accepted = 0;
    if (c == 14)
        f.error = compute::invalid_rigid_state, f.accepted = 0;
    if (c == 15 && op < 2)
        f.error = compute::interface_residual_exceeded, f.accepted = 0;
    if (f.inject && f.steps > 2) {
        f.accepted = 2;
        f.error = (c == 11 || c == 21 || c == 36) ? compute::elastic_step_exceeded : 8;
    }
    if (c == 22) {
        f.joint_edges[0].z = 0;
        f.error = 4;
        f.accepted = 0;
    }
    if (c == 23) {
        f.contact_cache[6].z = elastic_bits(-2);
        f.error = 8192;
        f.accepted = 0;
    }
    PhysicsWorld initial(f.world);
    const unsigned n = f.bodies.size();
    f.pose.resize(2 * n);
    f.velocity.resize(3 * n);
    f.properties.resize(n);
    for (unsigned i = 0; i < n; ++i) {
        auto id = initial.create_body(f.bodies[i]);
        const auto s = initial.state(id);
        f.pose[i] = pack({s.position.x, s.position.y, s.position.z, 0});
        f.pose[n + i] = pack({s.rotation.x, s.rotation.y, s.rotation.z, s.rotation.w});
        f.velocity[i] = pack({s.velocity.x, s.velocity.y, s.velocity.z, 0});
        f.velocity[i].w = f.bodies[i].motion == Motion::dynamic     ? 1
                          : f.bodies[i].motion == Motion::kinematic ? 2
                                                                    : 0;
        f.velocity[n + i] = pack({s.angular_velocity.x, s.angular_velocity.y, s.angular_velocity.z, 0});
        f.properties[i] = pack({s.mass, s.inertia.x, s.inertia.y, s.inertia.z});
    }
    for (unsigned i = 0; i < f.mesh.nodes.size(); ++i) {
        const auto &v = f.mesh.nodes[i];
        f.nodes.push_back(pack({v.position.x, v.position.y, v.position.z, v.mass ? 1 / v.mass : 0}));
        f.node_velocity.push_back(pack({v.velocity.x, v.velocity.y, v.velocity.z, 0}));
        f.node_velocity.back().w = 0x73500000u ^ i;
    }
    const float dt = float(f.world.timestep);
    f.rigid_settings[0] = pack({dt, 0, 0, f.world.gravity_z});
    f.rigid_settings[1] = pack({.5f, 1e-7f, c == 10 ? .1f : 100.f, 100});
    f.primal_settings = pack({dt, 2, .5f, 1e-5f});
    f.elastic_settings[0] = pack({dt, 0, 0, f.world.gravity_z});
    f.elastic_settings[1] = pack({f.world.damping, 100, 1, 0});
    f.interface_settings = pack({dt, c == 15 ? (op < 2 ? 1e-8f : 1e-4f) : 0, 0, 0});
    if (c == 37)
        f.interface_settings.y = elastic_bits(op < 2 ? 1e-8f : 1e-4f);
    f.rigid_meta = {n, 0, 0, 0x12345678};
    f.elastic_meta = {unsigned(f.nodes.size()), 0, 0, 0x11223344};
    if (c == 12) {
        if (op == 0)
            f.elastic_settings[0].x = elastic_bits(dt * 2);
        if (op == 1)
            f.interface_settings.x = elastic_bits(dt * 2);
        if (op == 2)
            f.primal_settings.x = elastic_bits(dt * 2);
    }
    if (c == 13) {
        f.nodes[0].w = 0;
        if (op == 1)
            f.node_velocity[0].x = 0; // Valid fixed node; the attachment itself must reject it.
    }
    if (c == 14)
        f.pose[n].w = elastic_bits(2);
    return f;
}
struct RigidElasticReference {
    std::vector<Record> pose, velocity, nodes, node_velocity, forces, joint_history, contact_cache,
        surface_history;
};
// Explicit-patch oracle: uses the actual CPU force and staged solvers, without
// asking broadphase to choose a different triangle witness from the GPU fixture.
inline void surface_reference_steps(physics::PhysicsWorld &world, const std::vector<physics::BodyId> &bodies,
                                    physics::DeformableDomain &mesh,
                                    const std::vector<physics::AttachmentPenalty *> &attachments,
                                    const physics::compute::ElasticSolve &elastic,
                                    const RigidElasticCase &input, RigidElasticReference &out) {
    using namespace physics;
    auto f = input;
    auto &solver = world.reference_solver();
    AvbdStages rigid(solver);
    RigidBroadphase broadphase;
    broadphase.set_filter_lookup([](const avbd::Rigid *) {
        CollisionFilter filter;
        filter.mask = 0;
        return filter;
    });
    std::vector<SurfaceContactPenalty *> patches;
    std::vector<bool> enabled;
    out.surface_history.resize(2 * f.surfaces.size());
    const auto configure_patches = [&] {
        for (auto *force : patches)
            delete force;
        patches.clear();
        enabled.clear();
        for (unsigned i = 0; i < f.surfaces.size(); ++i) {
            auto &body = world.reference_body(bodies[f.surfaces[i].body]);
            auto *force = new SurfaceContactPenalty(&solver, &body);
            patches.push_back(force);
            auto w = unpack(f.surface_patches[3 * i]), plane = unpack(f.surface_patches[3 * i + 1]),
                 local = unpack(f.surface_patches[3 * i + 2]);
            float inverse_mass = 0;
            for (unsigned k = 0; k < 3; ++k)
                inverse_mass += mesh.nodes()[f.surfaces[i].nodes[k]].inverse_mass * w[k] * w[k];
            bool active = (!f.dynamic_config.capacity || i < f.surface_metadata.y) &&
                          f.surface_patches[3 * i + 2].w == 1 && (body.mass > 0 || inverse_mass > 0);
            enabled.push_back(active);
            if (!active)
                continue;
            float mass = inverse_mass > 0 ? 1 / inverse_mass : body.mass;
            if (body.mass > 0 && inverse_mass > 0)
                mass = std::sqrt(mass * body.mass);
            force->penalty = mass / (solver.dt * solver.dt);
            force->normal = {plane[0], plane[1], plane[2]};
            force->radius = plane[3];
            force->local_point = {local[0], local[1], local[2]};
            force->friction = w[3];
        }
    };
    const auto point = [&](unsigned i) {
        avbd::float3 p{};
        auto weights = unpack(f.surface_patches[3 * i]);
        for (unsigned k = 0; k < 3; ++k)
            p += mesh.nodes()[f.surfaces[i].nodes[k]].position * weights[k];
        return p;
    };
    const auto order_surfaces = [&] {
        std::vector<unsigned> surface_order;
        if (f.dynamic_config.capacity) {
            IncidenceCase graph;
            graph.nodes = f.nodes.size();
            graph.count = f.surface_metadata.y;
            graph.config = {graph.nodes, f.dynamic_config.capacity, f.dynamic_config.max_colors,
                            f.dynamic_config.max_rounds, f.dynamic_config.max_visits};
            for (const auto &node : f.mesh.nodes)
                graph.vertices.push_back({node.mass > 0 ? 1u : 0u, 0, 0, 0});
            for (unsigned i = 0; i < f.surfaces.size(); ++i) {
                const auto &nodes = f.surfaces[i].nodes;
                graph.topology.push_back(i < graph.count && f.surface_patches[3 * i + 2].w == 1
                                             ? Record{nodes[0], nodes[1], nodes[2], ~0u}
                                             : Record{~0u, ~0u, ~0u, ~0u});
            }
            const auto schedule = incidence_reference(graph);
            for (unsigned color = 0; color < schedule.color_count; ++color)
                for (unsigned i = 0; i < graph.count; ++i)
                    if (schedule.colors[i].x == color)
                        surface_order.push_back(i);
        } else
            for (const auto &batch : elastic.surface_colors())
                surface_order.insert(surface_order.end(), batch.begin(), batch.end());
        return surface_order;
    };
    std::vector<NodeTarget> targets;
    std::vector<SurfaceTarget> contacts;
    for (unsigned step = 0; step < f.accepted; ++step) {
        if (f.surface_change == 1)
            f.surface_metadata.y = step % 2 ? 1 : 0;
        if (f.surface_change == 4)
            f.surface_metadata.y = step % 3 == 0 ? 0 : step % 3 == 1 ? f.surfaces.size() : 1;
        if (f.surface_change == 2)
            for (auto &slot : f.surfaces) {
                slot.body = 1 - slot.body;
                const auto nodes = slot.nodes;
                slot.nodes = {nodes[1], nodes[2], nodes[0]};
            }
        configure_patches();
        const auto surface_order = order_surfaces();
        std::vector<avbd::float3> attachment_duals(attachments.size());
        for (unsigned i = 0; i < patches.size(); ++i) {
            auto &p = *patches[i];
            p.dual = 0;
            p.tangent_dual = {};
            if (enabled[i])
                p.initial_surface = point(i);
        }
        std::vector<avbd::float3> external;
        for (auto packed : f.node_forces) {
            const auto force = unpack(packed);
            external.push_back({force[0], force[1], force[2]});
        }
        mesh.predict(solver.dt, solver.gravity, external.empty() ? nullptr : &external);
        rigid.begin(&broadphase);
        for (unsigned outer = 0; outer < f.outer; ++outer) {
            for (unsigned i = 0; i < attachments.size(); ++i)
                attachments[i]->rA = mesh.nodes()[f.attachments[i].node].position - attachment_duals[i];
            for (unsigned i = 0; i < patches.size(); ++i)
                if (enabled[i])
                    patches[i]->surface = point(i);
            for (int inner = 0; inner < solver.iterations; ++inner) {
                rigid.primal();
                rigid.dual();
            }
            targets.clear();
            contacts.clear();
            for (const auto &batch : elastic.target_colors())
                for (auto i : batch) {
                    const auto *a = attachments[i];
                    auto anchor = a->bodyB->positionLin + avbd::rotate(a->bodyB->positionAng, a->rB);
                    targets.push_back({f.attachments[i].node, anchor + attachment_duals[i], a->stiffnessLin});
                }
            for (auto i : surface_order) {
                if (!enabled[i])
                    continue;
                const auto &p = *patches[i];
                const auto w = unpack(f.surface_patches[3 * i]);
                contacts.push_back({f.surfaces[i].nodes,
                                    {w[0], w[1], w[2]},
                                    p.normal,
                                    p.plane_limit() + p.dual,
                                    p.penalty,
                                    0,
                                    p.initial_surface + p.rigid_displacement() + p.tangent_dual,
                                    p.friction_bound() * p.penalty * solver.dt * solver.dt,
                                    {}});
            }
            mesh.solve(solver.dt, solver.iterations, targets, contacts);
            for (unsigned i = 0; i < attachments.size(); ++i) {
                const auto *a = attachments[i];
                attachment_duals[i] += a->bodyB->positionLin + avbd::rotate(a->bodyB->positionAng, a->rB) -
                                       mesh.nodes()[f.attachments[i].node].position;
            }
            for (unsigned i = 0; i < patches.size(); ++i)
                if (enabled[i]) {
                    auto &p = *patches[i];
                    const auto current = point(i);
                    p.dual = std::min(0.f, p.dual + p.gap(current));
                    p.tangent_dual = friction_disk(p.tangent_dual + p.slip(current), p.friction_bound());
                }
        }
        rigid.finish();
        mesh.finish(solver.dt, f.world.damping);
        for (const auto id : bodies) {
            auto &b = world.reference_body(id);
            if (b.mass > 0) {
                b.velocityLin = b.velocityLin * std::exp(-f.world.damping * solver.dt);
                b.velocityAng = b.velocityAng * std::exp(-f.world.damping * solver.dt);
            }
        }
    }
    for (unsigned i = 0; i < patches.size(); ++i)
        if (enabled[i]) {
            const auto &p = *patches[i];
            out.surface_history[2 * i] = pack({p.dual, p.tangent_dual.x, p.tangent_dual.y, p.tangent_dual.z});
            out.surface_history[2 * i + 1] = {elastic_bits(p.penalty), elastic_bits(solver.dt * solver.dt), 1,
                                              0};
        }
}
inline RigidElasticReference rigid_elastic_reference(const RigidElasticCase &f,
                                                     const physics::compute::ElasticSolve &elastic) {
    using namespace physics;
    RigidElasticReference out{f.pose, f.velocity, f.nodes, f.node_velocity, {}};
    out.joint_history.resize(5 * f.joint_edges.size());
    out.contact_cache = f.contact_cache;
    PhysicsWorld world(f.world);
    world.set_coupling_iterations(f.outer, 0);
    world.register_reference_history<ContactReferenceForce>(
        [](auto &force) {
            return save_fields(force.contacts, force.basis, force.numContacts, force.friction);
        },
        [](const auto &force) {
            const auto &c = force.contacts[0];
            return force.numContacts == 1 &&
                   finite_histories(c.rA, c.rB, c.C0, c.lambda, c.penalty, force.friction);
        });
    std::vector<BodyId> bodies;
    for (const auto &b : f.bodies)
        bodies.push_back(world.create_body(b));
    std::vector<avbd::Joint *> joints;
    std::vector<ContactReferenceForce *> contacts;
    if (f.accepted) {
        for (unsigned i = 0; i < f.joint_count; ++i) {
            auto e = f.joint_edges[i];
            auto a = unpack(f.joint_definitions[3 * i]), b = unpack(f.joint_definitions[3 * i + 1]);
            // Register through the common API, then retain the reference force for history comparison.
            world.create_joint(
                {bodies[e.x], bodies[e.y], {a[0], a[1], a[2]}, {b[0], b[1], b[2]}, a[3], b[3]});
            joints.push_back(static_cast<avbd::Joint *>(world.reference_solver().forces));
        }
        for (unsigned i = 0; i < f.contact_count; ++i) {
            auto e = f.contact_cache[11 * i + 1];
            contacts.push_back(new ContactReferenceForce(
                &world.reference_solver(), &world.reference_body(bodies[e.x]),
                &world.reference_body(bodies[e.y]), &f.contact_cache[11 * i], 1e-5f, false));
        }
        if (f.joint_count || f.contact_count) {
            ScheduleCase graph;
            graph.count = bodies.size();
            graph.config = {unsigned(bodies.size()), std::max(1u, f.joint_count + f.contact_count), 4, 64};
            graph.vertices.resize(bodies.size());
            for (unsigned i = 0; i < bodies.size(); ++i)
                graph.vertices[i].x = world.state(bodies[i]).mass > 0 ? 1 : 0;
            graph.edges.assign(f.joint_edges.begin(), f.joint_edges.begin() + f.joint_count);
            for (unsigned i = 0; i < f.contact_count; ++i)
                graph.edges.push_back(f.contact_cache[11 * i + 1]);
            graph.edge_count = graph.edges.size();
            auto colors = schedule_reference(graph).colors;
            std::vector<unsigned> order(bodies.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](auto a, auto b) { return colors[a].x < colors[b].x; });
            world.reference_solver().bodies = &world.reference_body(bodies[order[0]]);
            for (unsigned i = 0; i < order.size(); ++i)
                world.reference_body(bodies[order[i]]).next =
                    i + 1 < order.size() ? &world.reference_body(bodies[order[i + 1]]) : nullptr;
        }
    }
    auto mesh = f.mesh;
    mesh.edges.clear();
    mesh.tetrahedra.clear();
    mesh.edge_compliances.clear();
    mesh.volume_compliances.clear();
    for (const auto &batch : elastic.edge_colors())
        for (auto id : batch) {
            mesh.edges.push_back(f.mesh.edges[id]);
            if (!f.mesh.edge_compliances.empty())
                mesh.edge_compliances.push_back(f.mesh.edge_compliances[id]);
        }
    for (const auto &batch : elastic.tet_colors())
        for (auto id : batch) {
            mesh.tetrahedra.push_back(f.mesh.tetrahedra[id]);
            if (!f.mesh.volume_compliances.empty())
                mesh.volume_compliances.push_back(f.mesh.volume_compliances[id]);
        }
    auto mesh_id = world.create_deformable(mesh);
    std::vector<AttachmentPenalty *> attachment_forces;
    for (const auto &a : f.attachments) {
        world.attach(mesh_id, a.node, bodies[a.body], a.local);
        attachment_forces.push_back(static_cast<AttachmentPenalty *>(world.reference_solver().forces));
    }
    std::unique_ptr<DeformableDomain> surface_domain;
    if (!f.surfaces.empty()) {
        surface_domain = std::make_unique<DeformableDomain>(mesh);
        out.surface_history.resize(2 * f.surfaces.size());
        if (f.accepted)
            surface_reference_steps(world, bodies, *surface_domain, attachment_forces, elastic, f, out);
    }
    if (f.assembly_only) {
        const unsigned n = bodies.size();
        out.forces.resize(7 * n);
        for (unsigned i = 0; i < n; ++i) {
            avbd::float3x3 lin{}, ang{}, cross{};
            avbd::float3 gl{}, ga{};
            auto &body = world.reference_body(bodies[i]);
            for (const auto &a : f.attachments)
                if (a.body == i) {
                    const auto &node = f.mesh.nodes[a.node];
                    float rho = (body.mass > 0 ? std::sqrt(body.mass * node.mass) : node.mass) /
                                float(f.world.timestep * f.world.timestep);
                    AttachmentPenalty penalty(&world.reference_solver(), &body, a.local, rho);
                    penalty.rA = node.position;
                    penalty.initialize();
                    penalty.updatePrimal(&body, 0, lin, ang, cross, gl, ga);
                }
            float values[28]{};
            unsigned at = 0;
            for (unsigned row = 0; row < 6; ++row)
                for (unsigned col = 0; col <= row; ++col)
                    values[at++] = row < 3   ? lin[row][col]
                                   : col < 3 ? cross[row - 3][col]
                                             : ang[row - 3][col - 3];
            for (unsigned k = 0; k < 3; ++k) {
                values[21 + k] = gl[k];
                values[24 + k] = ga[k];
            }
            for (unsigned k = 0; k < 7; ++k)
                out.forces[k * n + i] =
                    pack({values[4 * k], values[4 * k + 1], values[4 * k + 2], values[4 * k + 3]});
        }
        return out;
    }
    for (unsigned step = 0; !surface_domain && step < f.accepted; ++step) {
        world.step();
        if (!f.attachments.empty() && world.coupling_iterations_used() != int(f.outer))
            throw std::runtime_error("CPU coupled reference did not execute its fixed outer budget");
    }
    if (!f.accepted)
        return out;
    for (unsigned i = 0; i < bodies.size(); ++i) {
        const auto s = world.state(bodies[i]);
        const auto previous = world.reference_body(bodies[i]).prevVelocityLin;
        out.pose[i] = pack({s.position.x, s.position.y, s.position.z, 0});
        out.pose[bodies.size() + i] = pack({s.rotation.x, s.rotation.y, s.rotation.z, s.rotation.w});
        out.velocity[i] = pack({s.velocity.x, s.velocity.y, s.velocity.z, 0});
        out.velocity[i].w = f.velocity[i].w;
        out.velocity[bodies.size() + i] =
            pack({s.angular_velocity.x, s.angular_velocity.y, s.angular_velocity.z, 0});
        out.velocity[2 * bodies.size() + i] = pack({previous.x, previous.y, previous.z, 0});
    }
    for (unsigned i = 0; i < joints.size(); ++i) {
        auto *j = joints[i];
        auto e = f.joint_edges[i];
        out.joint_history[5 * i] = {e.z, e.x, e.y, j->broken ? 1u : 0u};
        avbd::float3 values[] = {j->lambdaLin, j->lambdaAng, j->penaltyLin, j->penaltyAng};
        for (unsigned k = 0; k < 4; ++k)
            out.joint_history[5 * i + 1 + k] = cache_pack(values[k]);
    }
    for (unsigned i = 0; i < contacts.size(); ++i) {
        auto &c = contacts[i]->contacts[0];
        out.contact_cache[11 * i + 7].w = c.stick ? 1 : 0;
        out.contact_cache[11 * i + 8] = cache_pack(c.lambda);
        out.contact_cache[11 * i + 9] = cache_pack(c.penalty);
    }
    const auto &nodes = surface_domain ? surface_domain->nodes() : world.deformable(mesh_id).nodes();
    for (unsigned i = 0; i < nodes.size(); ++i) {
        const auto &v = nodes[i];
        out.nodes[i] = pack({v.position.x, v.position.y, v.position.z, v.inverse_mass});
        out.node_velocity[i] = pack({v.velocity.x, v.velocity.y, v.velocity.z, 0});
        out.node_velocity[i].w = f.node_velocity[i].w;
    }
    return out;
}
} // namespace fidgets::tests
