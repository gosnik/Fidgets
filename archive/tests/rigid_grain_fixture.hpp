#pragma once
#include "dem_rigid_fixture.hpp"
#include "physics_engine/compute/rigid_grain_step.hpp"
namespace fidgets::tests {
constexpr unsigned rigid_grain_case_count = 60;
struct RigidGrainCase {
    DemRigidCase data;
    physics::compute::RigidGrainConfig config;
    std::vector<Record> edges, definitions, cache, external;
    Record joint_meta, contact_meta, primal, joint_settings, contact_settings;
    std::array<std::vector<Record>, 7> expected;
    physics::compute::RigidGrainElasticConfig elastic_config;
    std::vector<Record> node_positions, node_velocities, node_forces, node_stability;
    std::array<Record, 2> elastic_settings;
    Record elastic_metadata, interface_settings;
    bool mixed = false;
    unsigned steps = 1, error = 0, late = 0;
    bool repeat = false, seed = false, retry = false, conserves = false;
};
// CPU PhysicsWorld is the trajectory oracle, including kinematic ordering,
// DEM reactions, AVBD joints, gravity and damping. No GPU result feeds it.
inline RigidGrainCase rigid_grain_case(unsigned c, unsigned op) {
    using namespace physics;
    using avbd::float3;
    RigidGrainCase f;
    const unsigned scenario = c;
    if (c >= 42)
        c = c >= 54 ? 1 : 2;
    const unsigned source = c == 0                         ? 0
                            : c == 2 || c == 32            ? 7
                            : c == 3                       ? 8
                            : c == 4                       ? 9
                            : c == 8                       ? 16
                            : c == 9 || c == 10 || c == 26 ? 12
                                                           : 6;
    auto &d = f.data;
    d = dem_rigid_case(source, op);
    const unsigned n = d.config.grains;
    unsigned m = d.config.bodies;
    f.steps = op == 0 ? 1 : op == 1 ? 4 : 16;
    f.repeat = c == 11 || c == 21 || c == 24;
    f.seed = c >= 12 && c <= 15 || c == 20 || c == 21 || c >= 23 && c <= 25;
    f.retry = c == 20;
    f.late = c >= 12 && c <= 15 ? c - 11 : c == 20 ? 1 : c == 23 ? 4 : c == 25 ? 2 : 0;
    f.error = f.late && !f.retry ? 8u : c == 16 || c == 17 ? 4194304u : c == 18 ? 4u : c == 19 ? 32768u : 0u;
    if (c == 26 || c == 27)
        f.error = 8388608;
    if (c == 28 || c == 30)
        f.error = 4194304;
    if (c == 29)
        f.error = 8192;
    if (f.error || f.retry)
        f.steps = 1;
    if (c == 1 || c >= 11) {
        d.grain_meta.x = d.body_meta.x = 1;
        // Isolated pair around the origin permits a strict momentum check.
        for (auto &v : d.velocities)
            v.x = v.y = v.z = 0;
        for (unsigned i = 0; i < n; ++i)
            for (unsigned k = 0; k < 2; ++k)
                d.motion[2 * i + k].x = d.motion[2 * i + k].y = d.motion[2 * i + k].z = 0;
        f.conserves = c == 1 || c == 11 || c == 20 || c == 21 || c == 32;
    }
    if (c == 5) {
        d.grain_settings[0].x = d.body_settings[0].x = pack({.01f, 0, 0, 0}).x;
        d.grain_settings[0].w = d.body_settings[0].w = pack({-4, 0, 0, 0}).x;
        d.grain_settings[1].x = pack({.7f, 0, 0, 0}).x;
        for (auto &v : d.grain_filters)
            v.y = 0;
    }
    if (c == 6) {
        d.body_meta.x = 0;
        for (unsigned i = 0; i < n; ++i) {
            d.grain_filters[i] = {1, 1, 0, 0};
            if (i % 2) {
                d.spheres[i] = d.spheres[i - 1];
                d.spheres[i].x = pack({unpack(d.spheres[i])[0] + .39f, 0, 0, 0}).x;
            }
        }
    }
    if (c == 7)
        d.grain_meta.x = 0;
    f.edges.resize(1);
    f.definitions.resize(3);
    f.cache.resize(11);
    unsigned joints = 0;
    if (c == 9 || c == 10 || c == 18) {
        if (c == 9 || c == 10) {
            // Append a hidden fixed spring anchor without changing the plate.
            auto poses = d.poses, velocities = d.velocities;
            m = 2;
            d.poses.assign(2 * m, {});
            d.velocities.assign(3 * m, {});
            for (unsigned k = 0; k < 2; ++k)
                d.poses[k * m] = poses[k];
            for (unsigned k = 0; k < 3; ++k)
                d.velocities[k * m] = velocities[k];
            d.poses[m + 1] = pack({0, 0, 0, 1});
            d.properties.resize(m, pack({0, 1, 1, 1}));
            d.shapes.resize(m, pack({1, 1, 1, 0}));
            d.shapes[1].w = 2;
            d.body_ids.resize(m, {0xf0000002u, 1, 0, 0});
            d.body_filters.resize(m, {});
            d.body_materials.resize(m, pack({.6f, 0, 0, 0}));
            d.body_meta.x = m;
            if (c == 10)
                d.grain_meta.x = 0;
            d.grain_settings[0].w = d.body_settings[0].w = pack({-4, 0, 0, 0}).x;
            d.grain_settings[1].x = pack({.5f, 0, 0, 0}).x;
            f.steps = op == 0 ? 16 : op == 1 ? 32 : 64;
        }
        f.edges[0] = {1, 0, 1, 0};
        f.definitions = {pack({0, 0, 0, 20000}), pack({0, 0, 0, 0}), pack({1, INFINITY, 0, 0})};
        joints = 1;
        if (c == 18)
            d.body_ids[1].y = 0;
    }
    if (c >= 22 && c <= 25) {
        d.grain_meta.x = 2;
        d.body_meta.x = c >= 23 ? 2 : 1;
        d.spheres[1] = pack({.77f, 0, 0, .2f});
        d.grain_filters[0] = d.grain_filters[1] = {1, 3, 0, 0};
        if (c >= 23) {
            d.poses[1] = pack({-1, 0, 0, 0});
            d.poses[m + 1] = pack({0, 0, 0, 1});
            d.velocities[1].w = 0;
            d.properties[1] = pack({0, 1, 1, 1});
            d.shapes[1] = pack({1, 1, 1, 0});
            d.shapes[1].w = 2;
            d.body_filters[1] = {};
            f.edges[0] = {1, 0, 1, 0};
            joints = 1;
            f.definitions = {pack({1, 0, 0, 20000}), pack({0, 0, 0, 0}), pack({1, INFINITY, 0, 0})};
            // A separated persistent rigid contact exercises its saved cache in the
            // same transaction. The CPU has no active contact at this separation.
            f.cache[0] = {1, 0, 1, 1};
            f.cache[1] = {1, 0, d.body_ids[1].x, d.body_ids[0].x};
            f.cache[4] = pack({.5f, 0, 0, 0});
            f.cache[5] = pack({-.2f, 0, 0, 0});
            f.cache[6] = pack({-1, 0, 0, 0});
            f.cache[7] = pack({0, 1, 0, 0});
            f.cache[10] = pack({.6f, 0, 0, 0});
        }
    }
    if (c == 26) {
        d.grain_meta.x = n;
        d.body_meta.x = 1;
        d.grain_settings[0].x = d.body_settings[0].x = pack({op == 0 ? .003f : .0005f, 0, 0, 0}).x;
    }
    if (c == 27) {
        d.body_meta.x = 2;
        d.poses[1] = pack({1, 0, 0, 0});
        d.poses[m + 1] = pack({0, 0, 0, 1});
        d.velocities[1].w = 0;
        d.properties[1] = pack({0, 1, 1, 1});
        d.shapes[1].w = 2;
        d.body_filters[1] = {};
        f.edges[0] = {1, 0, 1, 0};
        joints = 1;
        f.definitions = {pack({0, 0, 0, 1e10f}), pack({0, 0, 0, 0}), pack({1, INFINITY, 0, 0})};
        d.body_settings[1].z = pack({1e6f, 0, 0, 0}).x;
    }
    if (c >= 28 && c <= 31) {
        d.shapes[0].w = 2;
        d.body_filters[0] = {};
        d.grain_filters[0].y = 0;
        d.velocities[0] = pack({.1f, 0, 0, 0});
        d.velocities[0].w = 2;
        d.velocities[m] = pack({0, 0, .2f, 0});
        if (c == 28)
            d.velocities[0].x = 0x7fc00011u;
        if (c == 29)
            d.body_settings[1].z = pack({.01f, 0, 0, 0}).x;
        if (c == 30)
            d.poses[m] = {};
    }
    if (c >= 33) {
        f.external.resize(3 * n);
        if (c <= 35) {
            d.grain_meta.x = n;
            d.grain_settings[0].x = d.body_settings[0].x = pack({.001f, 0, 0, 0}).x;
            for (unsigned i = 0; i < n; ++i) {
                d.grain_filters[i] = {};
                d.rotation[i] = pack({0, 0, 0, 1});
                const auto mass = unpack(d.motion[2 * i])[3], inertia = unpack(d.motion[2 * i + 1])[3];
                f.external[3 * i] = pack({2 * mass, 0, 0, 0});
                f.external[3 * i + 1] = pack({0, 0, c == 33 ? 0.f : .3f * inertia, 0});
            }
            f.repeat = c == 35;
        }
        if (c == 36) {
            d.grain_meta.x = n;
            f.external[3 * (n - 1)].x = 0x7fc00011u;
            f.error = 4194304;
        }
        if (c == 37) {
            f.external[2] = pack({1e20f, 0, 0, 0});
            f.error = 8388608;
        }
        if (c == 38 || c == 39) {
            const auto bound = unpack(d.expected_grains[2]);
            const float limit = unpack(d.grain_settings[1])[1];
            if (c == 38) {
                const float step = .8f * limit / std::sqrt(2 * bound[0]);
                d.grain_settings[0].x = d.body_settings[0].x = pack({step, 0, 0, 0}).x;
                f.external[2] = pack({bound[0], 0, 0, 0});
            } else {
                const float step = unpack(d.grain_settings[0])[0];
                f.external[2] = pack({0, limit / (2 * step) - .5f * bound[1], 0, 0});
            }
            f.error = 8388608;
        }
        if (c == 40) {
            f.seed = true;
            f.late = 1;
            f.error = 8;
            f.external[0] = pack({.1f, 0, 0, 0});
            d.motion[0].y = pack({.03f, 0, 0, 0}).x;
        }
        if (c == 41) {
            d.grain_meta.x = n;
            d.grain_ids[n - 1].y = 0;
            f.external[3 * (n - 1)].x = 0x7fc00011u;
        }
        if (f.error)
            f.steps = 1;
    }
    if (scenario >= 42 && scenario < 54) {
        f.mixed = true;
        d.grain_settings[0].x = d.body_settings[0].x = pack({.001f, 0, 0, 0}).x;
        if (scenario == 43)
            d.grain_settings[1].x = pack({20, 0, 0, 0}).x;
        auto &mesh = f.elastic_config.description;
        mesh.collision = DeformableDesc::Collision::disabled;
        mesh.edge_compliance = .005f;
        for (unsigned i = 0; i < m; ++i) {
            const auto p = unpack(d.poses[i]), q = unpack(d.poses[m + i]);
            const auto v = unpack(d.velocities[i]), w = unpack(d.velocities[m + i]);
            float3 local = scenario == 44 ? float3{.15f, .1f, .05f} : float3{};
            auto r = avbd::rotate(avbd::quat{q[0], q[1], q[2], q[3]}, local);
            float3 velocity = float3{v[0], v[1], v[2]} + avbd::cross(float3{w[0], w[1], w[2]}, r);
            mesh.nodes.push_back({{p[0], p[1], p[2] + 1}, {}, 0});
            mesh.nodes.push_back({float3{p[0], p[1], p[2]} + r, velocity, .25f});
            mesh.edges.push_back({2 * i, 2 * i + 1});
            f.elastic_config.attachments.push_back({i, 2 * i + 1, local});
        }
        for (unsigned i = 0; i < mesh.nodes.size(); ++i) {
            const auto &node = mesh.nodes[i];
            f.node_positions.push_back(
                pack({node.position.x, node.position.y, node.position.z, node.mass ? 1 / node.mass : 0}));
            f.node_velocities.push_back(pack({node.velocity.x, node.velocity.y, node.velocity.z, 0}));
            f.node_velocities.back().w = 0x71000000u ^ i;
        }
        const float h = unpack(d.grain_settings[0])[0];
        f.elastic_settings = {pack({h, 0, 0, 0}), pack({unpack(d.grain_settings[1])[0], 100, 1, .2f})};
        f.elastic_metadata = {unsigned(mesh.nodes.size()), 0, 0, 0x51515151};
        f.interface_settings = pack({h, 0, 0, 0});
        if (scenario == 45) {
            f.elastic_settings[0].x = pack({2 * h, 0, 0, 0}).x;
            f.error = 524288;
        }
        if (scenario == 46) {
            f.node_forces.resize(mesh.nodes.size());
            f.node_stability.resize(mesh.nodes.size());
            f.node_stability.back() = pack({1e12f, 0, 0, 0});
            f.error = 8388608;
        }
        if (scenario >= 47 && scenario <= 50) {
            f.seed = true;
            f.late = scenario == 47 ? 5 : scenario - 47;
            f.error = 8;
        }
        if (scenario == 51) {
            d.body_ids.back().y = 0;
            f.error = 4;
        }
        if (scenario == 52) {
            --d.body_meta.x;
            f.error = 1;
        }
        if (scenario == 53) {
            f.elastic_settings[1].x = pack({.3f, 0, 0, 0}).x;
            f.error = 524288;
        }
        if (f.error)
            f.steps = 1;
    }
    if (scenario >= 54) {
        // Legal initial contact becomes excessive only after grain/body drift.
        f.steps = 1;
        f.conserves = false;
        f.error = scenario <= 56 ? 8388608 : 0;
        d.grain_meta.x = d.body_meta.x = 1;
        d.grain_settings = {pack({.001f, 0, 0, 0}), pack({0, .2f, .25f, .125f})};
        d.body_settings[0] = d.grain_settings[0];
        d.spheres[0] = pack({.651f, 0, 0, .2f});
        d.rotation[0] = pack({0, 0, 0, 1});
        const float mass = unpack(d.motion[0])[3];
        d.motion[0] = pack({scenario == 56 || scenario == 59 ? 0.f : -2.f, 0, 0, mass});
        d.motion[1] = pack({0, 0, 0, .4f * mass * .2f * .2f});
        d.grain_materials[0] = pack({1, 1, 0, 0});
        d.grain_materials[1] = pack({0, 0, 0, 0});
        d.poses[0] = pack({0, 0, 0, 0});
        d.poses[m] = pack({0, 0, 0, 1});
        for (unsigned k = 0; k < 3; ++k)
            d.velocities[k * m] = {};
        d.velocities[0] = pack({scenario == 56 ? 2.f : 0.f, 0, 0, 0});
        d.velocities[0].w = scenario == 56 ? 1 : scenario == 58 ? 2 : 0;
        d.properties[0] = pack({1, 1.f / 6, 1.f / 6, 1.f / 6});
        d.shapes[0] = pack({1, 1, 1, 0});
        d.shapes[0].w = scenario == 55 ? 0 : 1;
        d.grain_filters[0] = {1, scenario == 57 ? 0u : 2u, 0, 0};
        d.body_filters[0] = {2, 1, 0, 0};
        // Kinematic control verifies final poses are not advanced twice.
        if (scenario == 58) {
            d.spheres[0] = pack({.652f, 0, 0, .2f});
            d.velocities[0].x = pack({-.5f, 0, 0, 0}).x;
            d.motion[0].x = 0;
        }
    }
    d.config.bodies = m;
    f.config = {{m, 1, 1, 4, 64, op == 0 ? 1u : op == 1 ? 4u : 8u}, {n, 4 * n, 4096}, 4 * n, 4096, 4096};
    if (c == 27)
        f.config.rigid.iterations = 8;
    f.joint_meta = {d.body_meta.x, joints, 0, 0x1234};
    f.contact_meta = {d.body_meta.x, c >= 23 && c <= 25 ? 1u : 0u, 0, 0x4321};
    const float dt = unpack(d.grain_settings[0])[0];
    f.primal = pack({dt, 2, .5f, 1e-5f});
    f.joint_settings = pack({.95f, 1e6f, 1e6f, .99f});
    f.contact_settings = pack({.95f, 1e6f, .99f, 1e-5f});
    f.expected = {d.spheres,    d.motion,         d.rotation,       d.poses,
                  d.velocities, f.node_positions, f.node_velocities};
    if (c == 16)
        d.grain_materials[0].x = 0x7fc00011u;
    if (c == 17)
        d.properties[0].x = pack({-1, 0, 0, 0}).x;
    if (c == 19) {
        d.body_settings[1].z = pack({.0002f, 0, 0, 0}).x;
        d.grain_settings[0].w = d.body_settings[0].w = pack({-4, 0, 0, 0}).x;
        for (auto &v : d.grain_filters)
            v.y = 0;
    }
    if (f.error && !f.seed && scenario < 54)
        return f;
    WorldConfig wc;
    wc.timestep = dt;
    wc.gravity_z = unpack(d.grain_settings[0])[3];
    wc.damping = unpack(d.grain_settings[1])[0];
    wc.iterations = f.config.rigid.iterations;
    wc.max_step_halvings = 0;
    wc.granular.max_grains = n;
    wc.granular.max_contacts = 8 * n;
    wc.granular.max_neighbors = 4096;
    PhysicsWorld world(wc);
    world.reference_solver().alpha = .95f;
    world.reference_solver().betaLin = world.reference_solver().betaAng = 1e6f;
    world.reference_solver().gamma = .99f;
    std::vector<BodyId> bodies(m);
    std::vector<GrainId> grains(n);
    for (unsigned i = 0; i < d.body_meta.x; ++i)
        if (d.body_ids[i].y == 1) {
            BodyDesc b;
            auto size = unpack(d.shapes[i]), p = unpack(d.poses[i]), q = unpack(d.poses[m + i]);
            auto v = unpack(d.velocities[i]), w = unpack(d.velocities[m + i]), prop = unpack(d.properties[i]);
            b.shape = d.shapes[i].w == 0 ? Shape::sphere : Shape::box;
            b.size = {size[0], size[1], size[2]};
            b.position = {p[0], p[1], p[2]};
            b.rotation = {q[0], q[1], q[2], q[3]};
            b.velocity = {v[0], v[1], v[2]};
            b.angular_velocity = {w[0], w[1], w[2]};
            b.motion = d.velocities[i].w == 1   ? Motion::dynamic
                       : d.velocities[i].w == 2 ? Motion::kinematic
                                                : Motion::fixed;
            float volume = b.shape == Shape::sphere
                               ? 4.f / 3.f * 3.14159265358979323846f * std::pow(size[0] * .5f, 3)
                               : size[0] * size[1] * size[2];
            b.density = b.motion == Motion::dynamic ? prop[0] / volume : 0;
            auto filter = d.body_filters[i];
            b.filter = {filter.x, filter.y, std::int32_t(filter.z)};
            b.friction = unpack(d.body_materials[i])[0];
            bodies[i] = world.create_body(b);
        }
    for (unsigned i = 0; i < d.grain_meta.x; ++i)
        if (d.grain_ids[i].y == 1) {
            GrainDesc g;
            auto p = unpack(d.spheres[i]), v = unpack(d.motion[2 * i]), w = unpack(d.motion[2 * i + 1]),
                 q = unpack(d.rotation[i]);
            g.position = {p[0], p[1], p[2]};
            g.radius = p[3];
            g.velocity = {v[0], v[1], v[2]};
            g.angular_velocity = {w[0], w[1], w[2]};
            g.rotation = {q[0], q[1], q[2], q[3]};
            g.density = v[3] / (4.f / 3.f * 3.14159265358979323846f * g.radius * g.radius * g.radius);
            auto a = unpack(d.grain_materials[2 * i]), b = unpack(d.grain_materials[2 * i + 1]);
            g.material = {a[0], a[1], a[2], a[3], b[0]};
            auto filter = d.grain_filters[i];
            g.filter = {filter.x, filter.y, std::int32_t(filter.z)};
            grains[i] = world.create_grain(g);
        }
    if (joints)
        world.create_joint({bodies[1], bodies[0], c >= 23 ? float3{1, 0, 0} : float3{}, {}, 20000, 0});
    DeformableId mesh_id{};
    if (f.mixed) {
        world.set_coupling_iterations(f.elastic_config.outer_iterations, 0);
        mesh_id = world.create_deformable(f.elastic_config.description);
        for (const auto &a : f.elastic_config.attachments)
            world.attach(mesh_id, a.node, bodies[a.body], a.local);
    }
    if (scenario >= 54 && f.error) {
        bool rejected = false;
        try {
            world.step();
        } catch (const StepRejected &) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("Rigid/grain proposal CPU oracle accepted");
        return f;
    }
    const unsigned accepted = (f.seed ? 1u : 0u) + (f.error ? 0u : f.steps);
    for (unsigned step = 0; step < accepted; ++step)
        world.step();
    for (unsigned i = 0; i < d.grain_meta.x; ++i)
        if (d.grain_ids[i].y == 1) {
            auto s = world.state(grains[i]);
            f.expected[0][i] = pack({s.position.x, s.position.y, s.position.z, s.radius});
            f.expected[1][2 * i] =
                pack({s.velocity.x, s.velocity.y, s.velocity.z, unpack(d.motion[2 * i])[3]});
            f.expected[1][2 * i + 1] = pack({s.angular_velocity.x, s.angular_velocity.y, s.angular_velocity.z,
                                             unpack(d.motion[2 * i + 1])[3]});
            f.expected[2][i] = pack({s.rotation.x, s.rotation.y, s.rotation.z, s.rotation.w});
        }
    for (unsigned i = 0; i < d.body_meta.x; ++i)
        if (d.body_ids[i].y == 1 && d.velocities[i].w != 0) {
            auto s = world.state(bodies[i]);
            auto previous = world.reference_body(bodies[i]).prevVelocityLin;
            f.expected[3][i] = pack({s.position.x, s.position.y, s.position.z, 0});
            f.expected[3][i].w = d.poses[i].w;
            f.expected[3][m + i] = pack({s.rotation.x, s.rotation.y, s.rotation.z, s.rotation.w});
            if (d.velocities[i].w == 1) {
                const float3 values[] = {s.velocity, s.angular_velocity, previous};
                for (unsigned k = 0; k < 3; ++k) {
                    auto v = values[k];
                    f.expected[4][k * m + i] = pack({v.x, v.y, v.z, 0});
                    f.expected[4][k * m + i].w = d.velocities[k * m + i].w;
                }
            }
        }
    if (f.mixed) {
        const auto &nodes = world.deformable(mesh_id).nodes();
        for (unsigned i = 0; i < nodes.size(); ++i) {
            const auto &node = nodes[i];
            auto pos = unpack(f.node_positions[i]);
            f.expected[5][i] = pack({node.position.x, node.position.y, node.position.z, pos[3]});
            f.expected[6][i] = pack({node.velocity.x, node.velocity.y, node.velocity.z, 0});
            f.expected[6][i].w = f.node_velocities[i].w;
        }
    }
    if (c >= 33 && c <= 35) {
        // Independent semi-implicit constant-acceleration solution. The Cayley
        // rotation angle is summed analytically about the fixed world z axis.
        const double h = dt, count = f.steps;
        double angle = 0;
        if (c != 33)
            for (unsigned j = 1; j <= f.steps; ++j)
                angle += 2 * std::atan(.5 * .3 * j * h * h);
        for (unsigned i = 0; i < n; ++i) {
            auto p = unpack(d.spheres[i]);
            p[0] += float(h * h * count * (count + 1));
            f.expected[0][i] = pack(p);
            f.expected[1][2 * i] = pack({float(2 * count * h), 0, 0, unpack(d.motion[2 * i])[3]});
            f.expected[1][2 * i + 1] =
                pack({0, 0, c == 33 ? 0.f : float(.3 * count * h), unpack(d.motion[2 * i + 1])[3]});
            f.expected[2][i] = pack({0, 0, float(std::sin(.5 * angle)), float(std::cos(.5 * angle))});
        }
    }
    return f;
}
} // namespace fidgets::tests
