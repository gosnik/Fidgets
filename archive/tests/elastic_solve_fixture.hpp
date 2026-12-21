#pragma once
#include "incidence_fixture.hpp"
#include "physics_engine/compute/elastic_solve.hpp"
#include "rigid_primal_fixture.hpp"
#include <set>
#include <limits>

namespace fidgets::tests {
constexpr unsigned elastic_case_count = 96;
inline std::uint32_t elastic_bits(float f) { return pack({f, 0, 0, 0}).x; }
struct ElasticCase {
    physics::DeformableDesc description;
    unsigned steps = 1, accepted = 1, iterations = 12, error = 0, repeats = 1, inject = 0;
    float dt = .005f, gravity = 0, damping = .1f;
    std::vector<Record> positions, velocities, forces, stability;
    float stability_limit = 0;
    std::vector<std::array<unsigned, 3>> surface_nodes;
    std::vector<Record> surfaces;
    std::vector<physics::SurfaceTarget> surface_reference;
    std::vector<unsigned> surface_active;
    std::vector<unsigned> target_nodes;
    std::vector<Record> targets;
    unsigned optional_target_begin = UINT32_MAX;
    bool toggle_surface = false;
    physics::compute::DynamicSurfaceConfig dynamic_config{};
    std::vector<Record> dynamic_topology;
    std::vector<std::array<unsigned, 3>> static_surface_nodes;
    std::vector<Record> static_surfaces;
    std::vector<physics::SurfaceTarget> static_surface_reference;
    Record dynamic_metadata{};
    unsigned dynamic_change = 0;
    Record settings[2], metadata;
};
inline ElasticCase elastic_case(unsigned c, unsigned op) {
    const unsigned original = c;
    if (c >= 42 && c < 68) {
        const unsigned scenarios[] = {27, 30, 31, 32, 33, 34, 35, 27, 27, 27, 27, 32, 32,
                                      27, 39, 32, 32, 39, 39, 32, 39, 27, 32, 27, 27, 32};
        c = scenarios[c - 42];
    }
    if (c >= 68)
        c = 0;
    ElasticCase f;
    auto &d = f.description;
    f.steps = op == 0 ? 1 : op == 1 ? 8 : 64;
    f.accepted = f.steps;
    auto node = [&](avbd::float3 p, float mass = 1, avbd::float3 v = {}) { d.nodes.push_back({p, v, mass}); };
    auto chain = [&](unsigned count, bool fixed = true) {
        for (unsigned i = 0; i < count; ++i) {
            node({float(i) * .1f, 0, 2}, fixed && i == 0 ? 0 : 1,
                 i + 1 == count ? avbd::float3{0, .3f, .1f} : avbd::float3{});
            if (i)
                d.edges.push_back({i - 1, i});
        }
    };
    auto tet = [&](unsigned i, bool fixed, bool reverse) {
        unsigned base = d.nodes.size();
        node({float(i) * 2, 0, 1}, fixed ? 0 : 1);
        node({float(i) * 2 + .4f, 0, 1}, .5f);
        node({float(i) * 2, .4f, 1}, 2);
        node({float(i) * 2, 0, 1.4f}, 1, {.05f, -.02f, .1f});
        d.tetrahedra.push_back(reverse ? std::array<unsigned, 4>{base, base + 2, base + 1, base + 3}
                                       : std::array<unsigned, 4>{base, base + 1, base + 2, base + 3});
    };
    if (c >= 27) {
        const unsigned count = c == 33 ? 129 : c == 32 || c == 40 ? 6 : 1;
        for (unsigned i = 0; i < count; ++i) {
            const unsigned base = d.nodes.size();
            node({float(i) * 2, 0, 1}, c == 29 ? 0 : .5f);
            node({float(i) * 2 + .5f, 0, 1}, 2);
            node({float(i) * 2, .5f, 1}, 1);
            physics::SurfaceTarget t;
            t.nodes = {base, base + 1, base + 2};
            if ((c == 32 || c == 40) && i % 2)
                t.nodes[0] = base - 1;
            t.weights = c == 29 ? (op == 0   ? std::array<float, 3>{1, 0, 0}
                                   : op == 1 ? std::array<float, 3>{0, 1, 0}
                                             : std::array<float, 3>{.2f, .3f, .5f})
                                : std::array<float, 3>{.2f, .3f, .5f};
            t.normal = {0, 0, 1};
            t.limit = c == 28 ? 1.1f : c == 39 ? 1 : .998f;
            t.stiffness = 40000;
            t.tangent_position = {float(i) * 2 + .15f, .25f, 1};
            if (c == 30 || c == 31) {
                t.max_tangent_multiplier = c == 30 ? .02f : .00002f;
                t.tangent_position.x += .002f;
                t.tangent_position.y -= .001f;
            }
            if ((c == 27 || c == 30 || c == 31) && op > 0) {
                t.normal = op == 1 ? avbd::float3{.6f, 0, .8f} : avbd::float3{0, -.8f, .6f};
                t.limit = avbd::dot({float(i) * 2 + .15f, .25f, 1}, t.normal) - .002f;
            }
            f.surface_nodes.push_back(t.nodes);
            f.surface_reference.push_back(t);
            const unsigned active = c == 34 ? 0 : c == 40 ? i % 2 : 1;
            f.surface_active.push_back(active);
            f.surfaces.push_back(pack({t.weights[0], t.weights[1], t.weights[2], t.stiffness}));
            f.surfaces.push_back(pack({t.normal.x, t.normal.y, t.normal.z, t.limit}));
            f.surfaces.push_back(pack({t.tangent_position.x, t.tangent_position.y, t.tangent_position.z,
                                       t.max_tangent_multiplier}));
            f.surfaces.push_back({active, 0, 0, 0});
            if (c == 33) {
                d.edges.push_back({base, base + 1});
                f.target_nodes.push_back(base + 2);
                f.targets.push_back(pack({float(i) * 2, .5f, 1, 1000}));
            }
        }
        if (c == 34)
            for (unsigned i = 0; i < 3; ++i)
                f.surfaces[i] = {0x7fc00011u, 0x7f800000u, 0xffffffffu, 0x7fc00011u};
        if (c >= 35 && c <= 38) {
            f.accepted = 0;
            f.error = physics::compute::invalid_elastic_state;
            if (c == 35)
                f.surfaces[0].x = op == 0 ? 0x7fc00011u : elastic_bits(op == 1 ? -.2f : .4f);
            if (c == 36)
                f.surfaces[1].z = op == 0 ? 0x7fc00011u : elastic_bits(op == 1 ? 2.f : 0.f);
            if (c == 37)
                f.surfaces[0].w = op == 0 ? 0 : op == 1 ? elastic_bits(-1.f) : 0x7f800000u;
            if (c == 38) {
                if (op < 2)
                    f.surfaces[2].w = op == 0 ? elastic_bits(-1.f) : 0x7fc00011u;
                else
                    f.surfaces[2].x = 0x7fc00011u;
            }
        }
        if (c == 41) {
            f.accepted = 0;
            f.error = physics::compute::invalid_elastic_state;
            if (op == 0)
                f.surfaces[3].x = 2;
            else if (op == 1)
                f.surfaces[3].y = 1;
            else
                f.surfaces[1].w = 0x7fc00011u;
        }
        if (c == 39) {
            f.gravity = 1;
            f.repeats = 3;
            f.inject = 1;
            if (f.steps > 2) {
                f.accepted = 2;
                f.error = 8;
            }
        }
        f.toggle_surface = c == 40;
    } else if (c == 0 || c == 1 || c == 23 || c == 24) {
        const unsigned count = c == 23 ? 129 : c == 24 ? 16385 : 1;
        for (unsigned i = 0; i < count; ++i)
            node({float(i % 31) * .1f, float(i / 31) * .1f, 2}, c == 1 ? 0 : 1,
                 c == 1 ? avbd::float3{} : avbd::float3{.1f, 0, -.05f});
        f.gravity = -4;
    } else if (c == 4 || c == 5 || c == 6 || c == 8 || c == 10) {
        for (unsigned i = 0; i < (c == 8 ? 129u : 1u); ++i)
            tet(i, c == 5, c == 6);
        if (c == 10) {
            for (auto &n : d.nodes) {
                n.mass = 0;
                n.velocity = {};
            }
            d.edges = {{0, 1}, {1, 2}, {2, 3}};
            d.edge_compliance = d.volume_compliance = 0;
        }
    } else if (c == 9 || c == 26) {
        const unsigned nx = 9, ny = 9, nz = 5;
        auto index = [&](unsigned x, unsigned y, unsigned z) { return (z * ny + y) * nx + x; };
        for (unsigned z = 0; z < nz; ++z)
            for (unsigned y = 0; y < ny; ++y)
                for (unsigned x = 0; x < nx; ++x)
                    node({float(x) * .2f, float(y) * .2f, 1 + float(z) * .2f}, z == 0 ? 0 : 1,
                         z == nz - 1 ? avbd::float3{.03f, 0, 0} : avbd::float3{});
        constexpr unsigned pattern[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
                                            {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
        std::set<std::array<unsigned, 2>> edges;
        for (unsigned z = 0; z + 1 < nz; ++z)
            for (unsigned y = 0; y + 1 < ny; ++y)
                for (unsigned x = 0; x + 1 < nx; ++x) {
                    unsigned ids[8];
                    for (unsigned j = 0; j < 8; ++j)
                        ids[j] = index(x + (j & 1), y + ((j >> 1) & 1), z + ((j >> 2) & 1));
                    for (const auto &p : pattern) {
                        std::array<unsigned, 4> t{ids[p[0]], ids[p[1]], ids[p[2]], ids[p[3]]};
                        d.tetrahedra.push_back(t);
                        for (unsigned a = 0; a < 4; ++a)
                            for (unsigned b = a + 1; b < 4; ++b)
                                edges.insert({std::min(t[a], t[b]), std::max(t[a], t[b])});
                    }
                }
        d.edges.assign(edges.begin(), edges.end());
        f.gravity = -1;
    } else {
        chain(c == 25 ? 33 : c == 7 ? 129 : c == 3 ? 2 : 1025, c != 3);
        if (c == 2) {
            d.nodes.resize(2);
            d.edges.resize(1);
            d.nodes[1].velocity = {.1f, .1f, 0};
        }
        if (c == 3) {
            d.nodes[0].mass = .5f;
            d.nodes[1].mass = 2;
            d.nodes[0].velocity = {.2f, 0, 0};
            d.nodes[1].velocity = {-.05f, 0, 0};
            f.damping = 0;
        }
        if (c == 11)
            d.edge_compliance = 1;
        if (c == 12)
            d.edge_compliance = 0;
        if (c == 13)
            d.nodes.back().mass = .001f;
    }
    if (c == 25 || c == 26) {
        for (unsigned i = 0; i < d.edges.size(); ++i)
            d.edge_compliances.push_back(i % 3 == 0 ? 0 : i % 3 == 1 ? .0001f : .003f);
        for (unsigned i = 0; i < d.tetrahedra.size(); ++i)
            d.volume_compliances.push_back(i % 3 == 0 ? 0 : i % 3 == 1 ? .0000001f : .00001f);
    }
    if (c == 20)
        f.repeats = 3;
    if (c == 19 || c == 21) {
        f.inject = c == 19 ? 1 : 2;
        if (f.steps > 2) {
            f.accepted = 2;
            f.error = c == 19 ? 8 : physics::compute::invalid_elastic_state;
        }
    }
    if (original >= 42 && original < 68) {
        f.dynamic_config.capacity = f.surface_nodes.size();
        if (original == 61) {
            d.nodes[0].mass = 0;
            for (unsigned i = 0; i < f.surface_nodes.size(); ++i) {
                f.surface_nodes[i][0] = 0;
                f.surface_reference[i].nodes[0] = 0;
            }
        }
        for (const auto &ids : f.surface_nodes)
            f.dynamic_topology.push_back({ids[0], ids[1], ids[2], 0xffffffffu});
        f.dynamic_metadata = {unsigned(d.nodes.size()), f.dynamic_config.capacity, 0, 0x24681357};
        if (original >= 49 && original <= 55 || original == 63) {
            f.accepted = 0;
            f.error = original == 52 ? 1 : original >= 53 && original <= 55 ? 262144 : 4;
            if (original == 49)
                f.dynamic_topology[0].x = d.nodes.size();
            if (original == 50)
                f.dynamic_topology[0].y = f.dynamic_topology[0].x;
            if (original == 51)
                ++f.dynamic_metadata.x;
            if (original == 52)
                ++f.dynamic_metadata.y;
            if (original == 53)
                f.dynamic_config.max_colors = 1;
            if (original == 54)
                f.dynamic_config.max_rounds = 1;
            if (original == 55)
                f.dynamic_config.max_visits = 1;
            if (original == 63)
                f.dynamic_topology[0].w = 0;
        }
        if (original == 57 || original == 58)
            f.dynamic_change = original == 57 ? 1 : 2;
        if (original == 59 || original == 60 || original == 62) {
            f.inject = original == 59 ? 3 : original == 60 ? 4 : 2;
            f.accepted = std::min(f.steps, original == 60 ? 1u : 2u);
            f.error = f.accepted == f.steps ? 0
                      : original == 62      ? physics::compute::invalid_elastic_state
                                            : 4;
        }
        if (original == 65) {
            f.repeats = 3;
            f.surface_reference[0].limit -= .002f;
        }
        if (original == 66) {
            f.dynamic_metadata.z = f.error = 2097152;
            f.accepted = 0;
        }
        if (original == 67) {
            auto contact = f.surface_reference[0];
            contact.limit = .999f;
            contact.stiffness = 15000;
            f.static_surface_nodes.push_back(contact.nodes);
            f.static_surface_reference.push_back(contact);
            f.static_surfaces = {
                pack({contact.weights[0], contact.weights[1], contact.weights[2], contact.stiffness}),
                pack({contact.normal.x, contact.normal.y, contact.normal.z, contact.limit}),
                pack({contact.tangent_position.x, contact.tangent_position.y, contact.tangent_position.z, 0}),
                Record{1, 0, 0, 0}};
        }
        if (original == 64) {
            std::fill(f.dynamic_topology.begin(), f.dynamic_topology.end(),
                      Record{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu});
            std::fill(f.surface_active.begin(), f.surface_active.end(), 0);
            std::fill(f.surfaces.begin(), f.surfaces.end(),
                      Record{0x7fc00011u, 0x7fc00011u, 0x7fc00011u, 0x7fc00011u});
        }
    }
    if (original >= 68 && original < 74) {
        f.optional_target_begin = original == 73 ? UINT32_MAX : 0;
        f.target_nodes = {0};
        f.targets = {pack({.02f, 0, 2, original == 70 ? 350.f : 0.f})};
        if (original == 69)
            f.targets[0] = {0x7fc00011u, 0x7f800000u, 0xffffffffu, op == 1 ? 0x80000000u : 0u};
        if (original == 71)
            f.targets[0].w = op == 0 ? elastic_bits(-1.f) : op == 1 ? 0x7fc00011u : 0x7f800000u;
        if (original == 72) {
            f.targets[0].w = elastic_bits(350.f);
            f.targets[0].x = 0x7fc00011u;
        }
        if (original >= 71) {
            f.accepted = 0;
            f.error = physics::compute::invalid_elastic_state;
        }
    }
    if (original >= 74) {
        d = {};
        const unsigned count = op == 0 ? 1 : op == 1 ? 129 : 257;
        if (original == 75 || original == 77 || original == 80 || original == 93)
            chain(std::max(2u, count));
        else if (original == 76)
            for (unsigned i = 0; i < (count + 3) / 4; i++)
                tet(i, true, false);
        else
            for (unsigned i = 0; i < count; i++)
                node({float(i % 16) * .1f, float(i / 16) * .1f, 2},
                     original == 81 || original == 91 ? 0.f : 1.f + float(i % 3));
        for (unsigned i = 0; i < d.nodes.size(); i++)
            f.forces.push_back(pack({original == 83 ? 0.f : float(i % 3) * .2f, original == 83 ? 0.f : .3f,
                                     original == 83 ? 0.f : 1.f, 0}));
        if (original == 77)
            f.repeats = 5;
        if (original == 78) {
            f.forces.back() = op == 0   ? Record{0x7fc00011u, 0, 0, 0}
                              : op == 1 ? Record{0, 0x7f800000u, 0, 0}
                                        : pack({0, 0, 0, 1});
            f.accepted = 0;
            f.error = physics::compute::invalid_elastic_state;
        }
        if (original == 79) {
            f.forces.back() = pack({1e8f, 0, 0, 0});
            f.accepted = 0;
            f.error = physics::compute::elastic_step_exceeded;
        }
        if (original == 80) {
            f.inject = 1;
            if (f.steps > 2) {
                f.accepted = 2;
                f.error = 8;
            }
        }
        if (original == 82) {
            f.target_nodes = {0};
            f.targets = {pack({.02f, 0, 2, 350})};
        }
    }
    if (original >= 84) {
        f.stability_limit = .2f;
        f.stability.assign(d.nodes.size(), pack({100, 2, 0, 0}));
        if (original == 85 || original == 87) {
            // Case 87 represents two contributions each safe alone (.6 of K limit).
            const float kmax = .5f * f.stability_limit * f.stability_limit / (f.dt * f.dt);
            f.stability.back() = pack({(original == 87 ? 2.f * .6f : 1.1f) * kmax, 0, 0, 0});
        }
        if (original == 86)
            f.stability.back() = pack({0, 1.1f * f.stability_limit / (2 * f.dt), 0, 0});
        if (original >= 85 && original <= 87) {
            f.accepted = 0;
            f.error = physics::compute::dem_step_exceeded;
        }
        if (original == 88) {
            f.stability.back().x = op == 0 ? elastic_bits(-1.f) : op == 1 ? 0x7fc00011u : 0x7f800000u;
            f.accepted = 0;
            f.error = physics::compute::invalid_dem_state;
        }
        if (original == 89) {
            if (op == 0)
                f.stability.back().z = elastic_bits(1.f);
            else
                f.stability.back().w = op == 1 ? elastic_bits(1.f) : 0x7fc00011u;
            f.accepted = 0;
            f.error = physics::compute::invalid_dem_state;
        }
        if (original == 90) {
            f.stability_limit = op == 0 ? 0.f : op == 1 ? 1.1f : std::numeric_limits<float>::quiet_NaN();
            f.accepted = 0;
            f.error = physics::compute::invalid_elastic_state;
        }
        if (original == 91)
            std::fill(f.stability.begin(), f.stability.end(), pack({3e38f, 3e38f, 0, 0}));
        if (original == 92)
            f.repeats = 5;
        if (original == 93) {
            f.inject = 5;
            if (f.steps > 2) {
                f.accepted = 2;
                f.error = physics::compute::invalid_dem_state;
            }
        }
        if (original == 94) {
            f.dt = 2e-19f;
            std::fill(f.stability.begin(), f.stability.end(), pack({1e35f, 0, 0, 0}));
        }
        if (original == 95) {
            f.stability.back() = pack({0, 3e38f, 0, 0});
            f.accepted = 0;
            f.error = physics::compute::dem_step_exceeded;
        }
    }
    for (unsigned i = 0; i < d.nodes.size(); ++i) {
        const auto &n = d.nodes[i];
        f.positions.push_back(pack({n.position.x, n.position.y, n.position.z, n.mass ? 1 / n.mass : 0}));
        f.velocities.push_back(pack({n.velocity.x, n.velocity.y, n.velocity.z, 0}));
        f.velocities.back().w = 0x12340000u ^ i;
    }
    f.settings[0] = pack({f.dt, 0, 0, f.gravity});
    f.settings[1] = pack({f.damping, 100, 1, f.stability_limit});
    f.metadata = {unsigned(d.nodes.size()), 0, 0, 0x10203040u};
    if (c >= 14 && c <= 18) {
        f.accepted = 0;
        f.error = c == 14   ? 1
                  : c == 18 ? physics::compute::elastic_step_exceeded
                            : physics::compute::invalid_elastic_state;
        if (c == 14)
            f.metadata.x = op == 0 ? f.metadata.x - 1 : op == 1 ? f.metadata.x + 1 : 0;
        if (c == 15)
            (op == 0 ? f.velocities.back().y : f.positions.back().y) = op == 2 ? 0x7f800000u : 0x7fc00011u;
        if (c == 16)
            f.positions.back().w = op == 0 ? elastic_bits(-1.f) : op == 1 ? 0x7fc00011u : 0x7f800000u;
        if (c == 17)
            f.settings[0].x = op == 0 ? 0 : op == 1 ? elastic_bits(-f.dt) : 0x7fc00011u;
        if (c == 18) {
            f.velocities.back().x = elastic_bits(op == 0 ? 10000.f : 1.f);
            if (op == 1)
                f.settings[1] = pack({f.damping, .01f, 1000, 0});
            if (op == 2)
                f.settings[1] = pack({f.damping, 100000, .000001f, 0});
        }
    }
    if (c == 22) {
        f.accepted = 0;
        f.error = physics::compute::invalid_elastic_state;
        f.settings[0].x = elastic_bits(10.f);
        f.velocities.back().x = elastic_bits(1e38f);
    }
    return f;
}
inline std::vector<Record> elastic_reference(const ElasticCase &f,
                                             const physics::compute::ElasticSolve &solver,
                                             std::vector<Record> &surface_history) {
    surface_history.assign(f.static_surface_nodes.size() + f.surface_nodes.size(), Record{});
    auto d = f.description;
    d.edges.clear();
    d.tetrahedra.clear();
    d.edge_compliances.clear();
    d.volume_compliances.clear();
    auto reorder = [](const auto &colors, const auto &source, auto &destination) {
        std::vector<bool> seen(source.size());
        for (const auto &batch : colors) {
            std::set<unsigned> touched;
            for (auto id : batch) {
                if (id >= source.size() || seen[id])
                    throw std::runtime_error("Elastic schedule lost/duplicated a constraint");
                seen[id] = true;
                for (auto node : source[id])
                    if (!touched.insert(node).second)
                        throw std::runtime_error("Elastic color has conflicting node writes");
                destination.push_back(source[id]);
            }
        }
        if (destination.size() != source.size())
            throw std::runtime_error("Incomplete elastic schedule");
    };
    reorder(solver.edge_colors(), f.description.edges, d.edges);
    reorder(solver.tet_colors(), f.description.tetrahedra, d.tetrahedra);
    const auto reorder_materials = [](const auto &colors, const auto &source, auto &destination) {
        if (!source.empty())
            for (const auto &batch : colors)
                for (auto id : batch)
                    destination.push_back(source[id]);
    };
    reorder_materials(solver.edge_colors(), f.description.edge_compliances, d.edge_compliances);
    reorder_materials(solver.tet_colors(), f.description.volume_compliances, d.volume_compliances);
    if (!f.accepted) {
        auto result = f.positions;
        result.insert(result.end(), f.velocities.begin(), f.velocities.end());
        return result;
    }
    physics::DeformableDomain cpu(d);
    std::vector<physics::NodeTarget> targets;
    std::vector<physics::SurfaceTarget> contacts;
    std::vector<std::array<unsigned, 3>> ordered_surface_nodes;
    if (!f.dynamic_config.capacity)
        reorder(solver.surface_colors(), f.surface_nodes, ordered_surface_nodes);
    for (const auto &batch : solver.target_colors())
        for (auto i : batch) {
            const auto t = unpack(f.targets[i]);
            if (i < f.optional_target_begin || t[3] != 0)
                targets.push_back({f.target_nodes[i], {t[0], t[1], t[2]}, t[3]});
        }
    auto dynamic_topology = f.dynamic_topology;
    std::vector<unsigned> active_slots;
    for (unsigned step = 0; step < f.accepted; ++step) {
        contacts = f.static_surface_reference;
        active_slots.assign(contacts.size(), 0xffffffffu);
        std::vector<unsigned> order;
        if (f.dynamic_config.capacity) {
            if (f.dynamic_change == 1)
                for (unsigned i = 1; i < dynamic_topology.size(); ++i)
                    dynamic_topology[i].x = dynamic_topology[i].x == 3 * i ? 3 * i - 1 : 3 * i;
            IncidenceCase graph;
            graph.nodes = d.nodes.size();
            graph.count = f.dynamic_change == 2 && step % 2 == 0 ? 0 : f.dynamic_metadata.y;
            graph.config = {graph.nodes, f.dynamic_config.capacity, f.dynamic_config.max_colors,
                            f.dynamic_config.max_rounds, f.dynamic_config.max_visits};
            graph.topology = dynamic_topology;
            for (const auto &n : d.nodes)
                graph.vertices.push_back({n.mass > 0 ? 1u : 0u, 0, 0, 0});
            const auto schedule = incidence_reference(graph);
            for (unsigned color = 0; color < schedule.color_count; ++color)
                for (unsigned i = 0; i < graph.count; ++i)
                    if (schedule.colors[i].x == color)
                        order.push_back(i);
        } else
            for (const auto &batch : solver.surface_colors())
                for (auto i : batch)
                    order.push_back(i);
        for (auto i : order)
            if (f.surface_active[i] ^ unsigned(f.toggle_surface && step % 2 == 0)) {
                auto contact = f.surface_reference[i];
                if (f.dynamic_config.capacity) {
                    const auto t = dynamic_topology[i];
                    contact.nodes = {t.x, t.y, t.z};
                }
                contacts.push_back(contact);
                active_slots.push_back(i);
            }
        std::vector<avbd::float3> forces;
        for (auto record : f.forces) {
            auto v = unpack(record);
            forces.push_back({v[0], v[1], v[2]});
        }
        cpu.predict(f.dt, f.gravity, forces.empty() ? nullptr : &forces);
        cpu.solve(f.dt, f.iterations, targets, contacts);
        cpu.finish(f.dt, f.damping);
    }
    if (f.dynamic_config.capacity) {
        for (unsigned k = 0; k < contacts.size(); ++k) {
            const auto &contact = contacts[k];
            surface_history[active_slots[k] == 0xffffffffu
                                ? k
                                : f.static_surface_nodes.size() + active_slots[k]] =
                pack({contact.lambda, contact.tangent_lambda.x, contact.tangent_lambda.y,
                      contact.tangent_lambda.z});
        }
    } else {
        unsigned slot = 0, active = 0;
        for (const auto &batch : solver.surface_colors())
            for (auto i : batch) {
                if (f.surface_active[i] ^ unsigned(f.toggle_surface && (f.accepted - 1) % 2 == 0)) {
                    const auto &contact = contacts[active++];
                    surface_history[slot] = pack({contact.lambda, contact.tangent_lambda.x,
                                                  contact.tangent_lambda.y, contact.tangent_lambda.z});
                }
                ++slot;
            }
    }
    std::vector<Record> expected;
    for (const auto &n : cpu.nodes())
        expected.push_back(pack({n.position.x, n.position.y, n.position.z, n.inverse_mass}));
    for (unsigned i = 0; i < cpu.nodes().size(); ++i) {
        const auto v = cpu.nodes()[i].velocity;
        expected.push_back(pack({v.x, v.y, v.z, 0}));
        expected.back().w = f.velocities[i].w;
    }
    return expected;
}
} // namespace fidgets::tests
