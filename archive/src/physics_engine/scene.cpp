#include "scene.hpp"
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace fidgets::physics {
namespace {
constexpr std::size_t max_bodies = 4096, max_constraints = 65536, max_commands = 65536;
constexpr std::size_t max_meshes = 4096, max_nodes = 131072, max_topology = 262144,
                      max_text = 16 * 1024 * 1024;
void counts(const SceneDescription &s) {
    if (s.bodies.size() > max_bodies || s.constraints.size() > max_constraints ||
        s.impulses.size() > max_commands || s.kinematic_velocities.size() > max_commands - s.impulses.size() || s.deformables.size() > max_meshes ||
        s.attachments.size() > max_constraints || s.grains.size() > 131072 || s.mpm.size() > 4096)
        throw std::invalid_argument("Scene exceeds authoring format capacity");
    for (const auto &b : s.bodies)
        if (b.name.size() > 256)
            throw std::invalid_argument("Scene body name exceeds 256 bytes");
    for (const auto &g : s.grains)
        if (g.name.size() > 256)
            throw std::invalid_argument("Scene grain name exceeds 256 bytes");
    std::size_t nodes = 0, topology = 0, faces = 0;
    std::size_t grid_nodes = 0, material_points = 0;
    for (const auto &domain : s.mpm) {
        if (domain.name.size() > 256)
            throw std::invalid_argument("Scene MPM name exceeds 256 bytes");
        std::size_t size = 1;
        for (unsigned axis : domain.grid.size) {
            if (axis < 3 || axis > 128)
                throw std::invalid_argument("Invalid scene MPM grid axis");
            size *= axis;
        }
        grid_nodes += size;
        material_points += domain.points.size();
        if (grid_nodes > 262144 || material_points > 65536)
            throw std::invalid_argument("Scene MPM grid/particle capacity exceeded");
    }
    for (const auto &mesh : s.deformables) {
        if (mesh.name.size() > 256)
            throw std::invalid_argument("Scene deformable name exceeds 256 bytes");
        const auto &d = mesh.description;
        nodes += d.nodes.size();
        topology += d.edges.size() + d.tetrahedra.size();
        faces += d.surface.size();
        if (nodes > max_nodes || topology > max_topology || faces > max_topology)
            throw std::invalid_argument("Scene deformable topology exceeds authoring capacity");
    }
}
void vector(std::ostream &out, avbd::float3 v) { out << ' ' << v.x << ' ' << v.y << ' ' << v.z; }
avbd::float3 vector(std::istream &in) {
    avbd::float3 v;
    if (!(in >> v.x >> v.y >> v.z) || !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
        throw std::invalid_argument("Invalid scene vector");
    return v;
}
void expect(std::istream &in, const char *word) {
    std::string actual;
    if (!(in >> actual) || actual != word)
        throw std::invalid_argument(std::string("Expected scene token: ") + word);
}
std::size_t count(std::istream &in, std::size_t limit) {
    long long n = -1;
    if (!(in >> n) || n < 0 || static_cast<unsigned long long>(n) > limit)
        throw std::invalid_argument("Invalid scene element count");
    return static_cast<std::size_t>(n);
}
void stiffness(std::ostream &out, float value) {
    if (value == INFINITY)
        out << " hard";
    else if (!std::isfinite(value) || value < 0)
        throw std::invalid_argument("Invalid stiffness");
    else
        out << ' ' << value;
}
float stiffness(std::istream &in) {
    std::string token;
    if (!(in >> token))
        throw std::invalid_argument("Missing stiffness");
    if (token == "hard")
        return INFINITY;
    std::istringstream number(token);
    number.imbue(std::locale::classic());
    float value;
    if (!(number >> value) || !number.eof() || !std::isfinite(value) || value < 0)
        throw std::invalid_argument("Invalid stiffness");
    return value;
}
} // namespace

SceneInstance instantiate_scene(const SceneDescription &scene, Backend backend) {
    counts(scene);
    auto config = scene.world;
    config.backend = backend;
    SceneInstance result;
    result.world = std::make_unique<PhysicsWorld>(config);
    result.world->set_coupling_iterations(scene.coupling_iterations, scene.coupling_early_exit_tolerance);
    for (const auto &body : scene.bodies)
        result.bodies.push_back(result.world->create_body(body.description));
    for (const auto &g : scene.grains)
        result.grains.push_back(result.world->create_grain(g.description));
    for (const auto &domain : scene.mpm)
        result.mpm.push_back(result.world->create_mpm(domain.grid, domain.points));
    const auto endpoint = [&](int index, bool allow_world) {
        if (index == -1 && allow_world)
            return BodyId{};
        if (index < 0 || static_cast<std::size_t>(index) >= result.bodies.size())
            throw std::invalid_argument("Scene constraint references a missing body");
        return result.bodies[index];
    };
    for (const auto &constraint : scene.constraints)
        std::visit(
            [&](const auto &c) {
                const auto a = endpoint(c.a, true), b = endpoint(c.b, false);
                if constexpr (std::is_same_v<std::decay_t<decltype(c)>, SceneJoint>) {
                    result.constraints.push_back(c.gear_ratio != 0 ? result.world->create_gear(a,b,c.gear_ratio)
                        : result.world->create_joint({a,b,c.anchor_a,c.anchor_b,c.linear_stiffness,c.angular_stiffness}));
                } else {
                    const SpringDesc d{a,b,c.anchor_a,c.anchor_b,c.stiffness,c.rest_length};
                    result.constraints.push_back(c.shear_stiffness != 0 || c.damping != 0
                        ? result.world->create_mounted_spring(d,c.shear_stiffness,c.damping)
                        : result.world->create_spring(d));
                }
            },
            constraint);
    for (const auto &mesh : scene.deformables)
        result.deformables.push_back(result.world->create_deformable(mesh.description));
    for (const auto &a : scene.attachments) {
        if (a.deformable >= result.deformables.size() || a.body >= result.bodies.size())
            throw std::invalid_argument("Scene attachment references a missing object");
        result.attachments.push_back(result.world->attach(result.deformables[a.deformable], a.node,
                                                          result.bodies[a.body], a.local_anchor));
    }
    for (const auto &command : scene.impulses) {
        if (command.body >= result.bodies.size())
            throw std::invalid_argument("Scene command references a missing body");
        result.world->enqueue(
            {result.bodies[command.body], command.impulse, command.point, command.step, command.point_space});
    }
    for (const auto &command : scene.kinematic_velocities) {
        if (command.body >= result.bodies.size())
            throw std::invalid_argument("Scene prescribed velocity references a missing body");
        result.world->enqueue_kinematic_velocity({result.bodies[command.body], command.velocity,
                                                command.angular_velocity, command.step});
    }
    return result;
}

std::string write_scene(const SceneDescription &scene) {
    // Validate through the real constructors, including references and physical
    // ranges. A rejected scene never partially mutates an existing world.
    auto validation = instantiate_scene(scene);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "FIDGETS_SCENE " << SceneDescription::version << "\nworld " << scene.world.timestep << ' '
        << scene.world.max_substeps << ' ' << scene.world.gravity_z << ' ' << scene.world.iterations << ' '
        << scene.world.damping << ' ' << scene.world.max_step_halvings << ' '
        << scene.world.max_interface_residual << "\nbodies " << scene.bodies.size() << '\n';
    for (const auto &entry : scene.bodies) {
        const auto &b = entry.description;
        out << "body " << std::quoted(entry.name) << ' ' << static_cast<int>(b.motion) << ' '
            << static_cast<int>(b.shape);
        vector(out, b.size);
        out << ' ' << b.density << ' ' << b.friction;
        vector(out, b.position);
        vector(out, b.velocity);
        vector(out, b.angular_velocity);
        out << ' ' << b.rotation.x << ' ' << b.rotation.y << ' ' << b.rotation.z << ' ' << b.rotation.w << ' '
            << b.filter.category << ' ' << b.filter.mask << ' ' << b.filter.group << '\n';
    }
    out << "constraints " << scene.constraints.size() << '\n';
    for (const auto &constraint : scene.constraints)
        std::visit(
            [&](const auto &c) {
                constexpr bool joint = std::is_same_v<std::decay_t<decltype(c)>, SceneJoint>;
                out << (joint ? "joint " : "spring ") << c.a << ' ' << c.b;
                vector(out, c.anchor_a);
                vector(out, c.anchor_b);
                if constexpr (joint) {
                    stiffness(out, c.linear_stiffness);
                    stiffness(out, c.angular_stiffness);
                    out << ' ' << c.gear_ratio;
                } else
                    out << ' ' << c.stiffness << ' ' << c.rest_length << ' ' << c.shear_stiffness << ' ' << c.damping;
                out << '\n';
            },
            constraint);
    out << "impulses " << scene.impulses.size() << '\n';
    for (const auto &c : scene.impulses) {
        out << "impulse " << c.body << ' ' << c.step;
        vector(out, c.impulse);
        vector(out, c.point);
        out << (c.point_space == PointSpace::local ? " local" : " world") << '\n';
    }
    out << "coupling " << scene.coupling_iterations << ' ' << scene.coupling_early_exit_tolerance << '\n';
    out << "deformables " << scene.deformables.size() << '\n';
    for (const auto &mesh : scene.deformables) {
        const auto &d = mesh.description;
        out << "deformable " << std::quoted(mesh.name) << ' ' << int(d.collision) << ' ' << d.edge_compliance
            << ' ' << d.volume_compliance << ' ' << d.friction << ' ' << d.filter.category << ' '
            << d.filter.mask << ' ' << d.filter.group << '\n';
        out << "nodes " << d.nodes.size() << '\n';
        for (const auto &n : d.nodes) {
            out << "node";
            vector(out, n.position);
            vector(out, n.velocity);
            out << ' ' << n.mass << '\n';
        }
        out << "edges " << d.edges.size() << '\n';
        for (auto e : d.edges)
            out << e[0] << ' ' << e[1] << '\n';
        out << "tetrahedra " << d.tetrahedra.size() << '\n';
        for (auto t : d.tetrahedra)
            out << t[0] << ' ' << t[1] << ' ' << t[2] << ' ' << t[3] << '\n';
        out << "surface " << d.surface.size() << '\n';
        for (auto t : d.surface)
            out << t[0] << ' ' << t[1] << ' ' << t[2] << '\n';
        out << "edge_materials " << d.edge_compliances.size();
        for (float c : d.edge_compliances)
            out << ' ' << c;
        out << "\nvolume_materials " << d.volume_compliances.size();
        for (float c : d.volume_compliances)
            out << ' ' << c;
        out << '\n';
    }
    out << "attachments " << scene.attachments.size() << '\n';
    for (const auto &a : scene.attachments) {
        out << "attachment " << a.deformable << ' ' << a.node << ' ' << a.body;
        vector(out, a.local_anchor);
        out << '\n';
    }
    const auto &g = scene.world.granular;
    out << "granular " << g.max_grains << ' ' << g.max_neighbors << ' ' << g.max_contacts << ' '
        << g.max_boundary_visits << ' ' << g.stability_fraction << ' ' << g.max_overlap_fraction << ' '
        << g.max_travel_fraction << '\n';
    out << "grains " << scene.grains.size() << '\n';
    for (const auto &entry : scene.grains) {
        const auto &d = entry.description;
        const auto &m = d.material;
        out << "grain " << std::quoted(entry.name);
        vector(out, d.position);
        vector(out, d.velocity);
        vector(out, d.angular_velocity);
        out << ' ' << d.rotation.x << ' ' << d.rotation.y << ' ' << d.rotation.z << ' ' << d.rotation.w << ' '
            << d.radius << ' ' << d.density << ' ' << m.normal_stiffness << ' ' << m.tangent_stiffness << ' '
            << m.normal_damping << ' ' << m.tangent_damping << ' ' << m.friction << ' ' << d.filter.category
            << ' ' << d.filter.mask << ' ' << d.filter.group << '\n';
    }
    out << "mpm_domains " << scene.mpm.size() << '\n';
    for (const auto &domain : scene.mpm) {
        out << "mpm " << std::quoted(domain.name);
        vector(out, domain.grid.origin);
        out << ' ' << domain.grid.spacing;
        for (auto axis : domain.grid.size) out << ' ' << axis;
        out << "\npoints " << domain.points.size() << '\n';
        for (const auto &p : domain.points) {
            out << "point";
            vector(out, p.position); vector(out, p.velocity);
            for (unsigned i = 0; i < 3; ++i) vector(out, p.affine[i]);
            for (unsigned i = 0; i < 3; ++i) vector(out, p.strain[i]);
            out << ' ' << p.mass << ' ' << p.rest_volume << ' ' << p.volume_ratio << ' '
                << p.material.shear_modulus << ' ' << p.material.lame_lambda << ' '
                << p.material.relaxation_rate << '\n';
        }
    }
    out << "kinematic_velocities " << scene.kinematic_velocities.size() << '\n';
    for (const auto &c : scene.kinematic_velocities) {
        out << "velocity " << c.body << ' ' << c.step;
        vector(out, c.velocity); vector(out, c.angular_velocity); out << '\n';
    }
    out << "end\n";
    auto result = out.str();
    if (result.size() > max_text)
        throw std::invalid_argument("Scene text exceeds 16 MiB");
    return result;
}

SceneDescription read_scene(std::string_view text) {
    if (text.size() > max_text)
        throw std::invalid_argument("Scene text exceeds 16 MiB");
    std::istringstream in{std::string(text)};
    in.imbue(std::locale::classic());
    expect(in, "FIDGETS_SCENE");
    int version;
    if (!(in >> version) || version < 1 || version > SceneDescription::version)
        throw std::invalid_argument("Unsupported scene version");
    SceneDescription scene;
    expect(in, "world");
    long long substeps;
    if (!(in >> scene.world.timestep >> substeps >> scene.world.gravity_z >> scene.world.iterations >>
          scene.world.damping) ||
        substeps < 1 || substeps > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Invalid scene world parameters");
    scene.world.max_substeps = static_cast<std::uint32_t>(substeps);
    if (version >= 3) {
        int halvings;
        if (!(in >> halvings >> scene.world.max_interface_residual) || halvings < 0 || halvings > 8)
            throw std::invalid_argument("Invalid scene retry policy");
        scene.world.max_step_halvings = static_cast<std::uint32_t>(halvings);
    } else {
        scene.world.max_step_halvings = 0; // Preserve version 1/2 fixed-step failure behaviour.
    }
    expect(in, "bodies");
    auto n = count(in, max_bodies);
    for (std::size_t i = 0; i < n; ++i) {
        expect(in, "body");
        SceneBody entry;
        int motion, shape;
        if (!(in >> std::quoted(entry.name) >> motion >> shape) || motion < 0 || motion > 2 || shape < 0 ||
            shape > 1)
            throw std::invalid_argument("Invalid scene body type");
        auto &b = entry.description;
        b.motion = static_cast<Motion>(motion);
        b.shape = static_cast<Shape>(shape);
        b.size = vector(in);
        if (!(in >> b.density >> b.friction))
            throw std::invalid_argument("Invalid material parameters");
        b.position = vector(in);
        b.velocity = vector(in);
        b.angular_velocity = vector(in);
        if (!(in >> b.rotation.x >> b.rotation.y >> b.rotation.z >> b.rotation.w))
            throw std::invalid_argument("Invalid rotation");
        if (version >= 2) {
            b.filter.category = static_cast<std::uint32_t>(count(in, UINT32_MAX));
            b.filter.mask = static_cast<std::uint32_t>(count(in, UINT32_MAX));
            long long group;
            if (!(in >> group) || group < INT32_MIN || group > INT32_MAX)
                throw std::invalid_argument("Invalid collision filter group");
            b.filter.group = static_cast<std::int32_t>(group);
        }
        scene.bodies.push_back(entry);
    }
    expect(in, "constraints");
    n = count(in, max_constraints);
    for (std::size_t i = 0; i < n; ++i) {
        std::string type;
        int a, b;
        if (!(in >> type >> a >> b))
            throw std::invalid_argument("Invalid scene constraint");
        auto ra = vector(in), rb = vector(in);
        if (type == "joint") {
            const auto linear = stiffness(in), angular = stiffness(in);
            SceneJoint c{a,b,ra,rb,linear,angular};
            if (version >= 8 && !(in >> c.gear_ratio)) throw std::invalid_argument("Invalid gear ratio");
            scene.constraints.push_back(c);
        } else if (type == "spring") {
            float k, rest;
            if (!(in >> k >> rest))
                throw std::invalid_argument("Invalid scene spring");
            SceneSpring c{a,b,ra,rb,k,rest};
            if (version >= 8 && !(in >> c.shear_stiffness >> c.damping)) throw std::invalid_argument("Invalid spring mount");
            scene.constraints.push_back(c);
        } else
            throw std::invalid_argument("Unsupported scene constraint type");
    }
    expect(in, "impulses");
    n = count(in, max_commands);
    for (std::size_t i = 0; i < n; ++i) {
        expect(in, "impulse");
        const auto body = count(in, max_bodies);
        std::string step_token;
        if (!(in >> step_token) || step_token.empty() ||
            step_token.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("Invalid command step");
        std::size_t used = 0;
        const auto step = std::stoull(step_token, &used);
        if (used != step_token.size())
            throw std::invalid_argument("Invalid command step");
        auto impulse = vector(in), point = vector(in);
        auto space = PointSpace::world;
        if (version >= 9) {
            std::string token;
            if (!(in >> token) || (token != "world" && token != "local"))
                throw std::invalid_argument("Invalid impulse point space");
            if (token == "local") space = PointSpace::local;
        }
        scene.impulses.push_back({static_cast<std::uint32_t>(body), step, impulse, point, space});
    }
    if (version >= 4) {
        expect(in, "coupling");
        if (!(in >> scene.coupling_iterations >> scene.coupling_early_exit_tolerance))
            throw std::invalid_argument("Invalid coupling policy");
        expect(in, "deformables");
        auto meshes = count(in, max_meshes);
        std::size_t total_nodes = 0, total_topology = 0, total_faces = 0;
        for (std::size_t i = 0; i < meshes; ++i) {
            expect(in, "deformable");
            SceneDeformable mesh;
            auto &d = mesh.description;
            int collision;
            if (!(in >> std::quoted(mesh.name) >> collision >> d.edge_compliance >> d.volume_compliance >>
                  d.friction) ||
                collision < 0 || collision > 4)
                throw std::invalid_argument("Invalid deformable material/type");
            d.collision = static_cast<DeformableDesc::Collision>(collision);
            d.filter.category = count(in, UINT32_MAX);
            d.filter.mask = count(in, UINT32_MAX);
            long long group;
            if (!(in >> group) || group < INT32_MIN || group > INT32_MAX)
                throw std::invalid_argument("Invalid deformable filter group");
            d.filter.group = static_cast<std::int32_t>(group);
            expect(in, "nodes");
            auto nodes = count(in, max_nodes - total_nodes);
            total_nodes += nodes;
            for (std::size_t k = 0; k < nodes; ++k) {
                expect(in, "node");
                DeformableNodeDesc node;
                node.position = vector(in);
                node.velocity = vector(in);
                if (!(in >> node.mass))
                    throw std::invalid_argument("Invalid node mass");
                d.nodes.push_back(node);
            }
            const auto topology = [&](const char *name, auto &output, std::size_t &total) {
                expect(in, name);
                auto size = count(in, max_topology - total);
                total += size;
                for (std::size_t k = 0; k < size; ++k) {
                    typename std::decay_t<decltype(output)>::value_type ids;
                    for (auto &id : ids)
                        id = count(in, nodes ? nodes - 1 : 0);
                    output.push_back(ids);
                }
            };
            topology("edges", d.edges, total_topology);
            topology("tetrahedra", d.tetrahedra, total_topology);
            topology("surface", d.surface, total_faces);
            const auto materials = [&](const char *name, auto &values, std::size_t size) {
                expect(in, name);
                auto n = count(in, size);
                if (n && n != size)
                    throw std::invalid_argument("Invalid deformable material count");
                for (std::size_t k = 0; k < n; ++k) {
                    float value;
                    if (!(in >> value))
                        throw std::invalid_argument("Invalid compliance");
                    values.push_back(value);
                }
            };
            materials("edge_materials", d.edge_compliances, d.edges.size());
            materials("volume_materials", d.volume_compliances, d.tetrahedra.size());
            scene.deformables.push_back(std::move(mesh));
        }
        expect(in, "attachments");
        auto attachments = count(in, max_constraints);
        for (std::size_t i = 0; i < attachments; ++i) {
            expect(in, "attachment");
            SceneAttachment a;
            a.deformable = count(in, max_meshes);
            a.node = count(in, max_nodes);
            a.body = count(in, max_bodies);
            a.local_anchor = vector(in);
            scene.attachments.push_back(a);
        }
    } else
        scene.coupling_early_exit_tolerance = 1e-6f;
    if (version >= 5) {
        expect(in, "granular");
        auto &g = scene.world.granular;
        g.max_grains = count(in, 131072);
        g.max_neighbors = count(in, 1048576);
        g.max_contacts = count(in, 1048576);
        g.max_boundary_visits = count(in, 16777216);
        if (!(in >> g.stability_fraction >> g.max_overlap_fraction >> g.max_travel_fraction))
            throw std::invalid_argument("Invalid granular stability policy");
        expect(in, "grains");
        auto grains = count(in, 131072);
        for (std::size_t i = 0; i < grains; ++i) {
            expect(in, "grain");
            SceneGrain entry;
            auto &d = entry.description;
            auto &m = d.material;
            if (!(in >> std::quoted(entry.name)))
                throw std::invalid_argument("Invalid grain name");
            d.position = vector(in);
            d.velocity = vector(in);
            d.angular_velocity = vector(in);
            if (!(in >> d.rotation.x >> d.rotation.y >> d.rotation.z >> d.rotation.w >> d.radius >>
                  d.density >> m.normal_stiffness >> m.tangent_stiffness >> m.normal_damping >>
                  m.tangent_damping >> m.friction))
                throw std::invalid_argument("Invalid grain material");
            d.filter.category = count(in, UINT32_MAX);
            d.filter.mask = count(in, UINT32_MAX);
            long long group;
            if (!(in >> group) || group < INT32_MIN || group > INT32_MAX)
                throw std::invalid_argument("Invalid grain filter group");
            d.filter.group = group;
            scene.grains.push_back(entry);
        }
    }
    if (version >= 6) {
        expect(in, "mpm_domains");
        const auto domains = count(in, 4096);
        std::size_t total_points = 0;
        for (std::size_t i = 0; i < domains; ++i) {
            expect(in, "mpm");
            SceneMpm domain;
            if (!(in >> std::quoted(domain.name)))
                throw std::invalid_argument("Invalid MPM domain name");
            domain.grid.origin = vector(in);
            if (!(in >> domain.grid.spacing))
                throw std::invalid_argument("Invalid MPM grid spacing");
            for (auto &axis : domain.grid.size) axis = count(in, 128);
            expect(in, "points");
            const auto points = count(in, 65536 - total_points);
            total_points += points;
            for (std::size_t j = 0; j < points; ++j) {
                expect(in, "point");
                MpmPoint p;
                p.position = vector(in); p.velocity = vector(in);
                for (unsigned row = 0; row < 3; ++row) p.affine[row] = vector(in);
                for (unsigned row = 0; row < 3; ++row) p.strain[row] = vector(in);
                if (!(in >> p.mass >> p.rest_volume >> p.volume_ratio >> p.material.shear_modulus >>
                      p.material.lame_lambda >> p.material.relaxation_rate))
                    throw std::invalid_argument("Invalid MPM particle properties");
                domain.points.push_back(p);
            }
            scene.mpm.push_back(std::move(domain));
        }
    }
    if (version >= 7) {
        expect(in, "kinematic_velocities");
        const auto total = count(in, max_commands - scene.impulses.size());
        for (std::size_t i = 0; i < total; ++i) {
            expect(in, "velocity");
            const auto body = count(in, max_bodies);
            std::string token;
            if (!(in >> token) || token.empty() || token.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("Invalid prescribed velocity step");
            const auto step = std::stoull(token);
            auto linear = vector(in), angular = vector(in);
            scene.kinematic_velocities.push_back({static_cast<std::uint32_t>(body), step, linear, angular});
        }
    }
    expect(in, "end");
    in >> std::ws;
    if (!in.eof())
        throw std::invalid_argument("Unexpected trailing scene content");
    auto validation = instantiate_scene(scene);
    return scene;
}
} // namespace fidgets::physics
