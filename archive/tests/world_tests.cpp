#include "avbd_toy.hpp"
#include "physics_engine/scene.hpp"
#include "physics_engine/scheduler.hpp"
#include "physics_engine/world.hpp"
#include "scenes/rigid_recipes.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool value, const char *message) {
    if (!value) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
template <class F> void rejects(F operation, const char *message) {
    bool threw = false;
    try {
        operation();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, message);
}
bool close(avbd::float3 a, avbd::float3 b, float tolerance = 1e-4f) {
    return avbd::length(a - b) < tolerance;
}
void lifecycle() {
    PhysicsWorld world, other;
    auto a = world.create_body({});
    require(!other.contains(a), "Foreign world handle accepted");
    rejects([&] { other.state(a); }, "Foreign body state query succeeded");
    BodyDesc desc;
    desc.position = {2, 0, 0};
    auto b = world.create_body(desc);
    new avbd::Joint(&world.reference_solver(), &world.reference_body(a), &world.reference_body(b), {1, 0, 0},
                    {-1, 0, 0});
    world.enqueue({a, {1, 0, 0}, {}, 2});
    require(world.remove_body(a), "Body removal failed");
    require(world.reference_solver().forces == nullptr, "Body removal retained an incident force");
    auto replacement = world.create_body({});
    require(replacement != a && !world.contains(a), "Reused slot revived a stale handle");
    for (int i = 0; i < 3; ++i)
        world.step();
    require(world.rejected_commands() == 1, "Stale queued command was not rejected");
    require(std::abs(world.state(replacement).velocity.x) < 1e-6f, "Stale impulse affected replacement");
    world.clear();
    auto after_reset = world.create_body({});
    require(!world.contains(replacement) && after_reset != replacement, "Reset revived an old handle");
    require(world.command_log().empty() && world.time() == 0, "Reset retained clock/commands");
    require(!world.remove_body(b), "Stale removal succeeded");
}
void clock_and_replay() {
    WorldConfig config;
    config.gravity_z = config.damping = 0;
    config.max_substeps = 2;
    PhysicsWorld a(config), b(config);
    BodyDesc desc;
    desc.velocity = {1, 0, 0};
    auto ha = a.create_body(desc), hb = b.create_body(desc);
    a.enqueue({ha, {0, 1, 0}, {0, 0, .25f}, 7});
    auto first = a.advance(.1);
    require(first.steps == 2 && first.pending_time > .08, "Scheduler discarded excess frame time");
    auto paused = a.advance(1, true);
    require(paused.steps == 0 && paused.pending_time == first.pending_time, "Pause consumed/added time");
    while (a.pending_time() > config.timestep * .5)
        a.advance(0);
    require(a.step_count() == 12 && std::abs(a.time() - .1) < 1e-12, "Clock lost substeps");
    for (auto command : a.command_log()) {
        command.body = hb;
        b.enqueue(command);
    }
    for (int i = 0; i < 12; ++i)
        b.advance(config.timestep);
    require(close(a.state(ha).position, b.state(hb).position) &&
                close(a.state(ha).angular_velocity, b.state(hb).angular_velocity),
            "Command replay depends on render frame partitioning");
    require(a.state(ha).angular_velocity.x < -.1f, "Off-centre impulse did not produce torque");
}
void prescribed_motion() {
    WorldConfig config;
    config.gravity_z = config.damping = 0;
    PhysicsWorld world(config);
    BodyDesc desc;
    desc.motion = Motion::kinematic;
    desc.velocity = {1, 0, 0};
    auto moving = world.create_body(desc);
    desc.motion = Motion::fixed;
    desc.velocity = {};
    desc.position = {5, 0, 0};
    auto fixed = world.create_body(desc);
    for (int i = 0; i < 120; ++i)
        world.step();
    require(close(world.state(moving).position, {1, 0, 0}) && close(world.state(fixed).position, {5, 0, 0}),
            "Static and kinematic motion are not distinct");
    rejects([&] { world.enqueue({moving, {1, 0, 0}, {}, 120}); }, "Impulse accepted for kinematic body");
}
void submission_budget() {
    double pending = 0;
    unsigned submitted = 0;
    const auto submit = [&] { ++submitted; };
    require(submit_intervals(pending, .5, .01, 12, false, submit) == 12 && submitted == 12 &&
                std::abs(pending - .38) < 1e-12,
            "Long frame discarded time or exceeded the submission budget");
    const auto before = pending;
    require(submit_intervals(pending, 10, .01, 12, true, submit) == 0 && pending == before,
            "Paused scheduler added or consumed queued time");
    for (unsigned frame = 0; frame < 4; ++frame)
        submit_intervals(pending, 0, .01, 12, false, submit);
    require(submitted == 50 && pending < 1e-12, "Scheduler failed to drain retained elapsed time");
    pending = .035;
    unsigned attempted = 0;
    rejects(
        [&] {
            submit_intervals(pending, 0, .01, 12, false, [&] {
                if (++attempted == 2)
                    throw std::runtime_error("Submission failed");
            });
        },
        "Submission exception was swallowed");
    require(attempted == 2 && std::abs(pending - .025) < 1e-12, "Rejected submission consumed queued time");
    const auto rejected_pending = pending;
    rejects([&] { submit_intervals(pending, -.1, .01, 12, false, submit); },
            "Negative elapsed time accepted");
    rejects([&] { submit_intervals(pending, INFINITY, .01, 12, false, submit); },
            "Infinite elapsed time accepted");
    require(pending == rejected_pending, "Invalid elapsed time changed the backlog");
    rejects([&] { submit_intervals(pending, 0, 0, 12, false, submit); }, "Zero interval accepted");
    rejects([&] { submit_intervals(pending, 0, .01, 0, false, submit); }, "Zero submission budget accepted");
}
void shared_assemblies() {
    PhysicsWorld world;
    BodyDesc floor;
    floor.motion = Motion::fixed;
    floor.size = {10, 8, .2f};
    floor.position = {0, 0, -.1f};
    world.create_body(floor);
    auto left = scenes::tower(world, {-1.5f, 0, 0}, 3);
    auto right = scenes::tower(world, {1.5f, 0, 0}, 4);
    auto bob = scenes::pendulum(world, {0, 0, 3}, 1.2f).front();
    const auto initial = world.state(bob).position;
    world.enqueue({bob, {.15f, 0, 0}, initial, 0});
    for (int i = 0; i < 360; ++i)
        world.advance(1.0 / 120);
    require(world.bodies().size() == 9 && world.step_count() == 360, "Assemblies do not share one world");
    for (auto id : world.bodies()) {
        const auto state = world.state(id);
        require(std::isfinite(state.position.z) && state.position.z > -.2f, "Shared assembly escaped floor");
    }
    require(std::abs(world.state(left.back()).position.z - 1.5f) < .05f &&
                std::abs(world.state(right.back()).position.z - 2.1f) < .05f,
            "Coexisting towers lost support");
    require(avbd::length(world.state(bob).position - initial) > .01f,
            "Pendulum did not move on shared clock");
    AvbdToy toy;
    toy.set_scene(AvbdToy::Scene::folding_shapes);
    int count = 0;
    for (auto *body = toy.solver().bodies; body; body = body->next) {
        require(toy.world().contains(toy.world().id_of(body)), "Legacy recipe bypassed world ownership");
        ++count;
    }
    require(toy.world().bodies().size() == static_cast<std::size_t>(count), "World duplicated toy state");
}
void collision_board() {
    const auto scene = scenes::rigid_collision_board();
    for (bool driven : {false, true}) {
        auto description = scene;
        if (!driven)
            description.impulses.clear();
        auto instance = instantiate_scene(description);
        for (unsigned step = 1; step <= 1200; ++step) {
            instance.world->step();
            require(instance.world->step_count() == step, "Collision board lost accepted time");
            if (step != 120 && step != 600 && step != 1200)
                continue;
            float displacement = 0;
            for (unsigned i = 4; i < 10; ++i) {
                const auto p = instance.world->state(instance.bodies[i]).position;
                require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && p.z > -.1f,
                        "Collision board blocks escaped the tray");
                displacement = std::max(displacement, std::abs(p.x - scene.bodies[i].description.position.x));
            }
            require(driven ? displacement > .05f : displacement < .005f,
                    driven ? "Pendulum did not transfer motion into the tower"
                           : "Unforced collision board developed horizontal tower motion");
        }
    }
}
void invalid_input() {
    PhysicsWorld world;
    BodyDesc desc;
    desc.density = -1;
    rejects([&] { world.create_body(desc); }, "Negative density accepted");
    desc = {};
    desc.shape = Shape::sphere;
    desc.size.y = 2;
    rejects([&] { world.create_body(desc); }, "Non-spherical sphere accepted");
    desc = {};
    desc.density = std::numeric_limits<float>::max();
    desc.size = {2, 2, 2};
    rejects([&] { world.create_body(desc); }, "Overflowing mass accepted");
    rejects([&] { world.advance(std::numeric_limits<double>::infinity()); }, "Infinite time accepted");
    WorldConfig config;
    config.backend = Backend::gpu;
    rejects([&] { PhysicsWorld unsupported(config); }, "Unimplemented world backend silently accepted");
    config = {};
    config.max_step_halvings = 9;
    rejects([&] { PhysicsWorld invalid(config); }, "Unbounded retry schedule accepted");
    config = {};
    config.max_interface_residual = -1;
    rejects([&] { PhysicsWorld invalid(config); }, "Negative interface tolerance accepted");
    config.max_interface_residual = NAN;
    rejects([&] { PhysicsWorld invalid(config); }, "Non-finite interface tolerance accepted");
    config = {};
    config.timestep = 1e-30;
    rejects([&] { PhysicsWorld invalid(config); }, "Unrepresentable retry timestep accepted");
}
void managed_constraints() {
    PhysicsWorld world, foreign;
    auto a = world.create_body({});
    BodyDesc desc;
    desc.position = {2, 0, 0};
    auto b = world.create_body(desc);
    auto joint = world.create_joint({a, b, {1, 0, 0}, {-1, 0, 0}});
    require(world.contains(joint) && !foreign.contains(joint), "Constraint handle leaked across worlds");
    require(world.remove_constraint(joint) && !world.remove_constraint(joint),
            "Constraint removal is not generation checked");
    auto spring = world.create_spring({a, b, {}, {}, 10, 2});
    require(world.contains(spring) && !world.contains(joint), "Constraint slot reuse revived a stale handle");
    world.remove_body(a);
    require(!world.contains(spring) && world.reference_solver().forces == nullptr,
            "Body removal retained managed constraint");
    rejects([&] { world.create_joint({{}, a, {}, {}}); }, "Stale endpoint accepted");
    rejects([&] { world.create_joint({b, b, {}, {}}); }, "Self joint accepted");
    auto anchor = world.create_joint({{}, b, {2, 0, 0}, {}});
    world.clear();
    require(!world.contains(anchor), "Reset retained constraint handle");
}
void scene_roundtrip() {
    SceneDescription scene;
    scene.world.damping = .3f;
    scene.world.max_step_halvings = 5;
    scene.world.max_interface_residual = .0001f;
    BodyDesc floor;
    floor.motion = Motion::fixed;
    floor.size = {8, 8, .2f};
    floor.position = {0, 0, -.1f};
    scene.bodies.push_back({"floor", floor});
    BodyDesc ball;
    ball.shape = Shape::sphere;
    ball.size = {.4f, .4f, .4f};
    ball.position = {0, 0, 2};
    scene.bodies.push_back({"red \"pendulum\"", ball});
    ball.position = {2, 0, 2};
    scene.bodies.push_back({"spring bob", ball});
    scene.constraints.push_back(SceneJoint{-1, 1, {0, 0, 3}, {0, 0, 1}});
    scene.constraints.push_back(SceneSpring{-1, 2, {2, 0, 3}, {}, 20, 1});
    scene.impulses.push_back({1, 10, {.06f, 0, 0}, {0, 0, 2}});
    scene.impulses.push_back({2, 60, {0, .08f, 0}, {2, 0, 2.1f}});
    const auto text = write_scene(scene);
    const auto decoded = read_scene(text);
    require(decoded.world.max_step_halvings == 5 && decoded.world.max_interface_residual == .0001f,
            "Scene round trip lost its timestep acceptance policy");
    require(write_scene(decoded) == text, "Scene round trip changed physical parameters or names");
    auto a = instantiate_scene(scene), b = instantiate_scene(decoded);
    require(a.bodies[1] != b.bodies[1], "Portable scene reused process-local handles");
    for (int i = 0; i < 600; ++i) {
        a.world->advance(1.0 / 120);
        if (i % 2 == 1)
            b.world->advance(1.0 / 60);
    }
    for (std::size_t i = 0; i < a.bodies.size(); ++i) {
        require(close(a.world->state(a.bodies[i]).position, b.world->state(b.bodies[i]).position),
                "Serialized joint/spring replay diverged across frame schedules");
    }
    require(avbd::length(a.world->state(a.bodies[1]).position - scene.bodies[1].description.position) > .005f,
            "Replay fixture did not simulate");
    for (const auto &bad :
         {std::string("FIDGETS_SCENE 999\n"), text + "unexpected\n", text.substr(0, text.size() / 2)})
        rejects([&] { read_scene(bad); }, "Invalid/truncated scene accepted");
    auto broken = scene;
    std::get<SceneJoint>(broken.constraints[0]).b = 999;
    rejects([&] { write_scene(broken); }, "Missing constraint endpoint serialized");
    broken = scene;
    broken.impulses[0].body = 0;
    rejects([&] { instantiate_scene(broken); }, "Scene applied impulse to fixed body");
    auto excessive = text;
    auto where = excessive.find("bodies 3");
    excessive.replace(where, 8, "bodies 999999999");
    rejects([&] { read_scene(excessive); }, "Unbounded scene count accepted");
    rejects([&] { instantiate_scene(scene, Backend::gpu); },
            "Scene silently downgraded requested GPU backend");
}
void elastic_materials() {
    const auto simulate = [](const DeformableDesc &desc) {
        DeformableDomain domain(desc);
        std::vector<NodeTarget> targets;
        std::vector<SurfaceTarget> contacts;
        for (int i = 0; i < 20; ++i) {
            domain.predict(.01f, -4);
            domain.solve(.01f, 8, targets, contacts);
            domain.finish(.01f, 0);
        }
        require(domain.finite_state(), "Per-constraint material produced non-finite state");
        return domain.nodes().back().position;
    };
    DeformableDesc edge;
    edge.nodes = {{{0, 0, 2}, {}, 0}, {{0, 0, 1}, {}, 1}};
    edge.edges = {{0, 1}};
    edge.edge_compliance = 1;
    const auto soft_edge = simulate(edge);
    edge.edge_compliances = {0};
    require(close(simulate(edge), {0, 0, 1}, 1e-6f) && soft_edge.z < .95f,
            "Edge override did not replace the scalar material");
    DeformableDesc tet;
    tet.nodes = {{{0, 0, 0}, {}, 0}, {{1, 0, 0}, {}, 0}, {{0, 1, 0}, {}, 0}, {{0, 0, 1}, {}, 1}};
    tet.tetrahedra = {{0, 1, 2, 3}};
    tet.volume_compliance = 1;
    const auto soft_tet = simulate(tet);
    tet.volume_compliances = {0};
    require(close(simulate(tet), {0, 0, 1}, 1e-6f) && soft_tet.z < .95f,
            "Volume override did not replace the scalar material");
    for (const auto &invalid : {std::vector<float>{0, 0}, std::vector<float>{-1}, std::vector<float>{NAN},
                                std::vector<float>{INFINITY}}) {
        edge.edge_compliances = invalid;
        tet.volume_compliances = invalid;
        rejects([&] { DeformableDomain bad(edge); }, "Invalid edge material accepted");
        rejects([&] { DeformableDomain bad(tet); }, "Invalid volume material accepted");
    }
}
void elastic_mechanism_board() {
    auto scene = scenes::elastic_mechanism_board();
    scene.impulses.clear();
    auto loaded = instantiate_scene(scene), empty = instantiate_scene(scene);
    auto reference_scene = scene;
    reference_scene.world.iterations = reference_scene.coupling_iterations = 8;
    auto refined = instantiate_scene(reference_scene);
    empty.world->remove_body(empty.bodies[2]);
    empty.world->remove_body(empty.bodies[3]);
    float low_loaded = 10, low_empty = 10, low_refined = 10;
    for (unsigned step = 0; step < 600; ++step) {
        auto *running = &loaded;
        try {
            loaded.world->step();
            running = &empty;
            empty.world->step();
            running = &refined;
            refined.world->step();
        } catch (const std::exception &error) {
            std::cerr << "Mixed board rejected at step=" << step << " loaded=" << (running == &loaded) << ": "
                      << error.what() << '\n';
            for (auto id : running->world->bodies()) {
                const auto state = running->world->state(id);
                std::cerr << "body=" << id.slot << " z=" << state.position.z
                          << " speed=" << avbd::length(state.velocity)
                          << " spin=" << avbd::length(state.angular_velocity) << '\n';
            }
            throw;
        }
        const auto z = loaded.world->state(loaded.bodies[1]).position.z;
        if (!(z > .6f && z < 2.8f))
            std::cerr << "Mixed platform step=" << step << " z=" << z << '\n';
        require(z > .6f && z < 2.8f, "Shared elastic platform left its supporting frame");
        for (const auto &constraint : scene.constraints) {
            const auto &j = std::get<SceneJoint>(constraint);
            const auto point = [&](int body, avbd::float3 local) {
                if (body < 0)
                    return local;
                const auto state = loaded.world->state(loaded.bodies[body]);
                return avbd::transform(state.position, state.rotation, local);
            };
            const float gap = avbd::length(point(j.a, j.anchor_a) - point(j.b, j.anchor_b));
            if (gap >= .01f) {
                std::cerr << "Mixed board joint step=" << step << " a=" << j.a << " b=" << j.b
                          << " gap=" << gap << '\n';
                for (auto *force = loaded.world->reference_solver().forces; force; force = force->next)
                    if (auto *joint = dynamic_cast<avbd::Joint *>(force))
                        std::cerr << "joint k=" << joint->stiffnessLin << " penalty=" << joint->penaltyLin.x
                                  << ',' << joint->penaltyLin.y << ',' << joint->penaltyLin.z << '\n';
            }
            require(gap < .01f, "Mixed board rigid joint drift exceeds 1 cm");
        }
        require(loaded.world->coupling_error() < .01f, "Mixed board interface gap exceeds 1 cm");
        if (step < 240) {
            low_loaded = std::min(low_loaded, z);
            low_empty = std::min(low_empty, empty.world->state(empty.bodies[1]).position.z);
            low_refined = std::min(low_refined, refined.world->state(refined.bodies[1]).position.z);
        }
        for (unsigned body : {2u, 3u, 4u}) {
            if (loaded.world->state(loaded.bodies[body]).position.z <= .1f) {
                const auto p = loaded.world->state(loaded.bodies[body]).position;
                std::cerr << "Mixed scene step=" << step << " body=" << body << " position=" << p.x << ','
                          << p.y << ',' << p.z << '\n';
            }
            require(loaded.world->state(loaded.bodies[body]).position.z > .1f,
                    "Mixed scene load escaped the floor");
        }
        for (unsigned mesh = 0; mesh < 4; ++mesh) {
            const auto &nodes = loaded.world->deformable(loaded.deformables[mesh]).nodes();
            require(close(nodes[0].position, scene.deformables[mesh].description.nodes[0].position, 1e-6f),
                    "Mixed scene fixed support moved");
        }
    }
    require(low_loaded < low_empty - .003f, "Falling rigid loads did not stretch elastic supports");
    require(std::abs(low_loaded - low_refined) < .002f,
            "Mechanism material response differs by more than 2 mm from refined solve");
    auto driven = instantiate_scene(scene), control = instantiate_scene(scene);
    driven.world->enqueue({driven.bodies[4], {.15f, 0, 0}, {-1.9f, 0, 1.1f}, 0});
    float transferred = 0;
    for (unsigned step = 0; step < 120; ++step) {
        driven.world->step();
        control.world->step();
        transferred = std::max(transferred, avbd::length(driven.world->state(driven.bodies[1]).position -
                                                         control.world->state(control.bodies[1]).position));
    }
    require(transferred > .005f, "Pendulum impulse did not reach platform through elastic link");
    std::cout << "Elastic mechanism: loaded sag=" << 1.3f - low_loaded << " empty sag=" << 1.3f - low_empty
              << " transferred displacement=" << transferred
              << " refinement error=" << std::abs(low_loaded - low_refined) << '\n';
}
void elastic_scene_roundtrip() {
    SceneDescription scene;
    scene.world.gravity_z = -4;
    scene.world.damping = .1f;
    scene.world.max_step_halvings = 0;
    scene.coupling_iterations = 16;
    BodyDesc ball;
    ball.shape = Shape::sphere;
    ball.size = {.2f, .2f, .2f};
    ball.position = {0, 0, 1};
    scene.bodies.push_back({"attached bob", ball});
    DeformableDesc edge;
    edge.nodes = {{{0, 0, 2}, {}, 0}, {{0, 0, 1}, {}, .1f}};
    edge.edges = {{0, 1}};
    edge.edge_compliances = {.002f};
    edge.filter = {2, 5, -2};
    scene.deformables.push_back({"support \"red\"", edge});
    DeformableDesc tet;
    tet.nodes = {
        {{3, 0, 2}, {}, .1f}, {{4, 0, 2}, {}, .2f}, {{3, 1, 2}, {}, .3f}, {{3, 0, 3}, {.1f, 0, 0}, .4f}};
    tet.tetrahedra = {{0, 1, 2, 3}};
    tet.surface = {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
    tet.volume_compliances = {.0001f};
    scene.deformables.push_back({"free tet", tet});
    scene.attachments.push_back({0, 1, 0, {}});
    scene.impulses.push_back({0, 10, {.001f, 0, 0}, {0, 0, 1}});
    const auto text = write_scene(scene);
    const auto decoded = read_scene(text);
    require(write_scene(decoded) == text && decoded.coupling_iterations == 16 &&
                decoded.coupling_early_exit_tolerance == 0,
            "Elastic scene lost materials, topology, names or coupling policy");
    auto a = instantiate_scene(scene), b = instantiate_scene(decoded);
    require(a.deformables.size() == 2 && a.attachments.size() == 1 &&
                !(a.deformables[0] == b.deformables[0]) && !b.world->contains(a.deformables[0]) &&
                !b.world->contains(a.attachments[0]),
            "Elastic scene handles escaped their world");
    for (int i = 0; i < 100; ++i) {
        a.world->advance(1.0 / 120);
        if (i % 2 == 1)
            b.world->advance(1.0 / 60);
    }
    require(a.world->step_count() == 100 && b.world->step_count() == 100 &&
                close(a.world->state(a.bodies[0]).position, b.world->state(b.bodies[0]).position),
            "Authored attachment replay diverged across frame schedules");
    for (std::size_t mesh = 0; mesh < a.deformables.size(); ++mesh) {
        const auto &an = a.world->deformable(a.deformables[mesh]).nodes();
        const auto &bn = b.world->deformable(b.deformables[mesh]).nodes();
        for (std::size_t i = 0; i < an.size(); ++i)
            require(close(an[i].position, bn[i].position) && close(an[i].velocity, bn[i].velocity),
                    "Elastic replay diverged across frame schedules");
    }
    require(a.world->deformable(a.deformables[1]).nodes()[0].position.z < 1,
            "Authored free mesh did not advance");
    a.world->clear();
    require(!a.world->contains(a.deformables[0]) && !a.world->contains(a.attachments[0]),
            "Scene reset retained mesh or attachment handles");
    const auto replace = [&](const std::string &from, const std::string &to) {
        auto bad = text;
        const auto at = bad.find(from);
        require(at != std::string::npos, "Malformed scene fixture token missing");
        bad.replace(at, from.size(), to);
        rejects([&] { read_scene(bad); }, "Invalid elastic scene text accepted");
    };
    replace("nodes 2", "nodes 131073");
    replace("deformables 2", "deformables 4097");
    replace("edge_materials 1", "edge_materials 2");
    replace("volume_materials 1", "volume_materials 2");
    replace("attachment 0 1 0", "attachment 2 1 0");
    replace("attachment 0 1 0", "attachment 0 9 0");
    replace("attachment 0 1 0", "attachment 0 1 9");
    replace("edges 1\n0 1", "edges 1\n0 2");
    replace("coupling 16 0", "coupling 0 0");
    replace("coupling 16 0", "coupling 16 -1");
    auto invalid = scene;
    invalid.deformables[0].name.assign(257, 'x');
    rejects([&] { write_scene(invalid); }, "Oversized mesh name serialized");
    invalid = scene;
    invalid.deformables[0].description.collision = DeformableDesc::Collision::surface;
    rejects([&] { instantiate_scene(invalid); }, "Unsupported mesh collision silently accepted");
    for (int version = 1; version <= 3; ++version) {
        const auto legacy =
            read_scene("FIDGETS_SCENE " + std::to_string(version) + "\nworld 0.01 12 -4 8 0.1" +
                       (version == 3 ? " 2 0.001" : "") + "\nbodies 0\nconstraints 0\nimpulses 0\nend\n");
        require(legacy.deformables.empty() && legacy.attachments.empty() &&
                    legacy.world.max_step_halvings == (version == 3 ? 2u : 0u) &&
                    legacy.coupling_early_exit_tolerance == 1e-6f,
                "Legacy scene changed its coupling/retry policy");
    }
}
void mixed_tray_stress() {
    for (bool membrane : {true, false}) {
        auto scene = membrane ? scenes::mixed_granular_tray() : scenes::granular_platform();
        scene.world.max_step_halvings = 6; // Live CPU fallback policy.
        auto instance = instantiate_scene(scene);
        const unsigned steps = membrane ? 160000 : 9600, cadence = membrane ? 2000 : 120;
        const float impulse = membrane ? .75f : 40.f; // Five live nudges, every .25 seconds.
        for (unsigned step = 0; step < steps; ++step) {
            if (step % cadence == 0) {
                auto id = instance.bodies[membrane ? 1 : 0];
                instance.world->enqueue({id, {(step / cadence) % 2 ? -impulse : impulse, 0, 0},
                                         instance.world->state(id).position, step});
            }
            instance.world->step();
        }
        require(instance.world->step_count() == steps, "Tray heavy nudges must keep accepting time");
    }
}
void elastic_contact_tray() {
    const auto scene = scenes::elastic_contact_tray();
    require(write_scene(read_scene(write_scene(scene))) == write_scene(scene), "Tray recipe round trip");
    auto unloaded_scene = scene;
    unloaded_scene.bodies.erase(unloaded_scene.bodies.begin() + 3, unloaded_scene.bodies.begin() + 5);
    auto loaded = instantiate_scene(scene), unloaded = instantiate_scene(unloaded_scene);
    for (unsigned i = 0; i < 600; ++i) {
        loaded.world->step(); unloaded.world->step();
    }
    const auto centre = [&](auto &instance) {
        return instance.world->deformable(instance.deformables[0]).nodes()[4].position.z;
    };
    require(centre(loaded) < centre(unloaded) - .01f && centre(loaded) > 1,
            "Falling rigid loads must compress and remain supported by the elastic mesh");
    for (unsigned i = 1; i <= 2; ++i)
        require(loaded.world->state(loaded.bodies[i]).position.z <
                    unloaded.world->state(unloaded.bodies[i]).position.z - .005f,
                "Elastic contact load must reach both movable rigid supports");
    for (unsigned i = 3; i <= 4; ++i)
        require(loaded.world->state(loaded.bodies[i]).position.z > centre(loaded) + .2f,
                "Balls must rest on the elastic tray, not the catch floor");
}
} // namespace
int main() {
    lifecycle();
    clock_and_replay();
    submission_budget();
    prescribed_motion();
    shared_assemblies();
    collision_board();
    invalid_input();
    managed_constraints();
    scene_roundtrip();
    elastic_materials();
    elastic_scene_roundtrip();
    elastic_mechanism_board();
    elastic_contact_tray();
    mixed_tray_stress();
    std::cout << "Shared world lifecycle, replay, clock and assembly checks passed\n";
}
