#include "physics_engine/pointer.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace fidgets::physics;
using fidgets::avbd::float3;
namespace {
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
template <class F> void rejects(F fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Invalid pointer input accepted");
}
WorldConfig configuration() {
    WorldConfig c;
    c.gravity_z = c.damping = 0;
    c.timestep = .01;
    c.iterations = 8;
    c.max_step_halvings = 0;
    return c;
}
void queries() {
    PhysicsWorld world(configuration());
    BodyDesc b;
    b.shape = Shape::sphere;
    b.position = {0, 0, 2};
    auto ball = world.create_body(b);
    auto hit = pick_world(world, {{0, 0, 5}, {0, 0, -10}});
    require(hit.kind == PointerHit::rigid && hit.body == ball && std::abs(hit.distance - 2.5f) < 1e-6,
            "Sphere ray and normalization");
    hit = pick_world(world, {{0, 0, 1000}, {0, 0, -1}});
    require(std::abs(hit.distance - 997.5f) < 1e-4, "Long ray loses sphere radius");
    hit = pick_world(world, {{.5f, 0, 2}, {1, 0, 0}});
    require(hit.distance == 0, "Surface origin must select at zero distance");
    require(pick_world(world, {{0, 0, 5}, {0, 0, -1}, 1}).kind == PointerHit::miss, "Ray limit ignored");
    b.motion = Motion::fixed;
    b.position.z = 3.5f;
    auto blocker = world.create_body(b);
    require(pick_world(world, {{0, 0, 5}, {0, 0, -1}}).body == blocker,
            "Static geometry must occlude dynamic geometry");
    world.clear();
    b = {};
    b.shape = Shape::box;
    b.size = {1, .6f, .4f};
    b.position = {0, 0, 2};
    b.rotation = {0, .258819045f, 0, .965925826f};
    world.create_body(b);
    hit = pick_world(world, {{0, 0, 2}, {1, 0, 0}});
    require(hit.kind == PointerHit::rigid && std::abs(hit.distance - .4f) < 1e-5, "Inside rotated box exit");
    require(pick_world(world, {{0, 2, 2}, {1, 0, 0}}).kind == PointerHit::miss, "Parallel slab miss");
    world.clear();
    b = {};
    b.position = {0, 0, 2};
    world.create_body(b);
    DeformableDesc sheet;
    sheet.nodes = {{{-1, -1, 3}, {}, 0}, {{1, -1, 3}, {}, 0}, {{0, 1, 3}, {}, 0}};
    sheet.surface = {{0, 1, 2}};
    const auto mesh = world.create_deformable(sheet);
    hit = pick_world(world, {{0, 0, 5}, {0, 0, -1}});
    require(hit.kind == PointerHit::surface && hit.mesh == mesh && hit.face_index == 0,
            "Surface interior must occlude body");
    hit = pick_world(world, {{-1, -1, 5}, {0, 0, -1}});
    require(hit.kind == PointerHit::fixed_node, "Visible node marker must precede mesh surface");
    rejects([] { validated_pointer_ray({{}, {0, 0, 0}}); });
    rejects([] { validated_pointer_ray({{NAN, 0, 0}, {0, 0, 1}}); });
    rejects([] { validated_pointer_ray({{}, {0, 0, 1}, INFINITY}); });
    rejects([] { validate_pointer_settings({-1, .08f, 10}); });
}
void repeated_interval() {
    PhysicsWorld a(configuration()), b(configuration());
    BodyDesc body;
    body.position = {0, 0, 2};
    body.shape = Shape::sphere;
    const auto ia = a.create_body(body), ib = b.create_body(body);
    WorldPointer pa, pb;
    pa.begin(a, {{0, 0, 5}, {0, 0, -1}});
    pb.begin(b, {{0, 0, 5}, {0, 0, -1}});
    pa.move({{.5f, 0, 5}, {0, 0, -1}});
    pb.move({{.5f, 0, 5}, {0, 0, -1}});
    for (unsigned i = 0; i < 8; ++i) {
        pa.advance(.01f);
        pa.advance(.01f);
        pb.advance(.01f);
        a.step();
        b.step();
    }
    require(fidgets::avbd::length(a.state(ia).position - b.state(ib).position) < 1e-7f,
            "Repeated unaccepted pointer interval advanced the target twice");
}
void controls() {
    PhysicsWorld world(configuration());
    BodyDesc b;
    b.shape = Shape::sphere;
    b.position = {0, 0, 2};
    auto ball = world.create_body(b);
    WorldPointer pointer;
    pointer.begin(world, {{0, 0, 5}, {0, 0, -1}});
    pointer.move({{.5f, 0, 5}, {0, 0, -1}});
    for (unsigned i = 0; i < 12; ++i) {
        pointer.advance(.01f);
        pointer.advance(.01f); // Same unaccepted interval must not advance target twice.
        world.step();
    }
    require(world.state(ball).position.x > .01f && std::abs(world.state(ball).angular_velocity.y) > .01f,
            "Off-centre grab must translate and rotate rigid body");
    pointer.release();
    require(!world.interaction_groups()[0].world_anchor, "Released pointer retained world joint");
    world.clear();
    DeformableDesc d;
    d.nodes = {{{0, 0, 3}, {}, 0}, {{0, 0, 2}, {}, .1f}};
    d.edges = {{0, 1}};
    auto mesh = world.create_deformable(d);
    pointer.begin(world, {{0, -3, 2}, {0, 1, 0}});
    require(pointer.selection().kind == PointerHit::node && pointer.selection().node_index == 1,
            "Movable node selection");
    pointer.advance(.01f);
    world.step();
    require(fidgets::avbd::length(world.deformable(mesh).nodes()[1].position - float3{0, 0, 2}) < 1e-6,
            "Press must preserve node offset without snapping");
    pointer.move({{.5f, -3, 2}, {0, 1, 0}});
    for (unsigned i = 0; i < 12; ++i) {
        pointer.advance(.01f);
        world.step();
    }
    require(world.deformable(mesh).nodes()[1].position.x > .01f, "Node target must deform elastic world");
    require(world.interaction_groups()[0].world_anchor,
            "External elastic target missing from interaction groups");
    auto stale = mesh;
    ++stale.generation;
    rejects([&] { world.set_node_targets({{stale, 1, {}, 1}}); });
    rejects([&] { world.set_node_targets({{mesh, 0, {}, 1}}); });
    rejects([&] { world.set_node_targets({{mesh, 1, {}, 1}, {mesh, 1, {}, 1}}); });
    rejects([&] { world.set_node_targets({{mesh, 1, {NAN, 0, 0}, 1}}); });
    world.remove_deformable(mesh);
    pointer.advance(.01f);
    world.step();
    require(pointer.selection().kind == PointerHit::miss, "Removed selection must release safely");
    pointer.release();
}
void grain_controls() {
    auto config = configuration();
    config.timestep = 1.0 / 480;
    PhysicsWorld a(config), b(config);
    GrainDesc desc;
    desc.radius = .12f;
    desc.position = {0, 0, 2};
    const auto ga = a.create_grain(desc), gb = b.create_grain(desc);
    auto hit = pick_world(a, {{0, 0, 5}, {0, 0, -1}});
    require(hit.kind == PointerHit::grain && hit.grain_id == ga && std::abs(hit.distance - 2.88f) < 1e-6,
            "Grain ray uses physical radius");
    require(pick_world(a, {{.13f, 0, 5}, {0, 0, -1}}).kind == PointerHit::miss,
            "Grain ray must not use elastic touch radius");
    BodyDesc blocker;
    blocker.motion = Motion::fixed;
    blocker.position = {0, 0, 3};
    const auto fixed = a.create_body(blocker);
    require(pick_world(a, {{0, 0, 5}, {0, 0, -1}}).kind == PointerHit::fixed_rigid,
            "Fixed body occludes grain");
    a.remove_body(fixed);
    WorldPointer pa, pb;
    pa.begin(a, {{0, 0, 5}, {0, 0, -1}});
    pb.begin(b, {{0, 0, 5}, {0, 0, -1}});
    pa.advance(float(config.timestep));
    pb.advance(float(config.timestep));
    a.step();
    b.step();
    require(fidgets::avbd::length(a.state(ga).position - desc.position) < 1e-7,
            "Pressing a grain must not snap its center to the surface grip");
    pa.move({{.2f, 0, 5}, {0, 0, -1}});
    pb.move({{.2f, 0, 5}, {0, 0, -1}});
    for (unsigned i = 0; i < 120; i++) {
        pa.advance(float(config.timestep));
        pa.advance(float(config.timestep));
        pb.advance(float(config.timestep));
        const auto old = a.state(ga);
        a.step();
        b.step();
        const auto now = a.state(ga);
        const auto statistics = a.granular_statistics();
        const auto linear = (now.velocity - old.velocity) * now.mass + statistics.boundary_impulse;
        // World-origin angular momentum includes spin and orbital momentum.
        const auto angular = (now.angular_velocity - old.angular_velocity) * now.inertia +
                             fidgets::avbd::cross(now.position, now.velocity * now.mass) -
                             fidgets::avbd::cross(old.position, old.velocity * old.mass) +
                             statistics.boundary_angular_impulse;
        require(fidgets::avbd::length(linear) < 2e-6f && fidgets::avbd::length(angular) < 4e-6f,
                "Grain target reaction must balance linear and angular momentum");
    }
    const auto state = a.state(ga);
    require(state.position.x > .03f && std::abs(state.angular_velocity.y) > .01f,
            "Off-center grain grab must translate and rotate");
    require(fidgets::avbd::length(state.position - b.state(gb).position) < 1e-7,
            "Repeated grain target advance must not double motion");
    require(a.interaction_groups()[0].world_anchor, "Grain target must anchor interaction group");
    pa.release();
    pb.release();
    require(!a.interaction_groups()[0].world_anchor, "Release must remove grain target");
    auto stale = ga;
    ++stale.generation;
    rejects([&] { a.set_grain_targets({{stale, {}, {}, 1, 0}}); });
    rejects([&] { a.set_grain_targets({{ga, {}, {}, 1, 0}, {ga, {}, {}, 1, 0}}); });
    rejects([&] { a.set_grain_targets({{ga, {NAN, 0, 0}, {}, 1, 0}}); });
    rejects([&] { a.set_grain_targets({{ga, {}, {1, 0, 0}, 1, 0}}); });
    rejects([&] { a.set_grain_targets({{ga, {}, {}, 1, -1}}); });
    // A target enters the same stiffness gate as contact forces, before motion
    // publication. An invalid interval must leave every kinetic record unchanged.
    a.set_grain_targets({{ga, state.position + float3{1, 0, 0}, {}, 1e10f, 0}});
    const auto before = a.state(ga);
    const auto clock = a.step_count();
    bool rejected = false;
    try {
        a.step();
    } catch (const StepRejected &) {
        rejected = true;
    }
    require(rejected && a.step_count() == clock, "Unstable grain target must reject the complete interval");
    require(fidgets::avbd::length(a.state(ga).position - before.position) == 0 &&
                fidgets::avbd::length(a.state(ga).velocity - before.velocity) == 0 &&
                fidgets::avbd::length(a.state(ga).angular_velocity - before.angular_velocity) == 0,
            "Rejected grain target changed kinetic state");
    a.set_grain_targets({});
    a.remove_grain(ga);
    const auto replacement = a.create_grain(desc);
    pa.begin(a, {{0, 0, 5}, {0, 0, -1}});
    pa.advance(float(config.timestep));
    a.remove_grain(replacement);
    a.create_grain(desc);
    pa.advance(float(config.timestep));
    a.step();
    require(pa.selection().kind == PointerHit::miss, "Recycled grain slot must release stale selection");
    require(!a.interaction_groups()[0].world_anchor, "Removed grain retained target on recycled slot");
}
} // namespace
void material_drag() {
    auto c=configuration();c.timestep=.001;
    PhysicsWorld world(c);MpmGridDescription grid;grid.size={12,12,12};grid.spacing=.1f;
    MpmPoint p;p.position={.5f,.5f,.5f};p.mass=.1f;p.rest_volume=.001f;p.material={0,0,0};
    const auto id=world.create_mpm(grid,{p});WorldPointer pointer;
    require(pick_world(world,{{.57f,.5f,1},{0,0,-1}}).kind==PointerHit::miss,"Material picking does not enlarge the visible sphere");
    pointer.begin(world,{{.5f,.5f,1},{0,0,-1}});
    require(pointer.selection().kind==PointerHit::material,"Material ray selection");
    pointer.move({{.55f,.5f,1},{0,0,-1}});
    for(unsigned i=0;i<100;++i){pointer.advance(.001f);world.step();}
    require(world.mpm(id).points()[0].position.x>.5001f,"Material drag moves material through grid");
    rejects([&]{world.set_mpm_targets({{id,0,{.5f,.5f,.5f}},{id,0,{.5f,.5f,.5f}}});});
    rejects([&]{world.set_mpm_targets({{id,2,{.5f,.5f,.5f}}});});
    world.remove_mpm(id);pointer.advance(.001f);
    require(pointer.selection().kind==PointerHit::miss,"Deleted material releases pointer");
}
int main() {
    material_drag();
    queries();
    grain_controls();
    controls();
    repeated_interval();
    std::cout << "CPU pointer ray, occlusion, drag, lifecycle and input checks passed\n";
}
