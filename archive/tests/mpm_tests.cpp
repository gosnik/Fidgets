#include "physics_engine/coupling/mpm_rigid_contact.hpp"
#include "physics_engine/compute/mpm_packing.hpp"
#include "physics_engine/scene.hpp"
#include "physics_engine/solvers/mpm.hpp"
#include "physics_engine/solvers/rotation.hpp"
#include "physics_engine/world.hpp"
#include "scenes/rigid_recipes.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace fidgets::physics;
using namespace fidgets::avbd;
namespace {
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
void near(float3 a, float3 b, float tolerance, const char *why) {
    if (!(std::isfinite(length(a-b)) && length(a-b)<tolerance))
        std::cerr << why << " actual=" << a.x << ',' << a.y << ',' << a.z << " expected="
                  << b.x << ',' << b.y << ',' << b.z << " tolerance=" << tolerance << '\n';
    require(std::isfinite(length(a - b)) && length(a - b) < tolerance, why);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Expected MPM rejection");
}
MpmPoint point() {
    MpmPoint p;
    p.position = {1.31f, 1.43f, 1.55f};
    p.mass = 2;
    p.rest_volume = .01f;
    return p;
}
float3 momentum(const MpmDomain &d) {
    float3 total{};
    for (const auto &p : d.points())
        total += p.velocity * p.mass;
    return total;
}
void transfers() {
    auto p = point();
    p.velocity = {.2f, -.1f, .3f};
    auto q = p;
    q.position += float3{.07f, .04f, .09f};
    q.mass = 5;
    q.rest_volume = .025f;
    MpmDomain d({}, {p, q});
    d.particle_to_grid(.001f);
    float mass = 0;
    float3 grid_momentum{};
    for (const auto &n : d.grid()) {
        mass += n.mass;
        grid_momentum += n.momentum;
    }
    require(std::abs(mass - 7) < 2e-6f, "MPM transfer lost explicit mass");
    near(grid_momentum, p.velocity * 7, 2e-6f, "MPM transfer lost linear momentum");
    d.update_grid({0, 0, -4});
    d.grid_to_particle();
    near(d.points()[0].position, p.position, 1e-8f, "MPM published an uncommitted proposal");
    d.commit();
    near(momentum(d), p.velocity * 7 + float3{0, 0, -.028f}, 3e-6f, "MPM gravity impulse");
    for (const auto &r : d.points())
        near(r.velocity, p.velocity + float3{0, 0, -.004f}, 1e-6f, "APIC translation reproduction");
    for (unsigned i = 0; i < 100; ++i)
        d.step(.001f, {});
    near(momentum(d), p.velocity * 7 + float3{0, 0, -.028f}, 1e-4f, "MPM free translation drift");
}
void affine_and_stress() {
    auto p = point();
    const float3 spin{.1f, -.2f, .3f};
    p.affine = skew(spin);
    p.strain = diagonal(1.1f, .95f, 1.03f);
    p.volume_ratio = std::sqrt(1.1f * .95f * 1.03f);
    MpmDomain d({}, {p});
    d.particle_to_grid(.0005f);
    float3 linear{}, angular{};
    float3x3 moment{};
    for (unsigned i = 0; i < d.grid().size(); ++i) {
        const auto &n = d.grid()[i];
        linear += n.momentum;
        angular += cross(d.grid_position(i), n.momentum);
        moment += outer(n.momentum, d.grid_position(i) - p.position);
    }
    near(linear, {}, 2e-6f, "Interior MPM stress created net force");
    near(angular, spin * (p.mass * .2f * .2f * .5f), 2e-6f,
         "APIC spin or symmetric stress torque balance");
    const auto identity = diagonal(1, 1, 1);
    const auto stress = (p.strain - identity) * 8 + identity * (45 * std::log(p.volume_ratio));
    const auto expected =
        p.affine * (p.mass * .2f * .2f * .25f) - stress * (.0005f * p.rest_volume);
    for (unsigned i = 0; i < 3; ++i)
        near(moment[i], expected[i], 2e-7f,
             "MPM stress sign, rest volume and affine second moment");
    d.rollback();
    p.strain = diagonal(1, 1, 1);
    p.volume_ratio = 1;
    p.material = {0, 0, 0};
    MpmDomain affine({}, {p});
    affine.step(.0005f, {});
    for (unsigned i = 0; i < 3; ++i)
        near(affine.points()[0].affine[i], p.affine[i], 2e-6f, "APIC affine field reproduction");
}
void relaxation() {
    auto p = point();
    p.strain = diagonal(1.2f, .9f, 1 / 1.08f);
    p.material = {0, 0, 10};
    MpmDomain d({}, {p});
    d.step(.001f, {});
    const auto expected = p.strain * std::exp(-.01f) + diagonal(1, 1, 1) * (1 - std::exp(-.01f));
    for (unsigned i = 0; i < 3; ++i)
        near(d.points()[0].strain[i], expected[i], 2e-7f, "MPM relaxation rate");
    require(d.points()[0].volume_ratio == 1, "Relaxation changed advected volume");
}
void boundary_impulse() {
    auto p = point();
    MpmDomain d({}, {p});
    d.particle_to_grid(.001f);
    d.update_grid({});
    unsigned index = 0;
    for (unsigned i = 1; i < d.grid().size(); ++i)
        if (d.grid()[i].mass > d.grid()[index].mass)
            index = i;
    const float3 impulse{.0002f, -.0001f, .0003f};
    d.apply_grid_impulse(index, impulse);
    d.grid_to_particle();
    d.commit();
    near(momentum(d), impulse, 1e-8f, "Grid impulse did not reach material with explicit mass");
}
void rejection() {
    auto p = point();
    MpmDomain d({}, {p});
    rejects([&] { d.commit(); });
    rejects([&] { d.step(2 * d.timestep_limit(), {}); });
    near(d.points()[0].position, p.position, 1e-8f, "Rejected timestep changed material");
    d.particle_to_grid(.001f);
    d.update_grid({1e8f, 0, 0});
    rejects([&] { d.grid_to_particle(); });
    near(d.points()[0].position, p.position, 1e-8f, "Failed advection published state");
    d.rollback();
    d.step(.001f, {});
    near(d.points()[0].position, p.position, 1e-8f, "Retry retained failed grid work");
    auto first = point(), last = point();
    first.velocity = {.1f, 0, 0};
    last.position.x = 2.89f;
    last.velocity = {30, 0, 0};
    MpmDomain partial({}, {first, last});
    rejects([&] { partial.step(.001f, {}); });
    near(partial.points()[0].position, first.position, 1e-8f,
         "Late stencil failure committed an earlier particle");
    near(partial.points()[1].position, last.position, 1e-8f,
         "Escaping material was silently clamped");
    near(partial.points()[1].velocity, last.velocity, 1e-8f,
         "Rejected step changed particle momentum");
    p.position = {0, 0, 0};
    rejects([&] { MpmDomain bad({}, {p}); });
    p = point();
    p.mass = 0;
    rejects([&] { MpmDomain bad({}, {p}); });
    p = point();
    p.strain[0][0] = -1;
    rejects([&] { MpmDomain bad({}, {p}); });
    p = point();
    p.material.shear_modulus = -1;
    rejects([&] { MpmDomain bad({}, {p}); });
    MpmGridDescription grid;
    grid.size = {128, 128, 128};
    rejects([&] { MpmDomain bad(grid, {}); });
    MpmDomain empty({}, {});
    empty.step(.001f, {});
    require(empty.points().empty(), "Empty MPM world");
}
void world_integration() {
    WorldConfig config;
    config.timestep = .004;
    config.gravity_z = config.damping = 0;
    config.max_step_halvings = 2;
    auto soft = point(), hard = point();
    soft.velocity = {.5f, 0, 0};
    hard.velocity = {.2f, 0, 0};
    hard.position.x = 2;
    hard.material = {0, 200000, 0};
    PhysicsWorld world(config), foreign(config);
    const auto a = world.create_mpm({}, {soft}), b = world.create_mpm({}, {hard});
    require(world.contains(a) && !foreign.contains(a), "MPM world ownership");
    rejects([&] { foreign.mpm(a); });
    unsigned groups = 0;
    for (const auto &g : world.interaction_groups())
        groups += g.mpm.size();
    require(groups == 2, "MPM domains missing from interaction inventory");
    const auto body = world.create_body({});
    world.enqueue({body, {1, 0, 0}, {}, 0});
    world.step();
    require(world.step_count() == 1 && world.last_step_report().subdivision_level == 2 &&
                world.last_step_report().committed_substeps == 4 &&
                world.last_step_report().last_rejection == StepFailure::mpm_stability,
            "MPM material bound must subdivide the complete world interval");
    near(world.mpm(a).points()[0].position, soft.position + float3{.002f, 0, 0}, 2e-6f,
         "MPM earlier domain repeated during retry");
    near(world.mpm(b).points()[0].position, hard.position + float3{.0008f, 0, 0}, 2e-6f,
         "MPM common clock");
    near(world.state(body).position, {.004f, 0, 0}, 2e-6f, "MPM retry repeated rigid integration");
    near(world.state(body).velocity, {1, 0, 0}, 2e-6f, "MPM retry repeated rigid impulse");
    require(world.remove_mpm(b) && !world.contains(b) && !world.remove_mpm(b),
            "MPM removal lifecycle");
    const auto replacement = world.create_mpm({}, {hard});
    require(replacement.slot == b.slot && replacement.generation != b.generation,
            "MPM stale slot reuse");
    world.clear();
    require(!world.contains(a) && !world.contains(replacement) && world.mpm_domains().empty(),
            "MPM clear invalidation");
    config.max_step_halvings = 1;
    PhysicsWorld failed(config);
    const auto first = failed.create_mpm({}, {soft}), last = failed.create_mpm({}, {hard});
    const auto rigid = failed.create_body({});
    failed.enqueue({rigid, {1, 0, 0}, {}, 0});
    rejects([&] { failed.step(); });
    require(failed.step_count() == 0 && !failed.last_step_report().accepted,
            "Exhausted MPM retry published time");
    near(failed.mpm(first).points()[0].position, soft.position, 1e-8f,
         "Exhausted retry did not restore earlier MPM domain");
    near(failed.state(rigid).position, {}, 1e-8f, "Exhausted retry did not restore rigid position");
    near(failed.state(rigid).velocity, {}, 1e-8f, "Exhausted retry did not restore queued impulse");
    failed.remove_mpm(last);
    failed.step();
    near(failed.state(rigid).velocity, {1, 0, 0}, 2e-6f, "Exhausted retry lost queued impulse");
    near(failed.mpm(first).points()[0].position, soft.position + float3{.002f, 0, 0}, 2e-6f,
         "Post-rejection MPM recovery");
    auto escaping = point();
    escaping.position.x = 2.87f;
    escaping.velocity = {10, 0, 0};
    PhysicsWorld late(config);
    const auto escaping_id = late.create_mpm({}, {escaping});
    const auto late_body = late.create_body({});
    late.enqueue({late_body, {1, 0, 0}, {}, 0});
    rejects([&] { late.step(); });
    require(late.last_step_report().attempted_substeps == 3 && late.step_count() == 0,
            "Expected failure after one accepted retry substep");
    near(late.mpm(escaping_id).points()[0].position, escaping.position, 1e-8f,
         "Late substep failure did not restore MPM root");
    near(late.mpm(escaping_id).points()[0].velocity, escaping.velocity, 1e-8f,
         "Late substep failure retained material momentum");
    require(late.mpm(escaping_id).points()[0].volume_ratio == escaping.volume_ratio,
            "Late substep failure retained material volume");
    near(late.state(late_body).position, {}, 1e-8f, "Late MPM failure retained rigid substep");
    config.timestep = .001;
    config.gravity_z = -4;
    config.damping = 2;
    PhysicsWorld damped(config);
    const auto material = damped.create_mpm({}, {soft});
    damped.step();
    near(damped.mpm(material).points()[0].velocity, float3{.5f, 0, -.004f} * std::exp(-.002f),
         2e-6f, "MPM world gravity and damping");
}
void mechanism_press() {
    double control_impulse=0;
    for(bool loaded:{false,true}) {
        auto scene=instantiate_scene(fidgets::scenes::material_mechanism_press(loaded));
        float compressed=0,volume=0;double joint_impulse=0,material_impulse=0;
        for(unsigned step=0;step<3250;++step) {
            scene.world->step();
            const auto platen=scene.world->state(scene.bodies[1]),driver=scene.world->state(scene.bodies[2]);
            const auto separation=driver.position+float3{0,0,-.6f}-platen.position;
            require(length(separation)<.025f,"CPU actuator joint bounded separation");
            if(step<1250)joint_impulse-=2000*separation.z*.001;
            for(const auto &contact:scene.world->mpm_contacts())
                if(contact.body==scene.bodies[1])material_impulse-=contact.grid_impulse.z;
            volume=0;
            for(const auto &point:scene.world->mpm(scene.mpm[0]).points()) {
                require(point.position.x>.9f&&point.position.x<2&&point.position.y>.9f&&point.position.y<2&&point.position.z>1.3f&&point.position.z<2.1f&&point.position.z<platen.position.z-.05f&&length(point.velocity)<3,"CPU mechanical press stable envelope");
                volume+=point.rest_volume*point.volume_ratio;
            }
            if(step==999)compressed=volume;
        }
        std::cout<<"CPU mechanism loaded="<<loaded<<" jointImpulse="<<joint_impulse<<" materialImpulse="<<material_impulse<<" compressed="<<compressed<<" recovered="<<volume<<'\n';
        require(scene.world->step_count()==3250,"CPU mechanism accepted every interval");
        if(loaded)require(joint_impulse>control_impulse+.05&&material_impulse>.05&&compressed<.99f*.046656f&&volume>1.01f*compressed&&volume<1.05f*.046656f,"CPU material load reaches driver and recovers");
        else {control_impulse=joint_impulse;require(std::abs(material_impulse)<1e-6,"CPU unloaded control has no material reaction");}
    }
}
void kinematic_commands() {
    WorldConfig config;config.timestep=.1;config.gravity_z=config.damping=0;config.max_step_halvings=0;
    PhysicsWorld world(config);
    BodyDesc desc;desc.motion=Motion::kinematic;desc.position={3,3,3};desc.size={.1f,.1f,.1f};
    const auto body=world.create_body(desc);
    world.enqueue_kinematic_velocity({body,{.2f,0,0},{},0});
    world.enqueue_kinematic_velocity({body,{.1f,0,0},{},0});
    auto p=point();p.velocity={1,0,0};p.material={0,0,0};
    const auto material=world.create_mpm({}, {p});
    rejects([&]{world.step();});
    require(world.step_count()==0,"Rejected prescribed command advanced clock");
    near(world.state(body).position,desc.position,1e-7f,"Rejected prescribed command changed pose");
    near(world.state(body).velocity,{},1e-7f,"Rejected prescribed command changed velocity");
    world.remove_mpm(material);world.step();
    near(world.state(body).velocity,{.1f,0,0},1e-7f,"Rollback lost command or stable last-write order");
    near(world.state(body).position,desc.position+float3{.01f,0,0},1e-6f,"Command did not move prescribed body");
    rejects([&]{world.enqueue_kinematic_velocity({body,{},{},0});});
    rejects([&]{world.enqueue_kinematic_velocity({body,{NAN,0,0},{},1});});
    BodyDesc dynamic;const auto other=world.create_body(dynamic);
    rejects([&]{world.enqueue_kinematic_velocity({other,{},{},1});});
    world.enqueue_kinematic_velocity({body,{},{},1});world.step();
    near(world.state(body).position,desc.position+float3{.01f,0,0},1e-6f,"Scheduled stop drifted");
    const auto recipe=fidgets::scenes::material_press_cycle();
    const auto text=write_scene(recipe);const auto restored=read_scene(text);
    require(restored.kinematic_velocities.size()==3 && write_scene(restored)==text,"Prescribed motion scene round trip");
    auto legacy=text;legacy.replace(0,15,"FIDGETS_SCENE 6");
    const auto at=legacy.find("kinematic_velocities ");legacy.erase(at,legacy.find("end\n")-at);
    require(read_scene(legacy).kinematic_velocities.empty(),"Version 6 invented scheduled motion");
    auto scene=instantiate_scene(restored);
    float compressed=0;
    for(unsigned step=0;step<3250;++step){
        scene.world->step();
        float volume=0;
        for(const auto &point:scene.world->mpm(scene.mpm[0]).points()){
            require(point.position.z>1.3f && point.position.z<2.1f && point.position.x>.9f && point.position.x<2 && point.position.y>.9f && point.position.y<2 && length(point.velocity)<3,"Press cycle bounded recovery");
            volume+=point.rest_volume*point.volume_ratio;
        }
        if(step==999)compressed=volume;
        if(step==3249)require(volume>1.01f*compressed && volume<1.05f*.046656f,"Scheduled retraction recovers volume");
    }
    require(scene.world->step_count()==3250,"Press cycle clock");
    near(scene.world->state(scene.bodies[1]).position,{1.42f,1.42f,2},.0001f,"Retracted platen home position");
    near(scene.world->state(scene.bodies[1]).velocity,{},1e-7f,"Retracted platen stopped");
}
void scene_roundtrip() {
    SceneDescription scene;
    scene.world.timestep = .001;
    scene.world.gravity_z = scene.world.damping = 0;
    auto p = point(), q = point();
    p.velocity = {.1f, .02f, 0};
    p.affine[0][1] = .01f;
    p.strain = diagonal(1.01f, .99f, 1);
    p.volume_ratio = .999f;
    q.position.x += .15f;
    q.mass = 3;
    q.rest_volume = .015f;
    q.material = {12, 60, .4f};
    scene.mpm.push_back({"slime \"patch\"\\a", {}, {p, q}});
    const auto encoded = write_scene(scene);
    const auto decoded = read_scene(encoded);
    require(encoded.rfind("FIDGETS_SCENE 9\n", 0) == 0 && write_scene(decoded) == encoded,
            "MPM canonical scene round trip");
    auto a = instantiate_scene(scene), b = instantiate_scene(decoded);
    require(a.mpm.size() == 1 && b.mpm.size() == 1 && a.mpm[0].world != b.mpm[0].world,
            "Authored MPM handle remapping");
    for (unsigned i = 0; i < 20; ++i) {
        a.world->step();
        b.world->step();
    }
    for (unsigned i = 0; i < 2; ++i) {
        const auto &x = a.world->mpm(a.mpm[0]).points()[i], &y = b.world->mpm(b.mpm[0]).points()[i];
        near(x.position, y.position, 1e-8f, "MPM authored scene replay");
        near(x.velocity, y.velocity, 1e-8f, "MPM replay momentum");
        require(x.volume_ratio == y.volume_ratio, "MPM replay volume");
    }
    auto legacy = encoded;
    legacy.replace(0, std::string("FIDGETS_SCENE 9").size(), "FIDGETS_SCENE 5");
    legacy.erase(legacy.find("mpm_domains "), legacy.find("end\n") - legacy.find("mpm_domains "));
    require(read_scene(legacy).mpm.empty(), "Version 5 unexpectedly created MPM state");
    const auto malformed = [&](const std::string &from, const std::string &to) {
        auto text = encoded;
        const auto at = text.find(from);
        require(at != std::string::npos, "MPM malformed fixture token");
        text.replace(at, from.size(), to);
        rejects([&] { read_scene(text); });
    };
    malformed("points 2", "points 65537");
    malformed("mpm_domains 1", "mpm_domains -1");
    malformed("16 16 16", "129 16 16");
    malformed("16 16 16", "0 16 16");
    auto invalid = scene;
    invalid.mpm[0].points[0].mass = 0;
    rejects([&] { write_scene(invalid); });
    invalid = scene;
    invalid.mpm[0].name.assign(257, 'x');
    rejects([&] { write_scene(invalid); });
    invalid = scene;
    invalid.mpm[0].grid.size = {64, 64, 64};
    invalid.mpm.push_back(invalid.mpm[0]);
    rejects([&] { instantiate_scene(invalid); });
}
void transferred_rigid_exchange() {
    auto p = point();
    p.velocity = {.1f, 0, -1};
    MpmDomain domain({}, {p});
    domain.particle_to_grid(.001f);
    domain.update_grid({});
    unsigned index = 0;
    for (unsigned i = 1; i < domain.grid().size(); ++i)
        if (domain.grid()[i].mass > domain.grid()[index].mass)
            index = i;
    MpmRigidContact contact;
    contact.grid_mass = domain.grid()[index].mass;
    contact.grid_velocity = domain.grid()[index].velocity;
    contact.point = domain.grid_position(index);
    contact.body_mass = 3;
    contact.body_inertia = {.5f, .8f, .9f};
    contact.body_center = {1.3f, 1.2f, 1};
    const auto exchange = exchange_mpm_rigid(contact);
    domain.apply_grid_impulse(index, exchange.grid_impulse);
    domain.grid_to_particle();
    domain.commit();
    const auto &after = domain.points()[0];
    const auto body_velocity = exchange.body_impulse / contact.body_mass;
    require(after.velocity.z > p.velocity.z && body_velocity.z < 0,
            "Material/rigid contact did not reach both participants");
    near(after.velocity * p.mass + body_velocity * contact.body_mass, p.velocity * p.mass, 2e-6f,
         "Transferred MPM/rigid linear momentum");
    const auto &a = after.affine;
    const auto affine_angular = float3{a[2][1] - a[1][2], a[0][2] - a[2][0], a[1][0] - a[0][1]} *
                                (p.mass * .2f * .2f * .25f);
    const auto angular = cross(after.position, after.velocity * p.mass) + affine_angular +
                         cross(contact.body_center, exchange.body_impulse) +
                         exchange.body_angular_impulse;
    near(angular, cross(p.position, p.velocity * p.mass), 3e-6f,
         "Transferred APIC/rigid angular momentum");
}
void rigid_exchange() {
    MpmRigidContact c;
    c.grid_mass = 2;
    c.body_mass = 6;
    c.grid_velocity = {0, 0, -3};
    c.friction = 0;
    auto exchange = exchange_mpm_rigid(c);
    near(exchange.grid_impulse, {0, 0, 4.5f}, 1e-6f, "MPM contact reduced mass");
    near(exchange.body_impulse, -exchange.grid_impulse, 1e-8f, "MPM equal opposite reaction");
    c = {};
    c.grid_velocity = {2, 0, -1};
    c.friction = .5f;
    exchange = exchange_mpm_rigid(c);
    near(exchange.grid_impulse, {-.5f, 0, 1}, 1e-6f, "MPM friction bound");
    require(std::abs(exchange.dissipation - 1.375) < 1e-6, "MPM inelastic contact dissipation");
    c = {};
    c.grid_mass = 2;
    c.body_velocity = {0, 0, 1};
    c.friction = 0;
    exchange = exchange_mpm_rigid(c);
    near(exchange.grid_impulse, {0, 0, 2}, 1e-6f, "Prescribed boundary pushes material");
    require(std::abs(exchange.boundary_work - 2) < 1e-6 &&
                std::abs(exchange.dissipation - 1) < 1e-6,
            "Prescribed MPM boundary work accounting");
    c.grid_velocity = {0, 0, 2};
    exchange = exchange_mpm_rigid(c);
    near(exchange.grid_impulse, {}, 1e-8f, "Separating MPM contact attracted material");
    for (float gm : {.01f, 1.f, 100.f})
        for (float bm : {.01f, 1.f, 100.f})
            for (float friction : {0.f, .5f, 2.f}) {
                c = {};
                c.grid_mass = gm;
                c.body_mass = bm;
                c.friction = friction;
                c.grid_velocity = {1, -2, -3};
                c.body_velocity = {.1f, .2f, .3f};
                c.body_angular_velocity = {.3f, -.1f, .2f};
                c.body_center = {-1, 0, .2f};
                c.point = {.5f, -.2f, .3f};
                c.normal = normalize(float3{.2f, .4f, 1});
                c.body_rotation = normalize(quat{.1f, .2f, .3f, .9f});
                c.body_inertia = float3{.3f, .8f, .9f} * bm;
                exchange = exchange_mpm_rigid(c);
                const auto vg = c.grid_velocity + exchange.grid_impulse / gm,
                           vb = c.body_velocity + exchange.body_impulse / bm;
                const auto w = c.body_angular_velocity +
                               inverse_inertia_multiply(c.body_inertia, c.body_rotation,
                                                        exchange.body_angular_impulse);
                const auto linear0 = c.grid_velocity * gm + c.body_velocity * bm,
                           linear1 = vg * gm + vb * bm;
                near(linear1, linear0, 1e-5f * (1 + length(linear0)), "MPM/rigid linear momentum");
                const auto angular0 =
                    cross(c.point, c.grid_velocity * gm) +
                    cross(c.body_center, c.body_velocity * bm) +
                    inertia_multiply(c.body_inertia, c.body_rotation, c.body_angular_velocity);
                const auto angular1 = cross(c.point, vg * gm) + cross(c.body_center, vb * bm) +
                                      inertia_multiply(c.body_inertia, c.body_rotation, w);
                near(angular1, angular0, 1e-5f * (1 + length(angular0)),
                     "MPM/rigid angular momentum");
                const auto energy = [&](float3 grid, float3 body, float3 spin) {
                    return .5 * gm * lengthSq(grid) + .5 * bm * lengthSq(body) +
                           .5 * dot(spin, inertia_multiply(c.body_inertia, c.body_rotation, spin));
                };
                const double before =
                                 energy(c.grid_velocity, c.body_velocity, c.body_angular_velocity),
                             after = energy(vg, vb, w);
                require(after <= before + 1e-5 * (1 + before) &&
                            std::abs(after - before + exchange.dissipation) < 1e-5 * (1 + before),
                        "MPM contact kinetic energy balance");
                const auto relative = vg - vb - cross(w, c.point - c.body_center);
                require(dot(relative, c.normal) > -1e-5f * (1 + length(c.grid_velocity)),
                        "Anisotropic friction left MPM contact closing");
                const auto tangent =
                    exchange.grid_impulse - c.normal * dot(exchange.grid_impulse, c.normal);
                require(length(tangent) <= friction * exchange.normal_impulse +
                                               1e-5f * (1 + length(exchange.grid_impulse)),
                        "MPM contact exceeded Coulomb impulse cone");
            }
    // Tiny positive stencil masses still receive finite contact velocity changes.
    c = {};
    c.grid_mass = 1e-39f;
    c.body_mass = 0;
    c.grid_velocity = {0, 0, -1};
    const auto tiny = exchange_mpm_rigid(c);
    near(c.grid_velocity + tiny.grid_impulse / c.grid_mass, {}, 2e-6f,
         "Subnormal grid mass overflowed contact effective mass");
    require(tiny.grid_impulse.z > 0 && tiny.dissipation > 0,
            "Tiny stencil contact was silently discarded");
    c.grid_mass = 0;
    rejects([&] { exchange_mpm_rigid(c); });
    c = {};
    c.normal = {0, 0, 2};
    rejects([&] { exchange_mpm_rigid(c); });
}
void world_contacts() {
    WorldConfig precision;
    precision.timestep = .0001;
    precision.gravity_z = precision.damping = 0;
    PhysicsWorld translated(precision);
    BodyDesc moving;
    moving.position = {1000, 1000, 1000};
    moving.velocity = {.001f, -.002f, .003f};
    const auto small_impulse = translated.create_body(moving);
    for (unsigned i = 0; i < 128; ++i)
        translated.step();
    near(translated.state(small_impulse).velocity, moving.velocity, 1e-9f,
         "Small rigid velocity lost to world-position quantization");
    WorldConfig config;
    config.timestep = .001;
    config.gravity_z = config.damping = 0;
    config.max_step_halvings = 1;
    for (auto shape : {Shape::box, Shape::sphere}) {
        PhysicsWorld world(config);
        auto p = point();
        p.velocity = {.1f, 0, -1};
        const auto material = world.create_mpm({}, {p});
        BodyDesc desc;
        desc.shape = shape;
        desc.position = {1.3f, 1.4f, shape == Shape::box ? 1.15f : 1.f};
        desc.size = shape == Shape::box ? float3{2, 2, .4f} : float3{1, 1, 1};
        desc.friction = 0;
        desc.rotation = normalize(quat{.1f, 0, 0, .995f});
        const auto body = world.create_body(desc);
        world.step();
        const auto &after = world.mpm(material).points()[0];
        const auto rigid = world.state(body);
        require(!world.mpm_contacts().empty() && after.velocity.z > p.velocity.z &&
                    rigid.velocity.z < 0,
                "World MPM/rigid two-way response");
        near(after.velocity * p.mass + rigid.velocity * rigid.mass, p.velocity * p.mass, 2e-5f,
             "World MPM/rigid momentum");
        const auto &a = after.affine;
        const auto affine_angular =
            float3{a[2][1] - a[1][2], a[0][2] - a[2][0], a[1][0] - a[0][1]} *
            (p.mass * .2f * .2f * .25f);
        const auto angular =
            cross(after.position, after.velocity * p.mass) + affine_angular +
            cross(rigid.position, rigid.velocity * rigid.mass) +
            inertia_multiply(rigid.inertia, rigid.rotation, rigid.angular_velocity);
        near(angular, cross(p.position, p.velocity * p.mass), 3e-5f,
             "World MPM/rigid angular momentum");
        const auto groups = world.interaction_groups();
        require(groups.size() == 1 && groups[0].mpm.size() == 1 && groups[0].bodies.size() == 1,
                "MPM contact did not connect interaction group");
        auto filter = world.collision_filter(body);
        filter.mask = 0;
        world.set_collision_filter(body, filter);
        require(world.mpm_contacts().empty() && world.interaction_groups().size() == 2,
                "MPM body filter did not prune contacts");
        world.step();
        require(world.mpm_contacts().empty(), "Filtered MPM boundary regenerated contact");
    }
    // A co-falling boundary must not manufacture a material support impulse.
    config.gravity_z = -4;
    PhysicsWorld falling(config);
    const auto falling_material = falling.create_mpm({}, {point()});
    BodyDesc falling_box;
    falling_box.position = {1.3f, 1.4f, 1.15f};
    falling_box.size = {2, 2, .4f};
    const auto falling_body = falling.create_body(falling_box);
    falling.step();
    require(!falling.mpm_contacts().empty(), "Free-fall test missed boundary geometry");
    for (const auto &contact : falling.mpm_contacts())
        near(contact.grid_impulse, {}, 1e-8f, "Shared gravity created artificial MPM support");
    near(falling.mpm(falling_material).points()[0].velocity,
         falling.state(falling_body).velocity, 1e-7f, "MPM/rigid shared free fall");
    config.gravity_z = 0;

    // A later G2P failure must undo already-applied contact reactions and commits.
    config.max_step_halvings = 0;
    PhysicsWorld rollback(config), control(config);
    auto impacting = point();
    impacting.velocity = {0, 0, -1};
    auto escaping = point();
    escaping.position.x = 2.89f;
    escaping.velocity = {30, 0, 0};
    const auto restored_material = rollback.create_mpm({}, {impacting});
    const auto bad_material = rollback.create_mpm({}, {escaping});
    const auto restored_body = rollback.create_body(falling_box);
    const auto control_material = control.create_mpm({}, {impacting});
    const auto control_body = control.create_body(falling_box);
    rejects([&] { rollback.step(); });
    require(rollback.step_count() == 0 && rollback.mpm_contacts().empty() &&
                rollback.mpm_statistics().visits == 0 &&
                rollback.mpm_statistics().dissipation == 0,
            "Late material failure retained contact history/statistics");
    near(rollback.state(restored_body).velocity, {}, 1e-8f,
         "Late material failure retained rigid contact reaction");
    near(rollback.mpm(restored_material).points()[0].velocity, impacting.velocity, 1e-8f,
         "Late material failure retained earlier material commit");
    rollback.remove_mpm(bad_material);
    rollback.step();
    control.step();
    near(rollback.state(restored_body).velocity, control.state(control_body).velocity, 1e-8f,
         "MPM contact retry duplicated or lost rigid reaction");
    near(rollback.mpm(restored_material).points()[0].velocity,
         control.mpm(control_material).points()[0].velocity, 1e-8f,
         "MPM contact retry retained rejected grid state");
    config.max_step_halvings = 1;
    PhysicsWorld press(config);
    const auto material = press.create_mpm({}, {point()});
    BodyDesc platen;
    platen.motion = Motion::kinematic;
    platen.position = {1.3f, 1.4f, 1.9f};
    platen.size = {2, 2, .2f};
    platen.velocity = {0, 0, -.2f};
    const auto body = press.create_body(platen);
    press.step();
    require(press.mpm(material).points()[0].velocity.z < 0 &&
                press.mpm_statistics().boundary_work > 0,
            "Driven platen did not push material/report work");
    near(press.state(body).velocity, platen.velocity, 1e-8f,
         "MPM reaction altered prescribed velocity");
    float reaction = 0;
    for (const auto &c : press.mpm_contacts())
        reaction -= c.grid_impulse.z;
    require(reaction > 0, "Driven platen did not report reaction");
    press.remove_body(body);
    require(press.mpm_contacts().empty(), "Removed MPM boundary retained contacts");
    config.gravity_z = -4;
    config.damping = 2;
    PhysicsWorld floor(config);
    auto p = point();
    p.material = {80, 1000, .65f};
    const auto slime = floor.create_mpm({}, {p});
    BodyDesc base;
    base.motion = Motion::fixed;
    base.position = {1.3f, 1.4f, 1.15f};
    base.size = {2, 2, .4f};
    floor.create_body(base);
    for (unsigned i = 0; i < 600; ++i) {
        floor.step();
        const auto &state = floor.mpm(slime).points()[0];
        require(state.position.z > 1.3f && state.position.z < 1.65f && length(state.velocity) < 3,
                "MPM floor retention/stability envelope");
    }
    require(floor.step_count() == 600, "MPM floor stopped advancing");
    std::cout << "MPM floor 600 steps z=" << floor.mpm(slime).points()[0].position.z
              << " J=" << floor.mpm(slime).points()[0].volume_ratio << "\n";
    config.gravity_z = config.damping = 0;
    PhysicsWorld capacity(config);
    const auto id = capacity.create_mpm({}, {point()});
    BodyDesc wall;
    wall.motion = Motion::fixed;
    wall.position = {1.4f, 1.4f, 1.4f};
    wall.size = {.4f, 3, 3};
    for (unsigned i = 0; i < 2500; ++i)
        capacity.create_body(wall);
    bool exhausted = false;
    try {
        capacity.step();
    } catch (const std::length_error &) {
        exhausted = true;
    }
    require(exhausted && capacity.step_count() == 0 && capacity.mpm_contacts().empty(),
            "MPM contact capacity did not fail atomically");
    near(capacity.mpm(id).points()[0].position, point().position, 1e-8f,
         "MPM capacity rejection changed particles");
}
void material_press() {
    double final_volume[2]{};
    for (unsigned driven = 0; driven < 2; ++driven) {
        auto scene = instantiate_scene(fidgets::scenes::material_press(driven));
        auto &world = *scene.world;
        const auto material = scene.mpm[0];
        const auto press = scene.bodies[1];
        double work = 0, reaction = 0;
        for (unsigned step = 0; step < 1000; ++step) {
            world.step();
            work += world.mpm_statistics().boundary_work;
            for (const auto &contact : world.mpm_contacts())
                if (contact.body == press)
                    reaction -= contact.grid_impulse.z;
            for (const auto &p : world.mpm(material).points())
                require(p.position.z > 1.3f && p.position.z < 1.9f &&
                            p.position.z < world.state(press).position.z - .05f &&
                            p.position.x > 1 && p.position.x < 1.9f &&
                            p.position.y > 1 && p.position.y < 1.9f && length(p.velocity) < 3,
                        "Multi-particle press escaped stability envelope");
        }
        require(world.step_count() == 1000, "Press accepted every interval");
        require(std::abs(work - (driven ? .12 : 0) * reaction) < 1e-5 * (1 + std::abs(work)),
                "Press work and reaction balance");
        for (const auto &p : world.mpm(material).points())
            final_volume[driven] += p.rest_volume * p.volume_ratio;
        std::cout << "MPM press driven=" << driven << " volume=" << final_volume[driven]
                  << " work=" << work << " reaction=" << reaction << '\n';
        if (driven) {
            require(work > 0 && reaction > 0, "Multi-particle press did not report material load");
            world.remove_body(press);
            for (unsigned step = 0; step < 1000; ++step) {
                world.step();
                for (const auto &p : world.mpm(material).points())
                    require(p.position.z > 1.3f && p.position.z < 2.1f &&
                                p.position.x > .9f && p.position.x < 2 &&
                                p.position.y > .9f && p.position.y < 2 && length(p.velocity) < 3,
                            "Released material escaped recovery envelope");
            }
            double recovered_volume = 0;
            for (const auto &p : world.mpm(material).points())
                recovered_volume += p.rest_volume * p.volume_ratio;
            std::cout << "MPM press released volume=" << recovered_volume << '\n';
            require(recovered_volume > 1.01 * final_volume[driven] &&
                        recovered_volume < 1.05 * final_volume[0],
                    "Released material did not recover bounded volume");
        }
    }
    require(final_volume[1] < .99 * final_volume[0],
            "Driven press did not compress material relative to stationary control");
}
void granular_material_contact() {
    WorldConfig config; config.timestep=.001; config.gravity_z=config.damping=0;
    config.max_step_halvings=0;
    for (bool grain_first : {false,true}) for (float friction : {0.f,.6f}) {
        PhysicsWorld world(config);
        auto p=point(); p.velocity={.1f,0,-1};
        GrainDesc desc; desc.position={1.3f,1.4f,1}; desc.radius=.5f; desc.density=10;
        desc.material.friction=friction;
        GrainId grain; MpmId material;
        if (grain_first) grain=world.create_grain(desc);
        material=world.create_mpm({}, {p});
        if (!grain_first) grain=world.create_grain(desc);
        world.step();
        const auto &after=world.mpm(material).points()[0]; const auto g=world.state(grain);
        require(!world.mpm_contacts().empty() && after.velocity.z>p.velocity.z && g.velocity.z<0,
                "MPM/grain two-way response");
        near(after.velocity*p.mass+g.velocity*g.mass,p.velocity*p.mass,2e-5f,"MPM/grain momentum");
        if (friction>0) require(length(g.angular_velocity)>1e-5f,"Material friction must spin grain");
        const auto &a=after.affine;
        const auto affine_angular=float3{a[2][1]-a[1][2],a[0][2]-a[2][0],a[1][0]-a[0][1]}*(p.mass*.2f*.2f*.25f);
        near(cross(after.position,after.velocity*p.mass)+affine_angular+
             cross(g.position,g.velocity*g.mass)+g.angular_velocity*g.inertia,
             cross(p.position,p.velocity*p.mass),3e-5f,"MPM/grain angular momentum");
        require(world.mpm_statistics().dissipation>=0 && world.mpm_statistics().boundary_work==0,
                "Dynamic granular boundary energy accounting");
        const auto groups=world.interaction_groups();
        require(groups.size()==1 && groups[0].mpm.size()==1 && groups[0].grains.size()==1,
                "MPM/grain interaction graph");
        auto filter=world.collision_filter(grain); filter.mask=0;
        world.set_collision_filter(grain,filter);
        require(world.mpm_contacts().empty() && world.interaction_groups().size()==2,"Filtered grain prunes MPM contacts");
        world.step(); require(world.mpm_contacts().empty(),"Filtered grain contact regenerated");
        filter.mask=~0u; world.set_collision_filter(grain,filter); world.step();
        require(!world.mpm_contacts().empty(),"Restored grain filter misses contact");
        world.remove_grain(grain); require(world.mpm_contacts().empty(),"Removed grain retains MPM contact");
    }
    auto falling_config=config; falling_config.gravity_z=-9.8f;
    PhysicsWorld falling(falling_config); auto falling_point=point();
    const auto falling_material=falling.create_mpm({}, {falling_point});
    GrainDesc falling_desc; falling_desc.position={1.3f,1.4f,1};falling_desc.radius=.5f;
    const auto falling_grain=falling.create_grain(falling_desc); falling.step();
    near(falling.state(falling_grain).velocity,{0,0,-.0098f},1e-6f,"Grain gravity applied once");
    near(falling.mpm(falling_material).points()[0].velocity,{0,0,-.0098f},1e-6f,"Material shares grain free fall");
    for (const auto &contact:falling.mpm_contacts())
        near(contact.grid_impulse,{},1e-8f,"Common gravity must not create material/grain impulse");
    PhysicsWorld embedded(config); const auto embedded_material=embedded.create_mpm({}, {point()});
    GrainDesc enclosing;enclosing.position=point().position;enclosing.radius=1;
    embedded.create_grain(enclosing);rejects([&]{embedded.step();});
    require(embedded.step_count()==0 && embedded.mpm_contacts().empty(),"Deep grain embedding must reject transaction");
    near(embedded.mpm(embedded_material).points()[0].position,point().position,1e-9f,"Embedded material unchanged");
    PhysicsWorld rollback(config); auto p=point(); p.velocity={.1f,0,-1};
    const auto material=rollback.create_mpm({}, {p});
    GrainDesc desc; desc.position={1.3f,1.4f,1};desc.radius=.5f;desc.density=10;
    const auto grain=rollback.create_grain(desc); const auto before=rollback.state(grain);
    auto bad=point();bad.position={2.8f,2.8f,2.8f};bad.velocity={1000,0,0};
    rollback.create_mpm({}, {bad});
    rejects([&]{rollback.step();});
    require(rollback.step_count()==0 && rollback.mpm_contacts().empty(),"Rejected grain/material clock and contacts");
    near(rollback.state(grain).position,before.position,1e-9f,"Rejected grain/material position");
    near(rollback.state(grain).velocity,before.velocity,1e-9f,"Rejected grain/material velocity");
    near(rollback.state(grain).angular_velocity,before.angular_velocity,1e-9f,"Rejected grain/material spin");
    near(rollback.mpm(material).points()[0].velocity,p.velocity,1e-9f,"Rejected material velocity");
    std::cout << "CPU MPM/grain response, momentum, filtering and rollback passed\n";
}
void unsupported_pairs() {
    DeformableDesc mesh;
    mesh.nodes.push_back({{0, 0, 1}, {}, 1});
    const auto unsupported = [](auto action, const char *pair) {
        bool failed = false;
        try { action(); }
        catch (const std::invalid_argument &error) {
            failed = std::string(error.what()).find(pair) != std::string::npos;
        }
        require(failed, "Unsupported material pair lacked an explicit configuration error");
    };
    PhysicsWorld material_first;
    const auto m = material_first.create_mpm({}, {point()});
    unsupported([&] { material_first.create_grain({}); }, "DEM");
    unsupported([&] { material_first.create_deformable(mesh); }, "XPBD");
    require(material_first.grains().empty() && material_first.deformables().empty() &&
                material_first.contains(m), "Unsupported pair changed world ownership");
    material_first.remove_mpm(m);
    material_first.create_grain({});
    material_first.create_deformable(mesh);
    require(material_first.grains().size() == 1 && material_first.deformables().size() == 1,
            "Removing unsupported domain did not restore supported authoring");
    PhysicsWorld grain_first, mesh_first;
    const auto g = grain_first.create_grain({});
    const auto d = mesh_first.create_deformable(mesh);
    unsupported([&] { grain_first.create_mpm({}, {point()}); }, "DEM");
    unsupported([&] { mesh_first.create_mpm({}, {point()}); }, "XPBD");
    require(grain_first.mpm_domains().empty() && mesh_first.mpm_domains().empty(),
            "Rejected MPM authoring retained a domain");
    grain_first.remove_grain(g);
    mesh_first.remove_deformable(d);
    grain_first.create_mpm({}, {point()});
    mesh_first.create_mpm({}, {point()});
}
void device_layout() {
    using namespace fidgets::physics::compute;
    auto a = point(), b = point();
    a.velocity = {-.0f, .125f, -.25f};
    a.affine = {.01f, .02f, .03f, .04f, .05f, .06f, .07f, .08f, .09f};
    a.strain = {1.1f, .02f, .03f, .02f, 1.2f, .04f, .03f, .04f, 1.3f};
    a.volume_ratio = 1.1f;
    b.mass = 3; b.rest_volume = .02f; b.material = {12, 60, .4f};
    const auto packed = pack_mpm({}, {a, b});
    require(packed.points.size() == 18 && packed.grid[1].w == 2 &&
                packed.points[1].x == 0x80000000u,
            "MPM device layout lost count, stride or float bits");
    const auto decoded = unpack_mpm(packed);
    near(decoded.points[0].affine[1], a.affine[1], 1e-9f, "MPM device matrix row ordering");
    near(decoded.points[0].strain[2], a.strain[2], 1e-9f, "MPM device strain row ordering");
    const auto repacked = pack_mpm(decoded.grid, decoded.points);
    for (unsigned i = 0; i < packed.points.size(); ++i) {
        const auto x = packed.points[i], y = repacked.points[i];
        require(x.x == y.x && x.y == y.y && x.z == y.z && x.w == y.w,
                "MPM packed fields did not round trip exactly");
    }
    MpmDomain original({}, {a, b}), restored(decoded.grid, decoded.points);
    for (unsigned i = 0; i < 20; ++i) {
        original.step(.001f, {}); restored.step(.001f, {});
    }
    for (unsigned i = 0; i < 2; ++i)
        near(original.points()[i].position, restored.points()[i].position, 1e-9f,
             "MPM device layout changed continuation");
    auto bad = packed;
    bad.points.pop_back(); rejects([&] { unpack_mpm(bad); });
    bad = packed; bad.grid[1].w = UINT32_MAX; rejects([&] { unpack_mpm(bad); });
    bad = packed; bad.grid[1].x = UINT32_MAX; rejects([&] { unpack_mpm(bad); });
    bad = packed; bad.points[2].w = 1; rejects([&] { unpack_mpm(bad); });
    bad = packed; bad.points[0].w = 0; rejects([&] { unpack_mpm(bad); });
    bad = packed; bad.points[8].y = 0x7fc00000u; rejects([&] { unpack_mpm(bad); });
    require(unpack_mpm(pack_mpm({}, {})).points.empty(), "Empty packed MPM state");
}
} // namespace
void material_scene() {
    auto description = fidgets::scenes::material_spring_plate();
    description.impulses = {{0,500,{.15f,0,0},{0,0,.25f}},
                            {0,1000,{-.15f,0,0},{0,0,.25f}}};
    auto scene = instantiate_scene(description);
    for (unsigned step = 0; step < 2000; ++step) {
        scene.world->step();
        for (const auto &p : scene.world->mpm(scene.mpm[0]).points())
            require(std::isfinite(p.position.z) && std::abs(p.position.x)<.8f &&
                        std::abs(p.position.y)<.8f && p.position.z>-.1f && p.position.z<1.2f,
                    "Material spring plate remains bounded");
    }
    require(scene.world->step_count()==2000, "Material spring plate accepts every interval");
    std::cout << "Material spring plate: 2000 intervals and two pushes passed\n";
}
void particle_pointer_impulse() {
    MpmGridDescription grid;grid.size={8,8,8};grid.spacing=.1f;
    MpmPoint p;p.position={.3f,.3f,.3f};p.mass=.1f;p.rest_volume=.001f;p.material={0,0,0};
    MpmDomain domain(grid,{p});domain.particle_to_grid(.001f);domain.update_grid({});
    domain.apply_particle_impulse(0,{.001f,0,0});
    domain.grid_to_particle();domain.commit();
    require(std::abs(domain.points()[0].velocity.x*.1f-.001f)<1e-7f,
            "Material pointer stencil conserves prescribed impulse");
}
int main() {
    particle_pointer_impulse();
    granular_material_contact();
    mechanism_press();
    kinematic_commands();
    material_scene();
    device_layout();
    unsupported_pairs();
    material_press();
    transfers();
    affine_and_stress();
    relaxation();
    boundary_impulse();
    rejection();
    world_integration();
    scene_roundtrip();
    rigid_exchange();
    transferred_rigid_exchange();
    world_contacts();
    std::cout << "MPM mass, APIC transfer, stress balance, impulses and "
                 "rejected-state preservation passed\n";
}
