#pragma once
#include "avbd_toy.hpp"
#include "physics_engine/compute/mpm_packing.hpp"
#include "physics_engine/compute/rigid_world.hpp"
#include "rigid_integration_fixture.hpp"
#include "scenes/rigid_recipes.hpp"
namespace fidgets::tests {
// Case 147 is a browser regression; native GL single-point pointer motion
// is tracked separately from this WebGPU fix.
#if defined(__EMSCRIPTEN__)
constexpr unsigned rigid_world_case_count = 148;
#else
constexpr unsigned rigid_world_case_count = 147;
#endif
struct RigidWorldCase {
    physics::SceneDescription scene;
    physics::compute::RigidWorldCapacity capacity{32, 64, 4, 64};
    unsigned steps = 1, accepted = 1, error = 0;
    bool reference = true, stability = false, sieve = false, pile = false, moving_sieve = false, basket = false;
    unsigned basket_window = 0;
    bool elastic_sieve = false;
    bool elastic_fault = false;
    int expected_pointer_kind = -1;
    struct Live {
        unsigned step, body;
        avbd::float3 impulse{}, point{};
        physics::compute::LiveRigidImpulse::PointSpace space =
            physics::compute::LiveRigidImpulse::PointSpace::local;
        bool angular=false;
    };
    std::vector<Live> live;
    std::vector<std::pair<unsigned,unsigned>> releases;
    unsigned queued = 0, queue_error = 0;
    struct Pointer {
        unsigned step, action;
        physics::PointerRay ray{};
    };
    std::vector<Pointer> pointer;
};
// Independent queue oracle: append whole batches, consume only accepted steps,
// and preserve the previous batch when a later batch cannot fit. The payload
// comparison catches corruption/order changes that a count-only check misses.
inline std::vector<Record> rigid_world_retained_commands(const RigidWorldCase &f,
                                                         const std::vector<physics::BodyId> &handles) {
    std::vector<Record> retained;
    bool full = false;
    for (unsigned step = 0; step < f.steps; ++step) {
        std::vector<Record> batch;
        for (const auto &c : f.live) {
            if (c.step != step)
                continue;
            const auto id = handles.at(c.body);
            batch.push_back({id.slot, id.generation, id.world,
                             c.angular?3u:c.space == physics::compute::LiveRigidImpulse::PointSpace::local ? 0u : 1u});
            batch.push_back(pack({c.impulse.x, c.impulse.y, c.impulse.z, 0}));
            batch.push_back(pack({c.point.x, c.point.y, c.point.z, 0}));
        }
        for(const auto &[at,index]:f.releases)if(at==step){batch.push_back({index,0,handles.front().world,2});batch.push_back({});batch.push_back({});}
        if (!full) {
            if (retained.size() + batch.size() > 3 * physics::compute::RigidWorld::live_command_capacity)
                full = true;
            else
                retained.insert(retained.end(), batch.begin(), batch.end());
        }
        if (step < f.accepted)
            retained.clear();
    }
    return retained;
}
inline RigidWorldCase rigid_world_case(unsigned c, unsigned op) {
    using namespace physics;
    RigidWorldCase f;
    if(c==147){
        f=rigid_world_case(142,op);f.pointer.clear();f.reference=false;
        auto &domain=f.scene.mpm[0];
        domain.grid.size={17,17,17};domain.grid.spacing=.08f;
        domain.grid.origin={-.64f,9.36f,-.16f};
        auto &point=domain.points[0];
        // At a half-cell boundary, world-distance weights spuriously activate
        // a zero-mass node. Use the accepted state from a rejected live drag.
        point.position={.12306983023881912f,10.359999656677246f,.1808001548051834f};
        point.velocity={};
        f.scene.world.timestep=.0025;f.scene.world.max_step_halvings=0;
        auto origin=point.position+avbd::float3{0,0,1};
        f.pointer.push_back({0,1,{origin,{0,0,-1}}});
        f.pointer.push_back({1,2,{origin+avbd::float3{.02f,.02f,0},{0,0,-1}}});
        f.steps=f.accepted=op==0?2:op==1?4:32;
        f.expected_pointer_kind=7;return f;
    }
    if(c==146){
        f=rigid_world_case(139,op);
        f.live.push_back({0,0,{0,0,.002f},{},physics::compute::LiveRigidImpulse::PointSpace::local,true});
        return f;
    }
    if(c==145){
        f=rigid_world_case(142,0);f.steps=6;f.accepted=4;
        f.scene.constraints.push_back(SceneJoint{-1,0,{1,0,1},{},1000,0});
        f.releases.push_back({0,0});
        return f;
    }
    if(c==142){
        f=rigid_world_case(140,op);f.capacity.pointer=true;
        f.scene.grains[0].description.position.x=2;
        f.steps=f.accepted=op==0?1:op==1?8:32;
        f.pointer.push_back({0,1,{{1,-.18f,1.25f},{0,1,0}}});
        if(op>0)f.pointer.push_back({1,2,{{1.02f,-.18f,1.26f},{0,1,0}}});
        if(op==2)f.pointer.push_back({16,3,{}});
        f.expected_pointer_kind=op==2?0:7;return f;
    }
    if(c==143){
        f=rigid_world_case(141,op);f.reference=false;
        fidgets::scenes::apply_playground_gpu_profile(f.scene);
        f.capacity.mpm_iterations=fidgets::scenes::PlaygroundGpuProfile{}.material_iterations;
        f.steps=f.accepted=op==0?64:op==1?256:1000;return f;
    }
    if(c==144){
        f=rigid_world_case(130,op);f.scene.constraints.clear();
        f.scene.constraints.push_back(SceneJoint{-1,0,{1,0,1},{},1000,0});
        f.scene.world.gravity_z=-1;
        f.releases.push_back({op==0?0u:1u,0});return f;
    }
    if(c==138){
        f=rigid_world_case(130,op);auto &s=f.scene;
        BodyDesc base;base.motion=Motion::fixed;base.position={0,0,1};base.size={.2f,.2f,.2f};s.bodies.push_back({"mount base",base});
        s.constraints.clear();s.constraints.push_back(SceneSpring{1,0,{},{},20,.6f,30,2});
        s.impulses.push_back({0,0,{0,.2f,0},{1,0,1}});return f;
    }
    if(c==139){
        f=rigid_world_case(132,op);auto &s=f.scene;s.constraints.clear();
        s.constraints.push_back(SceneJoint{0,1,{},{},0,0,1.5f});
        s.bodies[0].description.angular_velocity.z=1;
        return f;
    }
    if(c==140){
        f=rigid_world_case(136,op);auto &s=f.scene;s.constraints.clear();
        s.world.timestep=.0001;
        MpmGridDescription grid;grid.size={9,9,9};grid.origin={.8f,-.2f,1.0f};grid.spacing=.05f;
        MpmPoint p;p.position={1,0,1.25f};p.mass=.01f;p.rest_volume=.0001f;p.material={8,45,.65f};
        s.grains[0].description.position={1,0,1.35f};
        s.mpm.push_back({"shared material",grid,{p}});
        return f;
    }
    if(c==141){
        fidgets::AvbdToy toy(fidgets::AvbdToy::playground_config());toy.set_scene(fidgets::AvbdToy::Scene::playground);
        f.scene=toy.authored_scene();f.scene.world.max_step_halvings=0;
        f.capacity.pairs=8192;f.capacity.contacts=2048;f.capacity.colors=16;f.capacity.coloring_rounds=64;
        f.capacity.grain_contacts=128;f.capacity.grain_body_contacts=128;f.capacity.mpm_contacts=1024;
        f.steps=f.accepted=op==0?1:op==1?4:16;return f;
    }
    if (c >= 130 && c <= 137) {
        auto &s = f.scene;
        s.world.timestep = .001;
        s.world.gravity_z = 0;
        s.world.damping = 0;
        s.world.iterations = 12;
        f.capacity.colors = f.capacity.coloring_rounds = 4;
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 4 : 32;
        BodyDesc body;
        body.shape = Shape::sphere;
        body.size = {.2f,.2f,.2f};
        body.density = 250;
        body.position = {1,0,1};
        s.bodies.push_back({"spring bob",body});
        SceneSpring spring{-1,0,{0,0,1},{},20,.6f};
        if (c == 131 || c == 137) {
            // Resolve the rest length from the rotated creation pose once.
            spring.rest_length = -1;
            spring.anchor_b = {.03f,.02f,0};
            s.bodies[0].description.rotation = avbd::quat{0,0,0,1} + avbd::float3{.1f,.2f,.3f};
            s.impulses.push_back({0,0,{0,.2f,0},body.position});
        }
        if (c == 132 || c == 133 || c == 134 || c == 137) {
            body.position = {0,0,1};
            body.rotation = avbd::quat{0,0,0,1} + avbd::float3{0,.1f,-.2f};
            s.bodies.push_back({"second spring body",body});
            spring.a = 1;
            spring.anchor_a = c == 137 ? avbd::float3{0,.03f,.01f} : avbd::float3{};
            if (c == 133)
                s.constraints.push_back(SceneJoint{-1,1,{0,0,1},{},INFINITY,0});
            if (c == 134) spring.rest_length = 1.4f;
        }
        if (c == 135) {
            s.bodies[0].description.position.z = .095f;
            spring.anchor_a.z = .095f;
            body.motion = Motion::fixed;
            body.shape = Shape::box;
            body.size = {4,4,.2f};
            body.position = {0,0,-.1f};
            s.bodies.push_back({"spring contact floor",body});
            s.world.gravity_z = -1;
        }
        s.constraints.push_back(spring);
        if (c == 136) {
            GrainDesc g;
            g.position = {1,0,1.179f};
            g.radius = .08f;
            g.density = 100;
            g.material = {2000,800,1,1,.5f};
            s.grains.push_back({"spring boundary load",g});
            f.capacity.grain_contacts = f.capacity.grain_body_contacts = 8;
        }
        return f;
    }
    if(c>=127&&c<=129){
        f.elastic_sieve=true;f.reference=op==0;
        f.steps=f.accepted=op==0?4:op==1?8000:16000;
        f.scene=fidgets::scenes::elastic_granular_sieve(c==127?0.f:c==128?.045f:.11f);
        f.capacity.pairs=2048;f.capacity.contacts=4;
        f.capacity.colors=f.capacity.coloring_rounds=2;
        f.capacity.surface_contacts=8;f.capacity.surface_colors=f.capacity.surface_rounds=8;
        f.capacity.surface_visits=4096;f.capacity.surface_body_contacts=32;
        f.capacity.grain_contacts=4;f.capacity.grain_body_contacts=8;
        f.capacity.grain_surface_pairs=2048;f.capacity.grain_surface_contacts=64;
        return f;
    }
    if(c==125||c==126){
        f=rigid_world_case(97,op);f.basket=true;
        f.steps=f.accepted=op==0?4:op==1?4000:24000;
        f.reference=op==0;f.stability=op!=0;
        f.basket_window=op==2?8000:std::min(f.steps,1000u);
        f.scene.world.max_step_halvings=1;
        f.capacity.pairs=128;f.capacity.contacts=16;
        f.capacity.surface_contacts=8;f.capacity.surface_colors=f.capacity.surface_rounds=2;
        f.capacity.surface_visits=256;f.capacity.surface_body_contacts=32;
        f.capacity.grain_contacts=8;f.capacity.grain_body_contacts=32;
        f.capacity.grain_surface_pairs=128;f.capacity.grain_surface_contacts=32;
        if(c==126)f.scene.grains.clear();
        return f;
    }
    if(c==124){
        f=rigid_world_case(121,op);f.moving_sieve=true;
        f.scene.world.damping=2;
        if(op==0)f.steps=f.accepted=1200;
        // Translate all bars together; the catch floor remains fixed.
        for(unsigned i=0;i<18;++i){auto &b=f.scene.bodies[i].description;
            b.motion=Motion::kinematic;b.velocity={.02f,0,0};}
        return f;
    }
    if(c==123){
        f.pile=true;f.reference=op==0;
        f.steps=f.accepted=op==0?32:op==1?12000:24000;
        auto &s=f.scene;s.world.timestep=.0005;s.world.gravity_z=-4;s.world.damping=2;
        s.world.iterations=1;s.world.max_step_halvings=2;
        f.capacity.pairs=32;f.capacity.contacts=4;
        f.capacity.colors=f.capacity.coloring_rounds=1;
        f.capacity.grain_contacts=512;f.capacity.grain_body_contacts=256;
        s.world.granular.max_grains=27;s.world.granular.max_contacts=768;
        BodyDesc wall;wall.motion=Motion::fixed;wall.position={0,0,-.05f};wall.size={1,1,.1f};
        s.bodies.push_back({"pile floor",wall});
        for(unsigned axis=0;axis<2;++axis)for(int side:{-1,1}){
            wall.position={0,0,.6f};wall.position[axis]=side*.45f;
            wall.size={1,1,1.2f};wall.size[axis]=.1f;
            s.bodies.push_back({"pile wall",wall});}
        for(unsigned z=0;z<3;++z)for(unsigned y=0;y<3;++y)for(unsigned x=0;x<3;++x){
            GrainDesc g;g.density=2500;g.radius=(x+y+z)%2?.08f:.1f;
            g.position={(float(x)-1)*.23f+.003f*float(z),(float(y)-1)*.23f-.002f*float(z),.3f+.24f*z};
            g.material={80000,32000,40,20,.6f};
            s.grains.push_back({"mixed-size pile grain",g});}
        return f;
    }
    if(c==122){
        // Overlapping prescribed rigid bodies must not consume solver contacts.
        // An actual box manifold would exceed this deliberately tiny capacity.
        f.steps=f.accepted=8;
        f.capacity.pairs=1;f.capacity.contacts=1;
        f.capacity.colors=f.capacity.coloring_rounds=1;
        auto &s=f.scene;s.world.timestep=.01f;s.world.gravity_z=0;
        s.world.damping=0;s.world.max_step_halvings=0;s.world.iterations=1;
        for(unsigned i=0;i<2;++i){BodyDesc b;b.shape=Shape::box;b.size={1,1,1};
            b.motion=(op==2||(op==1&&i==1))?Motion::kinematic:Motion::fixed;
            if(b.motion==Motion::kinematic)b.velocity={i?.1f:-.1f,0,0};
            s.bodies.push_back({"prescribed overlapping box",b});}
        return f;
    }
    if(c==121){
        f.sieve=true;f.steps=f.accepted=op==0?1000:op==1?6000:12000;
        auto &s=f.scene;s.world.timestep=.0005;s.world.gravity_z=-4;s.world.damping=0;
        s.world.iterations=1;s.world.max_step_halvings=1;
        f.capacity.pairs=128;f.capacity.contacts=64;f.capacity.colors=f.capacity.coloring_rounds=1;
        f.capacity.grain_contacts=4;f.capacity.grain_body_contacts=32;
        s.world.granular.max_grains=2;s.world.granular.max_contacts=64;
        BodyDesc bar;bar.motion=Motion::fixed;
        for(unsigned axis=0;axis<2;++axis)for(int i=-4;i<=4;++i){
            bar.position={0,0,.5f};bar.position[axis]=i*.2f;
            bar.size={2,2,.04f};bar.size[axis]=.04f;
            s.bodies.push_back({"sieve bar",bar});
        }
        bar.position={0,0,-.1f};bar.size={3,3,.2f};s.bodies.push_back({"catch floor",bar});
        GrainDesc g;g.material={20000,8000,40,20,.6f};
        g.radius=.045f;g.position={.1f,.1f,.9f};s.grains.push_back({"passing grain",g});
        g.radius=.11f;g.position={.5f,.5f,.9f};s.grains.push_back({"retained grain",g});
        return f;
    }
    if(c==119 || c==120){
        f=rigid_world_case(116,op);
        if(c==119){
            f.scene.impulses.push_back({0,0,{.01f,0,0},{0,.2f,3}});
            f.live.push_back({0,0,{.005f,0,0},{0,0,.02f}});
        }else{
            f.capacity.pointer=true;f.capacity.pointer_settings.stiffness=1;
            f.pointer={{0,1,{{0,0,5},{0,0,-1}}},{0,2,{{.02f,0,5},{0,0,-1}}}};
            f.expected_pointer_kind=6;
        }
        return f;
    }
    if(c>=116 && c<=118){
        f=rigid_world_case(c==116?93:c==117?99:103,op);
        f.scene.world.max_step_halvings=c==117?1:2;
        f.capacity.trace_faults=true;
        if(c==116){f.scene.world.timestep=.004;f.steps=f.accepted=1;}
        return f;
    }
    if (c==114 || c==115) return rigid_world_case(93,op);
    if (c==112 || c==113) {
        f=rigid_world_case(93,op);f.steps=6;f.accepted=4;
        if(c==112)f.live.push_back({0,0,{.01f,0,0},{0,0,.02f}});
        else {
            f.capacity.pointer=true;f.capacity.pointer_settings.stiffness=1;
            f.pointer={{0,1,{{0,0,5},{0,0,-1}}},{0,2,{{.02f,0,5},{0,0,-1}}}};
            f.expected_pointer_kind=6;
        }
        return f;
    }
    if (c >= 109 && c <= 111) {
        f = rigid_world_case(93, op);
        f.steps = 6; f.accepted = 4;
        return f;
    }
    if (c == 108) return rigid_world_case(93, op);
    if (c == 106 || c == 107) {
        f = rigid_world_case(93, op);
        f.steps = c == 106 ? 4 : 3;
        f.accepted = c == 106 ? 4 : 1;
        f.error = c == 106 ? 0 : 524288;
        return f;
    }
    f.capacity.trace_faults = c == 5;
    if (c == 97 || c == 105) {
        f.scene = fidgets::scenes::mixed_granular_tray();
        // Match the live scene: only the two supports are writable rigid bodies.
        f.capacity.colors = f.capacity.coloring_rounds = 2;
        f.capacity.pairs = 128;
        f.capacity.contacts = 256;
        f.capacity.surface_contacts = 32;
        f.capacity.surface_colors = f.capacity.surface_rounds = 8;
        f.capacity.grain_contacts = f.capacity.grain_body_contacts = 128;
        f.capacity.grain_surface_pairs = 64;
        f.capacity.grain_surface_contacts = 32;
        f.steps = f.accepted = op == 0 ? 4 : op == 1 ? 512 : 4096;
        f.stability = op == 2;
        if (c == 105) {
            f.scene.world.max_step_halvings = 1;
            f.capacity.trace_faults = true;
            f.steps = f.accepted = op == 0 ? 4096 : op == 1 ? 8192 : 16384;
            f.stability = true;
            const float strength = op == 2 ? .75f : .15f;
            for (unsigned step = 0; step < f.steps; step += 2000)
                f.live.push_back({step,1,{(step/2000)%2 ? -strength : strength,0,0},{}});
        }
        f.reference = !f.stability;
        return f;
    }
    if (c >= 91) {
        f.capacity.trace_faults = c >= 98;
        auto &s = f.scene;
        const unsigned count = op == 0 ? 2 : op == 1 ? 16 : 43;
        s.world.timestep = .0005;
        s.world.max_step_halvings = 0;
        s.world.gravity_z = 0;
        s.world.damping = c == 93 ? 10.f : 0.f;
        s.world.iterations = 8;
        s.coupling_iterations = 32;
        s.world.granular.max_grains = count;
        s.world.granular.max_contacts = 8 * count;
        s.world.granular.max_neighbors = 4096;
        f.capacity.pairs = f.capacity.contacts = 8 * count;
        f.capacity.surface_contacts = 4 * count;
        f.capacity.grain_contacts = f.capacity.grain_body_contacts = 4 * count;
        f.capacity.grain_surface_pairs = 8 * count;
        f.capacity.grain_surface_contacts = 4 * count;
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 4 : 8;
        for (unsigned i = 0; i < count; ++i) {
            const float x = .8f * (i % 8), y = .8f * (i / 8);
            BodyDesc b;
            b.position = {x, y + .2f, 3};
            b.size = {.1f, .1f, .1f};
            b.density = 100;
            s.bodies.push_back({"support", b});
            s.constraints.push_back(SceneJoint{-1, int(i), b.position, {}, 100, 100});
            DeformableDesc d;
            d.nodes = {
                {{x - .2f, y - .2f, 2}, {}, 0}, {{x + .2f, y - .2f, 2}, {}, 0}, {{x, y + .2f, 2}, {}, .25f}};
            d.edges = {{{0, 1}}, {{1, 2}}, {{2, 0}}};
            d.edge_compliance = .005f;
            d.surface = {{{0, 1, 2}}};
            d.collision = DeformableDesc::Collision::frictional_shapes;
            d.friction = .5f;
            s.deformables.push_back({"membrane", d});
            s.attachments.push_back({i, 2, i, {0, 0, -1}});
            GrainDesc g;
            g.position = {x, y, c == 92 ? 2.5f : c == 98 ? 2.07f : 2.095f};
            g.radius = .1f;
            g.density = 100;
            g.material.normal_stiffness = 1000;
            g.material.tangent_stiffness = 500;
            g.velocity = {.02f, 0, 0};
            g.material.normal_damping = .01f;
            g.material.tangent_damping = .005f;
            g.material.friction = .5f;
            s.grains.push_back({"load", g});
        }
        if (c >= 99) {
            f.steps = 1;
            f.accepted = c == 99 || c == 102 ? 0 : 1;
            f.error = f.accepted ? 0 : 8388608;
            for (auto &grain : s.grains) {
                grain.description.position.z = 2.0751f;
                grain.description.velocity = {0, 0, c == 100 ? 2.f : c == 102 ? 0.f : -2.f};
                grain.description.material = {1, 1, 0, 0, 0};
                if (c == 101)
                    grain.description.filter.mask = 0;
            }
            if (c == 102) {
                s.attachments.clear();
                for (auto &mesh : s.deformables)
                    for (auto &node : mesh.description.nodes) {
                        node.mass = .25f;
                        node.velocity = {0, 0, 2};
                    }
            }
            if (c == 103) {
                f.accepted = 0;
                f.error = 512;
                f.capacity.grain_surface_contacts = 1;
                for (auto &grain : s.grains) {
                    // Start outside the 5 mm surface margin, then enter it during drift.
                    grain.description.position.z = 2.106f;
                    grain.description.velocity.z = -14.f;
                }
            }
            if (c == 104) {
                f.steps = 2;
                f.accepted = 1;
                f.error = 8388608;
                for (auto &grain : s.grains) {
                    grain.description.position.z = 2.0765f;
                    grain.description.velocity = {.02f, 0, -2};
                    grain.description.material.friction = .5f;
                }
            }
            auto oracle = instantiate_scene(s);
            bool rejected = false;
            try {
                for (unsigned i = 0; i < f.steps; ++i)
                    oracle.world->step();
            } catch (const StepRejected &) {
                rejected = true;
            }
            if (rejected != bool(f.error && c != 103))
                throw std::runtime_error("Grain/surface proposal CPU oracle acceptance");
        }
        if (c == 98) {
            f.accepted = 0;
            f.error = 8388608;
        }
        if (c == 94) {
            f.capacity.grain_surface_contacts = 1;
            f.accepted = 0;
            f.error = 512;
        }
        if (c == 95) {
            f.steps = 4;
            f.accepted = 2;
            f.error = 8;
            f.elastic_fault = true;
        }
        if (c == 96) {
            s.world.granular.max_contacts = 1;
            for (unsigned i = 1; i < count; ++i)
                s.grains[i].description.position.z = 4;
            s.grains[1].description.position = {0, .2f, 3.145f};
            f.accepted = 0;
            f.error = 64;
        }
        return f;
    }
    if (c >= 83) {
        auto &s = f.scene;
        s.world.timestep = 1.0 / 480;
        s.world.max_step_halvings = 0;
        s.world.gravity_z = s.world.damping = 0;
        s.world.iterations = 8;
        const unsigned count = op == 0 ? 2 : op == 1 ? 129 : 257;
        s.world.granular.max_grains = count;
        s.world.granular.max_neighbors = 4096;
        s.world.granular.max_contacts = 4 * count;
        f.capacity.grain_contacts = f.capacity.grain_body_contacts = 2 * count;
        f.capacity.pointer = true;
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 8 : 120;
        for (unsigned i = 0; i < count; i++) {
            GrainDesc g;
            g.radius = .12f;
            g.position = {float(i % 16) * .4f, float(i / 16) * .4f, 2};
            g.rotation = {0, .258819045f, 0, .965925826f};
            s.grains.push_back({"grain-" + std::to_string(i), g});
        }
        PointerRay press{{0, 0, 5}, {0, 0, -1}}, move{{.15f, 0, 5}, {0, 0, -1}};
        if (c == 84) {
            BodyDesc b;
            b.motion = Motion::fixed;
            b.position = {0, 0, 3};
            s.bodies.push_back({"occluder", b});
        }
        if (c == 85)
            press.origin.x = -1;
        f.pointer = {{0, 1, press}, {c == 86 ? 0u : 1u, 2, move}};
        if (c == 87)
            f.pointer.push_back({4, 3, {}});
        if (c == 88) {
            BodyDesc b;
            b.motion = Motion::fixed;
            b.size = {8, 8, .1f};
            b.position = {0, 0, 1.83f};
            s.bodies.push_back({"floor", b});
            s.world.gravity_z = -.4f;
        }
        if (c == 89)
            f.pointer = {{0, 1, press}, {0, 3, {}}};
        if (c == 90) {
            BodyDesc b;
            b.position = {-2, 0, 2};
            s.bodies.push_back({"rejectable body", b});
            f.live.push_back({2, 0, {10000, 0, 0}, {}});
            if (f.steps > 2) {
                f.accepted = 2;
                f.error = 8388608;
                f.queued = 1;
            }
        }
        return f;
    }
    if (c == 82) {
        f.scene = scenes::granular_platform();
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 240 : 2400;
        f.capacity.grain_contacts = f.capacity.grain_body_contacts = 192;
        return f;
    }
    if (c >= 70) {
        auto &s = f.scene;
        const unsigned grains = op == 0 ? 2 : op == 1 ? 129 : 257;
        s.world.timestep = c == 74 || c == 80 ? .00005 : .000125;
        s.world.max_step_halvings = 0;
        s.world.gravity_z = 0;
        s.world.damping = 0;
        s.world.iterations = op == 0 ? 1 : op == 1 ? 4 : 8;
        s.world.granular.max_grains = grains;
        s.world.granular.max_contacts = 8 * grains;
        s.world.granular.max_neighbors = 4096;
        f.capacity.grain_contacts = f.capacity.grain_body_contacts = 4 * grains;
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 4 : 16;
        auto body = [&](BodyDesc b) { s.bodies.push_back({"body-" + std::to_string(s.bodies.size()), b}); };
        auto grain = [&](GrainDesc g) {
            s.grains.push_back({"grain-" + std::to_string(s.grains.size()), g});
        };
        if (c == 70) {
            s.world.gravity_z = -4;
            s.world.damping = .7;
            s.world.timestep = .01;
            for (unsigned i = 0; i < grains; ++i) {
                GrainDesc g;
                g.radius = .2;
                g.density = 50;
                g.position = {float(i % 16), float(i / 16), 1};
                g.velocity = {.1f, 0, 0};
                grain(g);
            }
        } else if (c == 74 || c == 80) {
            s.world.gravity_z = -4;
            s.world.damping = .5;
            BodyDesc b;
            b.size = {8, 8, 1};
            b.density = 2;
            body(b);
            s.constraints.push_back(SceneJoint{-1, 0, {}, {}, 20000, 0});
            for (unsigned i = 0; i < grains; ++i) {
                GrainDesc g;
                g.radius = .2;
                g.density = 50;
                g.position = {float(i % 16) * .42f - 3.15f, float(i / 16) * .42f - 3.15f, .69f};
                grain(g);
            }
            f.steps = f.accepted = op == 0 ? 16 : op == 1 ? 32 : 64;
        } else if (c == 75 || c == 76 || c == 81) {
            s.world.gravity_z = -4;
            BodyDesc b;
            b.shape = Shape::sphere;
            b.size = {.4f, .4f, .4f};
            b.position = {0, 0, .15f};
            b.density = 20;
            body(b);
            b.shape = Shape::box;
            b.size = {8, 8, .5f};
            b.position = {0, 0, -.3f};
            b.motion = c == 76 ? Motion::kinematic : Motion::fixed;
            b.density = 0;
            b.velocity = c == 76 ? avbd::float3{0, 0, .05f} : avbd::float3{};
            body(b);
            GrainDesc g;
            g.radius = .1;
            g.density = 50;
            g.position = {0, 0, .44f};
            grain(g);
            if (c == 81) {
                g.position.z = .63f;
                grain(g);
            }
        } else {
            const unsigned count = c == 71 ? grains : 1;
            for (unsigned i = 0; i < count; ++i) {
                BodyDesc b;
                b.shape = c == 72 || c == 73 ? Shape::box : Shape::sphere;
                b.size = b.shape == Shape::sphere ? avbd::float3{.4f, .4f, .4f} : avbd::float3{.6f, .8f, 1};
                b.density = 2;
                b.position = {float(i % 16) * 2, float(i / 16) * 2, 0};
                if (c == 72 || c == 73)
                    b.rotation = avbd::normalize(avbd::quat{.3f, -.2f, .1f, 1});
                if (c == 73) {
                    b.motion = Motion::kinematic;
                    b.density = 0;
                    b.velocity = {.1f, .05f, 0};
                    b.angular_velocity = {.2f, -.1f, .15f};
                }
                body(b);
                GrainDesc g;
                g.radius = .2;
                g.density = 50;
                g.position = b.position + avbd::rotate(b.rotation, b.shape == Shape::sphere
                                                                       ? avbd::float3{.39f, 0, 0}
                                                                       : avbd::float3{.12f, .08f, .69f});
                grain(g);
            }
            if (c == 79) {
                auto g = s.grains[0].description;
                g.position.x = .77f;
                grain(g);
                s.world.granular.max_contacts = 1;
            }
        }
        if (c == 77) {
            f.steps = f.accepted = op == 0 ? 4 : op == 1 ? 8 : 16;
            f.live = {{0, 0, {.0002f, .0001f, 0}, {}}, {2, 0, {-.0001f, 0, .0001f}, {}}};
        }
        if (c == 78 || c == 81) {
            f.steps = 4;
            f.accepted = 2;
            f.error = 8388608;
            f.live = {{2, 0, {100, 0, 0}, {}}};
            f.queued = 1;
        }
        if (c == 79 || c == 80) {
            f.steps = 2;
            f.accepted = 0;
            f.error = 64;
        }
        if (c == 80)
            f.capacity.grain_body_contacts = 1;
        return f;
    }
    if (c >= 53) {
        auto &s = f.scene;
        s.world.timestep = .01;
        s.world.gravity_z = s.world.damping = 0;
        s.world.iterations = 8;
        s.world.max_step_halvings = 0;
        s.coupling_iterations = 16;
        f.capacity.pointer = true;
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 8 : 32;
        BodyDesc b;
        b.shape = Shape::sphere;
        b.position = {0, 0, 2};
        s.bodies.push_back({"grabbable sphere", b});
        PointerRay press{{0, 0, 5}, {0, 0, -1}}, move{{.5f, 0, 5}, {0, 0, -1}};
        if (c == 54 || c == 59) {
            auto &box = s.bodies[0].description;
            box.shape = Shape::box;
            box.size = {1, .6f, .4f};
            box.rotation = avbd::quat{0, .258819045f, 0, .965925826f};
        }
        if (c == 55 || c == 56 || c == 62 || c == 66) {
            DeformableDesc d;
            d.nodes = {{{0, 0, 3.5f}, {}, 0}, {{0, 0, 2.5f}, {}, .1f}};
            d.edges = {{0, 1}};
            d.edge_compliance = .002f;
            if (c == 56 || c == 62) {
                d.nodes.push_back({{0, 0, 1.5f}, {}, .1f});
                d.edges.push_back({1, 2});
                s.bodies[0].description.position.z = 1.5f;
                s.bodies[0].description.size = {.4f, .4f, .4f};
                s.attachments.push_back({0, 2, 0, {}});
            } else
                s.bodies.clear();
            if (c == 66) {
                d.nodes = {{{0, 0, 2.5f}, {}, 0}, {{0, 1, 2.5f}, {}, .1f}};
                d.edges.clear();
            }
            s.deformables.push_back({"grabbable strand", d});
            press = {{0, -3, 2.5f}, {0, 1, 0}};
            move = {{.5f, -3, 2.5f}, {0, 1, 0}};
        }
        if (c == 57) {
            auto fixed = b;
            fixed.motion = Motion::fixed;
            fixed.position = {0, -1.2f, 2};
            s.bodies.push_back({"occluder", fixed});
            press = {{0, -3, 2}, {0, 1, 0}};
            move = {{.5f, -3, 2}, {0, 1, 0}};
        }
        if (c == 58) {
            s.bodies[0].description.size = {.16f, .16f, .16f};
            // Keep the equal-radius hit tie while giving this small grabbable
            // sphere enough inertia for the 350 N/m pointer at a 10 ms step.
            s.bodies[0].description.density = 1000;
            DeformableDesc d;
            d.nodes = {{{0, 0, 2}, {}, .1f}};
            s.deformables.push_back({"tie marker", d});
        }
        if (c == 59) {
            press = {{0, 0, 2}, {1, 0, 0}};
            move = {{0, .5f, 2}, {1, 0, 0}};
        }
        if (c == 60)
            press.origin = {100, 100, 5};
        if (c == 61)
            press.origin = {0, 0, 1000};
        if (c == 65)
            press.max_distance = 1;
        if (c == 67) {
            for (unsigned i = 1; i < 129; ++i) {
                auto next = b;
                next.position.x = 4.f * i;
                s.bodies.push_back({"other sphere", next});
            }
            press.origin.x = 512;
            move.origin.x = 512.5f;
            f.capacity.pairs = 256;
        }
        if (c == 68) {
            press = {{.5f, 0, 2}, {10, 0, 0}};
            move = {{.5f, .5f, 2}, {1, 0, 0}};
        }
        if (c == 69) {
            DeformableDesc d;
            d.nodes = {{{-1, -1, 3}, {}, 0}, {{1, -1, 3}, {}, 0}, {{0, 1, 3}, {}, 0}};
            d.surface = {{0, 1, 2}};
            s.deformables.push_back({"surface occluder", d});
        }
        f.pointer = {{0, 1, press}, {c == 63 ? 0u : 1u, 2, move}, {16, 3, {}}};
        if (c == 60) {
            f.pointer[1].ray = {{0, 0, 5}, {0, 0, -1}};
            f.pointer.push_back({2, 1, {{0, 0, 5}, {0, 0, -1}}});
            f.pointer.push_back({3, 2, move});
        }
        if (c == 64)
            f.pointer = {{0, 1, press}, {0, 3, {}}};
        if (c == 62) {
            f.elastic_fault = true;
            f.pointer.push_back({2, 2, {{1, -3, 2.5f}, {0, 1, 0}}});
            if (f.steps > 2) {
                f.accepted = 2;
                f.error = 8;
            }
        }
        const int kinds[] = {1, 1, 2, 2, 3, 1, 1, 0, 1, 2, 1, 0, 0, 4, 1, 1, 5};
        f.expected_pointer_kind = (op == 2 && c != 62) ? 0 : kinds[c - 53];
        if (c == 60 && op == 1)
            f.expected_pointer_kind = 1;
        return f;
    }
    if (c == 51 || c == 52) {
        f.scene = scenes::elastic_contact_tray();
        if (c == 52)
            f.scene.bodies.erase(f.scene.bodies.begin() + 3, f.scene.bodies.begin() + 5);
        f.capacity = {128, 256, 4, 4, 32, 8, 8, 4096, 4096, 4096};
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 120 : 600;
        f.reference = false;
        return f;
    }
    if (c >= 34) {
        auto &s = f.scene;
        s.world.timestep = .01;
        s.world.gravity_z = s.world.damping = 0;
        s.world.max_step_halvings = 0;
        s.world.iterations = 8;
        s.coupling_iterations = 32;
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 4 : 16;
        f.capacity.surface_contacts = 8;
        f.capacity.surface_colors = f.capacity.surface_rounds = 8;
        f.capacity.surface_visits = 512;
        f.capacity.surface_body_contacts = 16;
        const unsigned count = c == 38 ? 129 : c == 39 || c == 41 || c == 42 ? 2 : 1;
        if (c == 38) {
            f.capacity.pairs = 512;
            f.capacity.surface_contacts = 256;
            f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 2 : 8;
        }
        for (unsigned i = 0; i < count; ++i) {
            BodyDesc b;
            b.position = {4.f * i, 0, 1.5f};
            b.velocity = {0, 0, -.2f};
            b.shape = c == 36 ? Shape::box : Shape::sphere;
            b.size = c == 36 ? avbd::float3{.4f, .4f, .4f} : avbd::float3{1, 1, 1};
            if (c == 36)
                b.position.z = 1.2f;
            b.density = 3;
            b.friction = .5f;
            if (c == 37)
                b.velocity.x = .1f;
            s.bodies.push_back({"surface load", b});
            DeformableDesc d;
            d.nodes = {{{4.f * i - 1, -1, 1}, {}, c == 35 ? 0.f : 1.f},
                       {{4.f * i + 1, -1, 1}, {}, c == 35 ? 0.f : 2.f},
                       {{4.f * i, 1, 1}, {}, c == 35 ? 0.f : .5f}};
            d.surface = {{0, 1, 2}};
            d.collision = c == 36 ? DeformableDesc::Collision::frictional_shapes
                                  : DeformableDesc::Collision::frictional_spheres;
            d.friction = .5f;
            s.deformables.push_back({"contact triangle", d});
        }
        if (c == 40) {
            f.elastic_fault = true;
            f.live.push_back({2, 0, {.01f, 0, 0}});
            if (f.steps > 2) {
                f.accepted = 2;
                f.error = 8;
                f.queued = 1;
            }
        }
        if (c == 39 || c == 41) {
            if (c == 39)
                f.capacity.surface_contacts = 1;
            else
                f.capacity.pairs = 1;
            f.accepted = 0;
            f.error = c == 39 ? 512 : 64;
            f.live.push_back({0, 0, {.01f, 0, 0}});
            f.queued = 1;
        }
        if (c == 42) {
            // Two distinct non-touching spheres contact the same triangle.
            s.bodies[0].description.size = s.bodies[1].description.size = {.2f, .2f, .2f};
            s.bodies[0].description.position = {-.2f, 0, 1.1f};
            s.bodies[1].description.position = {.2f, 0, 1.1f};
            s.deformables.resize(1);
            f.capacity.surface_colors = 1;
            f.error = compute::schedule_budget_exceeded;
            f.accepted = 0;
        }
        if (c >= 43) {
            auto &d = s.deformables[0].description;
            d.nodes = {{{-1, -1, 1}, {}, 1}, {{1, -1, 1}, {}, 1}, {{1, 1, 1}, {}, 1}, {{-1, 1, 1}, {}, 1}};
            d.surface = {{0, 1, 2}, {0, 2, 3}};
            if (c == 44) {
                d.nodes.push_back({{0, 0, 1}, {}, 1});
                d.surface = {{0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}};
            }
            if (c == 45) {
                d.nodes.insert(d.nodes.end(),
                               {{{-1, -1, 1}, {}, 1}, {{1, 1, 1}, {}, 1}, {{-1, 1, 1}, {}, 1}});
                d.surface[1] = {4, 5, 6};
            }
            if (c == 46) {
                d.surface.resize(1);
                s.deformables.push_back({"distinct overlapping mesh", d});
            }
            if (c == 47) {
                auto &b = s.bodies[0].description;
                b.shape = Shape::box;
                b.size = {.4f, .4f, .4f};
                b.position.z = 1.2f;
                d.collision = DeformableDesc::Collision::frictional_shapes;
                for (auto &node : d.nodes)
                    node.mass = 0;
            }
            if (c == 48) {
                // Distinct nearby parallel surfaces must retain their contacts.
                d.nodes.insert(d.nodes.end(),
                               {{{-1, -1, .999f}, {}, 1}, {{1, 1, .999f}, {}, 1}, {{-1, 1, .999f}, {}, 1}});
                d.surface[1] = {4, 5, 6};
            }
            if (c == 49) {
                f.capacity.surface_reduction_visits = 1;
                f.accepted = 0;
                f.error = compute::traversal_budget_exceeded;
                f.live.push_back({0, 0, {.01f, 0, 0}});
                f.queued = 1;
            }
            if (c == 50)
                d.surface[1] = {3, 2, 0};
        }
        return f;
    }
    if (c == 33) {
        f.scene = scenes::elastic_mechanism_board();
        f.capacity = {128, 256, 5, 5};
        f.steps = f.accepted = op == 0 ? 1 : op == 1 ? 120 : 600;
        // CPU and GPU use different valid graph/color orders in this contact
        // scene. Check physical support and constraint geometry independently.
        f.reference = false;
        return f;
    }
    auto &s = f.scene;
    s.world.timestep = .01;
    s.world.gravity_z = 0;
    s.world.damping = 0;
    s.world.max_step_halvings = 0;
    s.world.iterations = 8;
    f.steps = op == 0 ? 1 : op == 1 ? 8 : 64;
    f.accepted = f.steps;
    auto body = [&](avbd::float3 position, Shape shape = Shape::sphere, Motion motion = Motion::dynamic,
                    avbd::float3 size = {1, 1, 1}) {
        BodyDesc b;
        b.position = position;
        b.shape = shape;
        b.motion = motion;
        b.size = size;
        s.bodies.push_back({"fixture", b});
    };
    if (c >= 25) {
        f.steps = op == 0 ? 1 : op == 1 ? 4 : 16;
        f.accepted = f.steps;
        s.world.gravity_z = -4;
        s.world.damping = .1f;
        s.coupling_iterations = 16;
        const auto mesh = [&](unsigned index, avbd::float3 point, float compliance) {
            DeformableDesc d;
            auto fixed = point;
            fixed.z += 1;
            d.nodes = {{fixed, {}, 0}, {point, {}, .1f}};
            d.edges = {{0, 1}};
            d.edge_compliance = .02f;
            d.edge_compliances = {compliance};
            s.deformables.push_back({"support " + std::to_string(index), d});
            s.attachments.push_back({unsigned(s.deformables.size() - 1), 1, index, {}});
        };
        if (c == 25) {
            DeformableDesc chain;
            chain.nodes = {{{0, 0, 3}, {}, 0}, {{0, 0, 2}, {.1f, 0, 0}, .1f}, {{0, 0, 1}, {}, .1f}};
            chain.edges = {{0, 1}, {1, 2}};
            chain.edge_compliances = {.001f, .02f};
            s.deformables.push_back({"graded chain", chain});
            DeformableDesc tet;
            tet.nodes = {{{3, 0, 2}, {}, .1f},
                         {{4, 0, 2}, {}, .2f},
                         {{3, 1, 2}, {}, .3f},
                         {{3, 0, 3}, {.1f, 0, .05f}, .4f}};
            tet.tetrahedra = {{0, 1, 2, 3}};
            tet.volume_compliances = {.0001f};
            s.deformables.push_back({"compliant tetrahedron", tet});
            return f;
        }
        if (c == 26) {
            body({0, 0, 2});
            mesh(0, {0, 0, 2}, .002f);
            return f;
        }
        const unsigned balls = c == 32 ? 129 : c == 28 || c == 31 ? 2 : 1;
        if (c == 32)
            f.capacity = {1024, 512, 4, 64};
        body({float(balls - 1), 0, -.5f}, Shape::box, Motion::fixed, {float(2 * balls + 4), 4, 1});
        for (unsigned i = 0; i < balls; ++i) {
            body({2.f * i, 0, .49f});
            mesh(i + 1, {2.f * i, 0, .49f}, i % 2 ? .01f : .002f);
        }
        if (c == 29 || c == 30)
            s.constraints.push_back(SceneJoint{-1, 1, {0, 0, .49f}, {}, 200, 0});
        if (c == 29) {
            f.elastic_fault = true;
            if (f.steps > 2) {
                f.accepted = 2;
                f.error = 8;
                f.queued = 1;
            }
            f.live.push_back({2, 1, {.01f, 0, 0}});
        }
        if (c == 30) {
            s.impulses.push_back({1, 0, {0, 0, .02f}, {0, 0, .49f}});
            f.live.push_back({2, 1, {0, 0, -.01f}});
        }
        if (c == 31) {
            f.capacity.contacts = 1;
            f.accepted = 0;
            f.error = 512;
            f.queued = 1;
            f.live.push_back({0, 1, {.01f, 0, 0}});
        }
        if (c == 32) {
            f.steps = op == 0 ? 1 : op == 1 ? 2 : 8;
            f.accepted = f.steps;
        }
        return f;
    }
    if (c >= 15 && c != 24) {
        if (c == 18) {
            f.capacity = {512, 512, 4, 64};
            for (unsigned i = 0; i < 130; ++i)
                body({float(i) * 2, 0, 3});
            for (unsigned i = 0; i < 256; ++i)
                f.live.push_back({0, i % 130, {0, .001f, 0}});
            return f;
        }
        body({0, 0, 3});
        if (c == 15 || c == 20 || c == 21 || c == 22) {
            f.live.push_back({0, 0, {.1f, 0, 0}});
            if (c == 15) {
                s.impulses.push_back({0, 0, {.02f, 0, 0}, {0, 0, 3}});
                f.live.push_back({2, 0, {-.05f, 0, 0}});
            }
        }
        if (c == 16 || c == 17) {
            auto &d = s.bodies[0].description;
            d.shape = Shape::box;
            d.size = {1, .7f, .4f};
            d.rotation = avbd::normalize(avbd::quat{.1f, .2f, .3f, .9f});
            d.angular_velocity = {.1f, .2f, .3f};
            for (unsigned step : {0u, 2u})
                f.live.push_back({step,
                                  0,
                                  {.02f, .03f, 0},
                                  {.1f, 0, c == 16 ? .2f : 3.2f},
                                  c == 16 ? compute::LiveRigidImpulse::PointSpace::local
                                          : compute::LiveRigidImpulse::PointSpace::world});
        }
        if (c == 19)
            for (unsigned i = 0; i < (op == 1 ? 35u : 33u); ++i)
                f.live.push_back({0, 0, {.0002f, -.0001f, 0}, {.1f, 0, .2f}});
        if (c == 20 || c == 21) {
            f.live.push_back({2, 0, {1000, 0, 0}});
            if (c == 21)
                for (unsigned i = 0; i < 128; ++i) {
                    // Distinct payloads make reordering, duplication and partial
                    // overwrite by the overflowing batch observable bit for bit.
                    f.live.push_back(
                        {2, 0, {float(i) * .0001f, -.0002f, .0003f}, {.01f, float(i) * .001f, -.02f}});
                    f.live.push_back(
                        {3, 0, {-.0004f, .0005f, float(i) * .0001f}, {-.03f, .04f, float(i) * .002f}});
                }
            if (f.steps > 2) {
                f.accepted = 2;
                f.error = c == 20 ? 8192 : 8193;
                f.queued = c == 20 ? 1 : 129;
                f.queue_error = c == 20 ? 0 : 1;
            }
        }
        if (c == 22) {
            body({5, 0, 3}, Shape::box, Motion::fixed);
            body({10, 0, 3}, Shape::sphere, Motion::kinematic);
        }
        return f;
    }
    if (c == 0)
        return f;
    if (c == 11 || c == 14 || c == 24) {
        s = scenes::rigid_collision_board();
        if (c == 14)
            s.impulses.clear();
        if (c == 24)
            for (unsigned step = 60; step < 1200; step += 120)
                f.live.push_back({step, 3, {(step / 120) % 2 ? -.8f : .8f, 0, 0}});
        f.capacity = {128, 256, 4, 64};
        f.steps = op == 0 ? 1 : op == 1 ? 120 : 1200;
        f.accepted = f.steps;
        f.reference = false;
        return f;
    }
    if (c == 12) {
        f.capacity = {512, 512, 4, 64};
        // Operation 2 is the long trajectory variant and deliberately crosses
        // the 256-body partition boundary to exercise contact tiling.
        const unsigned body_count = op == 2 ? 257u : 130u;
        for (unsigned i = 0; i < body_count; ++i) {
            body({float(i) * 2, 0, 3});
            s.impulses.push_back({i, 0, {0, .1f, 0}, {float(i) * 2, 0, 3}});
            s.impulses.push_back({i, 2, {0, -.05f, 0}, {float(i) * 2, 0, 3}});
        }
        return f;
    }
    if (c == 4) {
        for (unsigned i = 0; i < 6; ++i)
            body({float(i) * .05f, 0, 3});
        f.capacity.pairs = 1;
        f.error = 64;
        f.accepted = 0;
        return f;
    }
    if (c == 5 || c == 8) {
        body({0, 0, -.5f}, Shape::box, Motion::fixed, {6, 6, 1});
        body({-1, 0, .49f});
        s.world.gravity_z = -1;
        if (c == 5) {
            body({1, 0, .49f});
            f.capacity.contacts = 1;
            f.error = 512;
            f.accepted = 0;
        } else
            f.reference = false;
        return f;
    }
    body({0, 0, 3});
    if (c == 1)
        s.world.gravity_z = -1;
    if (c == 2 || c == 3 || c == 13) {
        s.impulses.push_back({0, 0, {1, 0, 0}, {0, 0, 3}});
        s.impulses.push_back({0, 2, {c == 3 ? 1000.f : -.5f, 0, 0}, {0, 0, 3}});
        if (c == 3 && f.steps > 2) {
            f.error = 8192;
            f.accepted = 2;
        }
        if (c == 13)
            s.world.damping = .4f;
    }
    if (c == 6 || c == 7) {
        body({.2f, 0, 3});
        if (c == 6)
            s.constraints.push_back(SceneJoint{0, 1, {.1f, 0, 0}, {-.1f, 0, 0}, INFINITY, 0});
        else
            for (auto &b : s.bodies)
                b.description.filter.mask = 0;
    }
    if (c == 9) {
        auto &b = s.bodies[0].description;
        b.shape = Shape::box;
        b.size = {1, .7f, .4f};
        b.angular_velocity = {.1f, .2f, .3f};
        s.impulses.push_back({0, 0, {.02f, .03f, 0}, {.1f, 0, 3.2f}});
    }
    if (c == 10) {
        auto &b = s.bodies[0].description;
        b.motion = Motion::kinematic;
        b.velocity = {.1f, 0, 0};
        b.angular_velocity = {0, .1f, 0};
    }
    return f;
}
inline unsigned rigid_world_command_packets(const RigidWorldCase &f) {
    unsigned packets = 0;
    for (unsigned step = 0; step < f.steps; ++step) {
        unsigned count = 0;
        for (const auto &c : f.live)
            count += c.step == step;
        for(const auto &release:f.releases)count+=release.first==step;
        packets += (count + 31) / 32;
    }
    return packets;
}
inline unsigned rigid_world_command_payload_bytes(unsigned count) {
    const unsigned tail = count % 32;
    return count / 32 * 1552 + (tail ? 16 + 48 * tail : 0);
}
inline unsigned rigid_world_command_queue_bytes(unsigned count) {
    const unsigned tail = count % 32;
    unsigned bytes = count / 32 * 1792;
    switch (tail) {
    case 0: return bytes;
    case 1: case 4: return bytes + 256;
    case 8: return bytes + 512;
    case 16: return bytes + 1024;
    default: return bytes + 256 + 48 * tail; // Aligned header plus exact staged records.
    }
}
inline unsigned rigid_world_command_upload_bytes(const RigidWorldCase &f, bool aligned) {
    unsigned bytes = 0;
    for (unsigned step = 0; step < f.steps; ++step) {
        unsigned count = 0;
        for (const auto &c : f.live)
            count += c.step == step;
        for (const auto &release : f.releases)
            count += release.first == step;
        bytes += aligned ? rigid_world_command_queue_bytes(count)
                         : rigid_world_command_payload_bytes(count);
    }
    return bytes;
}
inline unsigned rigid_world_pointer_packets(const RigidWorldCase &f) {
    unsigned packets = 0;
    for (unsigned step = 0; step < f.steps; ++step)
        packets +=
            std::any_of(f.pointer.begin(), f.pointer.end(), [&](const auto &c) { return c.step == step; });
    return packets;
}
struct RigidWorldReference {
    std::vector<Record> pose, velocity, nodes, node_velocity, previous_nodes, material;
    std::array<std::vector<Record>, 4> grain;
    Record pointer{};
    std::array<double,3> basket_mean{};
    float basket_upward_speed=0;
    double sieve_mean=0;
};
inline RigidWorldReference rigid_world_reference(const RigidWorldCase &f) {
    auto instance = physics::instantiate_scene(f.scene);
    // GPU pool slots deliberately cold-start each interval; compare the same CPU policy.
    instance.world->set_surface_warmstarting(false);
    physics::WorldPointer pointer;
    unsigned pointer_sequence = 0;
    unsigned n = f.scene.bodies.size() + 1;
    RigidWorldReference out;
    const auto nodes = [&](bool previous) {
        if (previous)
            out.previous_nodes.clear();
        else {
            out.nodes.clear();
            out.node_velocity.clear();
        }
        for (auto id : instance.deformables)
            for (const auto &node : instance.world->deformable(id).nodes()) {
                const auto p = pack({node.position.x, node.position.y, node.position.z, node.inverse_mass});
                if (previous)
                    out.previous_nodes.push_back(p);
                else {
                    out.nodes.push_back(p);
                    out.node_velocity.push_back(pack({node.velocity.x, node.velocity.y, node.velocity.z, 0}));
                }
            }
    };
    const auto grains = [&](bool previous) {
        if (previous)
            out.grain[3].clear();
        else
            for (unsigned i = 0; i < 3; ++i)
                out.grain[i].clear();
        for (auto id : instance.grains) {
            auto g = instance.world->state(id);
            auto sphere = pack({g.position.x, g.position.y, g.position.z, g.radius});
            if (previous)
                out.grain[3].push_back(sphere);
            else {
                out.grain[0].push_back(sphere);
                out.grain[1].push_back(pack({g.velocity.x, g.velocity.y, g.velocity.z, g.mass}));
                out.grain[1].push_back(
                    pack({g.angular_velocity.x, g.angular_velocity.y, g.angular_velocity.z, g.inertia}));
                out.grain[2].push_back(pack({g.rotation.x, g.rotation.y, g.rotation.z, g.rotation.w}));
            }
        }
    };
    float sieve_min=1e10f, pile_settle_speed=0;
    grains(true);
    nodes(true);
    if (f.reference || f.stability || f.pile || f.elastic_sieve || !f.pointer.empty())
        for (unsigned i = 0; i < f.accepted; ++i) {
            for (const auto &command : f.live)
                if (command.step == i) {
                    auto id = instance.bodies[command.body];
                    auto state = instance.world->state(id);
                    auto point = command.space == physics::compute::LiveRigidImpulse::PointSpace::local
                                     ? avbd::transform(state.position, state.rotation, command.point)
                                     : command.point;
                    if(command.angular){auto &b=instance.world->reference_body(id);const auto t=avbd::rotate(avbd::conjugate(b.positionAng),command.impulse);b.velocityAng+=avbd::rotate(b.positionAng,{t.x/b.moment.x,t.y/b.moment.y,t.z/b.moment.z});}
                    else instance.world->enqueue({id, command.impulse, point, i});
                }
            for(const auto &[step,index]:f.releases)if(step==i)instance.world->remove_constraint(instance.constraints[index]);
            for (const auto &c : f.pointer)
                if (c.step == i) {
                    ++pointer_sequence;
                    if (c.action == 1)
                        pointer.begin(*instance.world, c.ray, f.capacity.pointer_settings);
                    else if (c.action == 2)
                        pointer.move(c.ray);
                    else
                        pointer.release();
                }
            pointer.advance(float(f.scene.world.timestep));
            nodes(true);
            grains(true);
            instance.world->step();
            if(f.elastic_sieve){
                const auto &ns=instance.world->deformable(instance.deformables[0]).nodes();
                double rim=0;for(unsigned j:{14u,15u,20u,21u})rim+=ns[j].position.z/4.;
                for(const auto &n:ns)
                    if(!std::isfinite(avbd::length(n.position))||n.position.z<=.3f||n.position.z>=.6f||!(avbd::length(n.velocity)<5))
                        throw std::runtime_error("CPU elastic sieve node envelope");
                for(const auto &e:f.scene.deformables[0].description.edges)
                    if(!(avbd::length(ns[e[0]].position-ns[e[1]].position)<1.15f*avbd::length(ns[e[0]].initial-ns[e[1]].initial)))
                        throw std::runtime_error("CPU elastic sieve edge stretch");
                for(const auto e:std::array<std::array<unsigned,2>,4>{{{14,15},{20,21},{14,20},{15,21}}}){
                    const float opening=avbd::length(ns[e[0]].position-ns[e[1]].position);
                    if(!(opening>.12f&&opening<.20f))throw std::runtime_error("CPU elastic sieve opening");}
                if(i>=f.steps-std::min(f.steps,2000u))out.sieve_mean+=rim/std::min(f.steps,2000u);
                if(!instance.grains.empty()){
                    const auto g=instance.world->state(instance.grains[0]);
                    if(!std::isfinite(avbd::length(g.position))||g.position.z<=0||g.position.z>=1||std::abs(g.position.x)>=.3f||std::abs(g.position.y)>=.3f||!(avbd::length(g.velocity)<5))
                        throw std::runtime_error("CPU elastic sieve grain envelope");
                    if(g.radius>.08f&&g.position.z<=rim+.025)throw std::runtime_error("CPU elastic sieve lost large grain");
                    out.basket_upward_speed=std::max(out.basket_upward_speed,g.velocity.z);
                }
            }
            if(f.basket){
                if(i>=f.steps-f.basket_window){
                    out.basket_mean[0]+=instance.world->deformable(instance.deformables[0]).nodes()[4].position.z;
                    for(unsigned b=1;b<=2;++b)out.basket_mean[b]+=instance.world->state(instance.bodies[b]).position.z;
                }
                for(auto id:instance.grains){const auto g=instance.world->state(id);
                    if(g.position.z<=1||std::abs(g.position.x)>=1.2f||std::abs(g.position.y)>=1)
                        throw std::runtime_error("CPU basket lost a grain");
                    out.basket_upward_speed=std::max(out.basket_upward_speed,g.velocity.z);}
            }
            if(f.pile){
                std::vector<physics::GrainState> state;
                for(auto id:instance.grains)state.push_back(instance.world->state(id));
                for(unsigned a=0;a<state.size();++a){const auto &g=state[a];
                    const float speed=std::max(avbd::length(g.velocity),g.radius*avbd::length(g.angular_velocity));
                    if(!std::isfinite(avbd::length(g.position))||!std::isfinite(speed)||
                       std::abs(g.position.x)+g.radius>.42f||std::abs(g.position.y)+g.radius>.42f||
                       g.position.z<.8f*g.radius||g.position.z>1.2f||speed>5)
                        throw std::runtime_error("CPU pile stability envelope: step="+std::to_string(i)+" grain="+std::to_string(a)+" p="+std::to_string(g.position.x)+","+std::to_string(g.position.y)+","+std::to_string(g.position.z)+" radius="+std::to_string(g.radius)+" speed="+std::to_string(speed));
                    if(f.steps>=6000&&i>=f.steps-1000)pile_settle_speed=std::max(pile_settle_speed,speed);
                    for(unsigned b=a+1;b<state.size();++b){const auto &h=state[b];
                        if((g.radius+h.radius-avbd::length(g.position-h.position))/std::min(g.radius,h.radius)>.2f)
                            throw std::runtime_error("CPU pile overlap envelope");}
                }
            }
            if(f.sieve){
                const auto small=instance.world->state(instance.grains[0]),large=instance.world->state(instance.grains[1]);
                sieve_min=std::min(sieve_min,small.position.z);
                for(const auto &g:{small,large})
                    if(!std::isfinite(avbd::length(g.position))||!std::isfinite(avbd::length(g.velocity))||g.position.z<0||g.position.z>1.5f||std::abs(g.position.x)>1.25f||std::abs(g.position.y)>1.25f||avbd::length(g.velocity)>5)
                        throw std::runtime_error("CPU sieve stability envelope");
                if(large.position.z<=.52f)throw std::runtime_error("CPU sieve leaked oversized grain");
            }
            if (f.stability) {
                const auto bounded = [](avbd::float3 p, avbd::float3 v, float xy, float low, float high) {
                    if (!std::isfinite(avbd::length(p)) || !std::isfinite(avbd::length(v)) ||
                        std::abs(p.x) > xy || std::abs(p.y) > xy || p.z < low || p.z > high ||
                        avbd::length(v) > 10)
                        throw std::runtime_error("CPU tray stability envelope");
                };
                for (unsigned b : {1u, 2u}) {
                    const auto state = instance.world->state(instance.bodies[b]);
                    bounded(state.position, state.velocity, 1.5f, 1.0f, 2.5f);
                    if (avbd::length(state.angular_velocity) > 10)
                        throw std::runtime_error("CPU tray spin");
                }
                for (auto id : instance.grains) {
                    const auto g = instance.world->state(id);
                    bounded(g.position, g.velocity, 1.5f, .8f, 2.5f);
                }
                const auto &mesh = instance.world->deformable(instance.deformables[0]);
                for (const auto &node : mesh.nodes())
                    bounded(node.position, node.velocity, 1.5f, .8f, 2.5f);
                const auto &description = f.scene.deformables[0].description;
                for (const auto &edge : description.edges) {
                    const auto a = edge[0], b = edge[1];
                    const float ratio =
                        avbd::length(mesh.nodes()[a].position - mesh.nodes()[b].position) /
                        avbd::length(description.nodes[a].position - description.nodes[b].position);
                    if (!std::isfinite(ratio) || ratio < .25f || ratio > 2.5f)
                        throw std::runtime_error("CPU tray edge distortion");
                }
            }
        }
    if(f.pile&&f.steps>=6000){
        float top=0;unsigned contacts=0;
        for(unsigned i=0;i<instance.grains.size();++i){const auto a=instance.world->state(instance.grains[i]);
            top=std::max(top,a.position.z);
            for(unsigned j=i+1;j<instance.grains.size();++j){const auto b=instance.world->state(instance.grains[j]);
                contacts+=avbd::length(a.position-b.position)<a.radius+b.radius;}}
        if(pile_settle_speed>=.15f||top<=.25f||top>=.7f||contacts<13)
            throw std::runtime_error("CPU pile did not settle: speed="+std::to_string(pile_settle_speed)+" top="+std::to_string(top)+" contacts="+std::to_string(contacts));
    }
    if(f.elastic_sieve&&f.steps>=8000&&!instance.grains.empty()){
        const auto g=instance.world->state(instance.grains[0]);
        if(g.radius<.08f&&g.position.z>=.2f)throw std::runtime_error("CPU elastic sieve small grain did not pass");
        if(g.radius>.08f&&out.basket_upward_speed<=.01f)throw std::runtime_error("CPU elastic sieve missing upward reaction");
    }
    if(f.basket){
        for(auto &mean:out.basket_mean)mean/=f.basket_window;
        if(f.steps>=24000&&!instance.grains.empty()&&out.basket_upward_speed<=.01f)
            throw std::runtime_error("CPU basket did not push grains upward");
    }
    if(f.moving_sieve){
        const float travel=float(f.scene.world.timestep)*f.steps*.02f;
        for(unsigned i=0;i<18;++i){const auto state=instance.world->state(instance.bodies[i]);
            const auto expected=f.scene.bodies[i].description.position+avbd::float3{travel,0,0};
            if(avbd::length(state.position-expected)>.0005f)
                throw std::runtime_error("CPU sieve bars did not translate together");}
        if(f.steps>=3000){const auto large=instance.world->state(instance.grains[1]);
            if(large.position.x<=.5f+.25f*travel)
                throw std::runtime_error("CPU moving sieve did not entrain retained grain: steps="+std::to_string(f.steps)+" travel="+std::to_string(travel)+" x="+std::to_string(large.position.x)+" vx="+std::to_string(large.velocity.x));}
    }
    if(f.sieve){
        if(sieve_min>=.52f)throw std::runtime_error("CPU small grain did not pass sieve");
        if(f.steps>=3000){const auto a=instance.world->state(instance.grains[0]),b=instance.world->state(instance.grains[1]);
            if(a.position.z>=.2f||avbd::length(a.velocity)>=.15f||avbd::length(b.velocity)>=.15f)
                throw std::runtime_error("CPU sieve grains did not settle: steps="+std::to_string(f.steps)+" z="+std::to_string(a.position.z)+" speeds="+std::to_string(avbd::length(a.velocity))+","+std::to_string(avbd::length(b.velocity)));}
    }
    const auto &hit = pointer.selection();
    if (f.expected_pointer_kind >= 0 && int(hit.kind) != f.expected_pointer_kind)
        throw std::runtime_error("Pointer fixture did not exercise its intended selection");
    unsigned picked = UINT32_MAX;
    if (hit.kind == physics::PointerHit::rigid || hit.kind == physics::PointerHit::fixed_rigid)
        picked = hit.body.slot;
    if (hit.kind == physics::PointerHit::node || hit.kind == physics::PointerHit::fixed_node) {
        picked = hit.node_index;
        for (unsigned mesh = 0; mesh < hit.mesh.slot; ++mesh)
            picked += f.scene.deformables[mesh].description.nodes.size();
    }
    if (hit.kind == physics::PointerHit::surface) {
        picked = hit.face_index;
        for (unsigned mesh = 0; mesh < hit.mesh.slot; ++mesh)
            picked += f.scene.deformables[mesh].description.surface.size();
    }
    if (hit.kind == physics::PointerHit::grain)
        picked = hit.grain_id.slot;
    if(hit.kind==physics::PointerHit::material)picked=hit.node_index;
    out.pointer = {unsigned(hit.kind), picked, 0, pointer_sequence};
    pointer.release();
    nodes(false);
    grains(false);
    out.pose.resize(2 * n);
    out.velocity.resize(3 * n);
    out.pose[2 * n - 1] = pack({0, 0, 0, 1});
    for (unsigned i = 0; i < instance.bodies.size(); ++i) {
        const auto &b = instance.world->reference_body(instance.bodies[i]);
        const auto &d = f.scene.bodies[i].description;
        out.pose[i] = pack({b.positionLin.x, b.positionLin.y, b.positionLin.z, 0});
        out.pose[n + i] = pack({b.positionAng.x, b.positionAng.y, b.positionAng.z, b.positionAng.w});
        const avbd::float3 values[] = {b.velocityLin, b.velocityAng, b.prevVelocityLin};
        for (unsigned k = 0; k < 3; ++k)
            out.velocity[k * n + i] = pack({values[k].x, values[k].y, values[k].z, 0});
        out.velocity[i].w = d.motion == physics::Motion::dynamic     ? 1
                            : d.motion == physics::Motion::kinematic ? 2
                                                                     : 0;
    }
    if(!instance.mpm.empty()){const auto &domain=instance.world->mpm(instance.mpm[0]);out.material=physics::compute::pack_mpm(domain.description(),domain.points()).points;}
    return out;
}
} // namespace fidgets::tests
