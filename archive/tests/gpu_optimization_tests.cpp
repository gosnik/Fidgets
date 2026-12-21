#define SOKOL_IMPL
#include "sokol_app.h"
#include "sokol_gfx.h"
#include "sokol_glue.h"
#include "sokol_log.h"
#undef SOKOL_IMPL
#undef SOKOL_GFX_IMPL
#include "physics_engine/compute/rigid_activity.hpp"
#include "physics_engine/compute/rigid_world.hpp"
#include "physics_engine/compute/state_checkpoint.hpp"
#include "physics_engine/diagnostics/gpu_trace.hpp"
#include "rigid_benchmark_fixture.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "rigid_gpu_optimization_fixture.hpp"
#include "broadphase_refit_fixture.hpp"
using namespace fidgets::physics;
using namespace fidgets::physics::compute;
namespace {
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
unsigned bits(float x) { unsigned u; std::memcpy(&u,&x,4); return u; }
Record fp(float x,float y,float z,float w) { return {bits(x),bits(y),bits(z),bits(w)}; }
std::vector<Record> readback(const Storage &s) {
    std::vector<Record> r(s.count()); auto b=sg_gl_query_buffer_info(s.buffer());
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glBindBuffer(GL_COPY_READ_BUFFER,b.buf[b.active_slot]);
    glGetBufferSubData(GL_COPY_READ_BUFFER,0,r.size()*sizeof(Record),r.data());
    glBindBuffer(GL_COPY_READ_BUFFER,0); require(glGetError()==GL_NO_ERROR,"test readback GL error"); return r;
}
void edit(const Storage &s,const std::vector<Record> &r) {
    require(r.size()==s.count(),"test edit size"); auto b=sg_gl_query_buffer_info(s.buffer());
    glBindBuffer(GL_COPY_WRITE_BUFFER,b.buf[b.active_slot]);
    glBufferSubData(GL_COPY_WRITE_BUFFER,0,r.size()*sizeof(Record),r.data());
    glBindBuffer(GL_COPY_WRITE_BUFFER,0); require(glGetError()==GL_NO_ERROR,"test edit GL error");
}
void activity_tests() {
    constexpr unsigned n=4;
    std::vector<Record> p(n,fp(1,1,1,1)),v(3*n),j(1),c(11),cmd(769);
    p[3]={}; for(unsigned i=0;i<3;++i)v[i].w=1;
    j[0]={0,1,1,1};
    Record meta{n,0,0,0},cm{n,0,0,0},dt=fp(.1f,0,0,0);
    Storage props,velocity,joints,contacts,contact_meta,metadata,live,settings;
    require(props.setup(n,"activity-test-properties",p.data())&&velocity.setup(3*n,"activity-test-velocity",v.data())&&
            joints.setup(1,"activity-test-joints",j.data())&&contacts.setup(11,"activity-test-contacts",c.data())&&
            contact_meta.setup(1,"activity-test-cm",&cm)&&metadata.setup(1,"activity-test-meta",&meta)&&
            live.setup(cmd.size(),"activity-test-live",cmd.data())&&settings.setup(1,"activity-test-settings",&dt),"activity fixture setup");
    fidgets::physics::compute::RigidActivity a;require(a.setup(n,{true,true,false,.01f,.01f,.4f}),"activity setup");
    const auto tick=[&]{a.prepare(props,velocity,joints,contacts,contact_meta,metadata,live);a.finish(velocity,metadata,settings);};
    fidgets::physics::GpuTrace trace;trace.install();trace.begin();
    for(int k=0;k<6;++k)tick();
    const auto audit=trace.sample(); trace.uninstall();
    require(audit.allocations==0&&audit.buffer_upload_bytes==0&&audit.state_upload_bytes==0&&
            audit.compute_uniform_bytes==0,"resident activity allocated or uploaded");
    auto state=readback(a.state());require(state[3].x==3&&state[3].y==0&&state[3].z==3&&state[3].w==2,"islands did not sleep independently");
    tick(); state=readback(a.state());require(state[0].x==0&&state[0].w==0,"empty GPU indirect domain not produced");
    bool bad_settings=false;
    try { a.prepare(props,velocity,joints,contacts,contact_meta,metadata,live,&settings); }
    catch(const std::invalid_argument &) { bad_settings=true; }
    require(bad_settings,"one-record field settings were accepted");
    const auto before=readback(a.state());auto before_v=readback(velocity);
    StateCheckpoint cp;require(cp.setup({&a.state(),&velocity}),"activity checkpoint setup");cp.save();
    cmd[0].x=1;cmd[1]={0,0,0,0};cmd[2]=fp(1e-6f,0,0,0);edit(live,cmd);
    tick();state=readback(a.state());require(state[0].w==2&&state[3].y==2,"tiny input did not wake entire joint island");
    Record reject{0,0,1,0};Storage rejection;require(rejection.setup(1,"activity-test-reject",&reject),"rejection setup");
    cp.restore_if_failed(rejection);
    auto restored=readback(a.state()),restored_v=readback(velocity);
    require(std::memcmp(before.data(),restored.data(),before.size()*sizeof(Record))==0&&
            std::memcmp(before_v.data(),restored_v.data(),before_v.size()*sizeof(Record))==0,"activity rollback was not exact");
    tick(); cmd[0].x=0;edit(live,cmd);
    c[1]={0,2,1,1};cm.y=1;edit(contacts,c);edit(contact_meta,{cm});tick();
    state=readback(a.state());require(state[0].w==3&&state[3].y==3,"new contact did not propagate island wake");
    cm.y=0;edit(contact_meta,{cm});for(int k=0;k<8;++k)tick();
    c[1]={3,2,1,1};cm.y=1;edit(contacts,c);edit(contact_meta,{cm});tick();
    state=readback(a.state());require(state[3].y==0&&state[3].w==2,"fixed support merged or woke independent islands");
    auto original=readback(props),modes=readback(velocity);
    require(std::memcmp(p.data(),original.data(),p.size()*sizeof(Record))==0,"authoritative properties changed");
    for(unsigned i=0;i<3;++i)require(modes[i].w==1,"authoritative dynamic mode was not restored");
    // Permanent force-awake must survive both the ordinary path and field-policy
    // updates; pointer-held uses a separate transient state bit.
    Record fields[2]{};Storage force_fields;
    require(force_fields.setup(2,"activity-test-force-fields",fields),"force-awake field setup");
    fidgets::physics::compute::RigidActivity forced;
    require(forced.setup(n,{true,true,true,.01f,.01f,.4f}),"force-awake activity setup");
    for(int k=0;k<6;++k){forced.prepare(props,velocity,joints,contacts,contact_meta,metadata,live);forced.finish(velocity,metadata,settings);}
    for(int k=0;k<6;++k){forced.prepare(props,velocity,joints,contacts,contact_meta,metadata,live,&force_fields);forced.finish(velocity,metadata,settings);}
    require(readback(forced.state())[3].z==0,"permanent force-awake allowed quiet bodies to sleep");
    // An optimization must not turn invalid dynamic properties into valid fixed bodies.
    p[0].x=0;edit(props,p);a.prepare(props,velocity,joints,contacts,contact_meta,metadata,live);
    require(readback(metadata)[0].z&invalid_rigid_state,"sleep mask hid invalid dynamic properties");
    std::puts("GPU island sleep, tiny-input/contact wake, zero-count indirect, residency and rollback passed");
}
void parallel_activity_tests() {
    // Interleaved, permuted chains exercise root hooking beyond ascending input.
    constexpr unsigned n=257;
    std::vector<Record> p(n,fp(1,1,1,1)),v(3*n),j(n-2),c(11),cmd(1);
    for(unsigned i=0;i<n;++i)v[i].w=1;
    unsigned e=0;
    for(unsigned i=1;i<129;++i)j[e++]={2*((i-1)*37%129),2*(i*37%129),1,1};
    for(unsigned i=1;i<128;++i)j[e++]={1+2*((i-1)*37%128),1+2*(i*37%128),1,1};
    Record meta{n,0,0,0},cm{n,0,0,0};Storage props,velocity,joints,contacts,contact_meta,metadata,live;
    require(props.setup(n,"parallel-activity-properties",p.data())&&velocity.setup(3*n,"parallel-activity-velocity",v.data())&&
            joints.setup(j.size(),"parallel-activity-joints",j.data())&&contacts.setup(11,"parallel-activity-contacts",c.data())&&
            contact_meta.setup(1,"parallel-activity-meta",&cm)&&metadata.setup(1,"parallel-activity-errors",&meta)&&
            live.setup(1,"parallel-activity-live",cmd.data()),"parallel activity fixture setup");
    fidgets::physics::compute::RigidActivity a;require(a.setup(n,{true,true,false,.01f,.01f,.4f}),"parallel activity setup");
    a.prepare(props,velocity,joints,contacts,contact_meta,metadata,live);
    auto state=readback(a.state());
    require(state[3].x==n&&state[3].y==n&&state[3].w==2,"parallel chains did not retain two awake islands");
    for(unsigned i=0;i<n;++i) {
        unsigned expected=(i&1u)?1u:0u;
        require(state[4+i].z==expected,"parallel chain root was not the stable minimum");
        require(state[4+n+i].x==i,"parallel active compaction was not sorted by body index");
    }
    std::puts("GPU parallel long-chain roots and sorted active stream passed");
}
void world_activity_tests() {
    SceneDescription scene;scene.world.gravity_z=0;scene.world.timestep=1.0/120;scene.world.iterations=4;
    scene.world.max_step_halvings=0;BodyDesc body;body.position={0,0,2};scene.bodies.push_back({"quiet",body});
    RigidWorldCapacity cap;cap.compact_active=true;cap.gpu_sleeping=true;cap.sleep_delay=.05f;
    RigidWorld world;require(world.setup(scene,cap),"world activity setup");
    for(int i=0;i<12;++i)world.step();
    require(readback(world.activity_state())[3].z==1&&readback(world.clock())[0].x==12,"world did not sleep or accept every interval");
    world.enqueue({world.bodies()[0],{.001f,0,0},{}});world.step();
    require(readback(world.activity_state())[3].y==1,"world live impulse did not wake");
    auto motion=readback(world.velocities());float speed;std::memcpy(&speed,&motion[0].x,4);
    require(speed>0&&motion[0].w==1,"world input lost during sleep masking");
    require(readback(world.clock())[0].z==0,"world activity sticky error");
    for(int i=0;i<120;++i)world.step();
    require(readback(world.activity_state())[3].z==1,"world failed to return to sleep");
    auto field=readback(world.integration_settings()); field[0].w=bits(-1.f); edit(world.integration_settings(),field);world.step();
    require(readback(world.activity_state())[3].y==1,"field change did not wake sleeping island");
    std::puts("GPU world sleep/input/field wake/acceptance integration passed");
}
void pointer_activity_tests() {
    SceneDescription scene;scene.world.gravity_z=0;scene.world.damping=4;scene.world.timestep=1.0/120;scene.world.iterations=4;
    scene.world.max_step_halvings=0;BodyDesc body;body.position={0,0,2};scene.bodies.push_back({"pointer-quiet",body});
    RigidWorldCapacity cap;cap.compact_active=cap.gpu_sleeping=true;cap.pointer=true;cap.sleep_delay=.05f;
    RigidWorld world;require(world.setup(scene,cap),"pointer activity setup");
    for(int i=0;i<12;++i)world.step();
    require(readback(world.activity_state())[3].z==1,"idle configured pointer prevented sleep");
    PointerRay ray{{0,0,6},{0,0,-1},20};world.begin_pointer(ray);world.step();
    require(readback(world.activity_state())[3].y==1&&readback(world.pointer_selection())[0].x!=0,
            "held pointer did not wake quiet body");
    ray.origin.x=.15f;world.move_pointer(ray);world.step();
    require(readback(world.activity_state())[3].y==1&&readback(world.clock())[0].z==0,
            "pointer move did not preserve awake accepted drag");
    world.release_pointer();
    for(int i=0;i<720;++i)world.step();
    require(readback(world.activity_state())[3].z==1,"released pointer prevented later sleep");
    std::puts("GPU pointer-held wake, idle sleep and release-to-sleep passed");
}
void input_upload_traffic_tests() {
    // This is an API-traffic fixture, not a timing claim: trace hooks count the
    // exact uniform payload supplied to Sokol for a reproducible interaction.
    SceneDescription scene;
    scene.world.gravity_z = 0;
    scene.world.max_step_halvings = 0;
    BodyDesc body;
    body.position = {0, 0, 2};
    scene.bodies.push_back({"input target", body});
    SceneJoint joint;
    joint.a = -1;
    joint.b = 0;
    scene.constraints.push_back(joint);
    const auto setup = [&](RigidWorld &world, bool pointer) {
        RigidWorldCapacity caps;
        caps.pointer = pointer;
        require(world.setup(scene, caps), "input traffic world setup");
    };
    fidgets::physics::GpuTrace trace;
    trace.install();
    const auto measure = [&](const char *name, auto action, std::uint64_t bytes, std::uint64_t dispatches) {
        trace.begin();
        action();
        const auto sample = trace.sample();
        require(sample.compute_uniform_bytes + sample.buffer_upload_bytes == bytes && sample.state_upload_bytes == 0 &&
                sample.dispatches == dispatches,
                "input traffic packet size or dispatch count");
        std::printf("{\"scope\":\"rigid input upload traffic\",\"event\":\"%s\","
                    "\"uniform_bytes\":%llu,\"staging_bytes\":%llu,\"dispatches\":%llu}\n",
                    name, static_cast<unsigned long long>(sample.compute_uniform_bytes),
                    static_cast<unsigned long long>(sample.buffer_upload_bytes),
                    static_cast<unsigned long long>(sample.dispatches));
        sg_commit();
    };
    {
        RigidWorld world;
        setup(world, true);
        measure("idle", [&] { world.flush_commands(); }, 0, 0);
        PointerRay ray{{0, 0, 6}, {0, 0, -1}, 20};
        measure("pointer_begin", [&] { world.begin_pointer(ray); world.flush_commands(); }, 96, 1);
        ray.origin.x = .25f;
        measure("pointer_move", [&] { world.move_pointer(ray); world.flush_commands(); }, 96, 1);
        measure("pointer_release", [&] { world.release_pointer(); world.flush_commands(); }, 96, 1);
    }
    const auto impulses = [&](unsigned count, std::uint64_t bytes, std::uint64_t dispatches) {
        RigidWorld world;
        setup(world, false);
        measure((std::string("impulses_") + std::to_string(count)).c_str(), [&] {
            for (unsigned i = 0; i < count; ++i)
                world.enqueue({world.bodies()[0], {float(i + 1), 0, 0}, {}});
            world.flush_commands();
        }, bytes, dispatches);
    };
    impulses(1, 64, 1);
    impulses(3, 160, 1);
    impulses(8, 400, 1);
    impulses(16, 784, 1);
    impulses(31, 1504, 1);
    impulses(32, 1552, 1);
    impulses(33, 1616, 2);
    impulses(256, 12416, 8);
    {
        RigidWorld world;
        setup(world, false);
        measure("constraint_release", [&] { world.release_constraint(0); world.flush_commands(); }, 64, 1);
    }
    // Several flushes can share one graphics frame. Exercise disjoint writes,
    // staging exhaustion, command order and the GPU's all-or-nothing queue limit.
    {
        RigidWorld world;
        setup(world, false);
        unsigned total = 0;
        auto flush = [&](unsigned n) {
            for (unsigned i = 0; i < n; ++i)
                world.enqueue({world.bodies()[0], {float(++total), 0, 0}, {}});
            world.flush_commands();
        };
        for (int i = 0; i < 8; ++i) flush(31);
        flush(7); // 255 commands in both staging and the resident input queue
        const auto before = readback(world.live_commands());
        require(before[0].x == 255 && before[0].z == 0, "staged queue count");
        for (unsigned i = 0; i < 255; ++i) {
            float impulse;
            std::memcpy(&impulse, &before[2 + 3*i].x, sizeof(impulse));
            require(impulse == float(i + 1), "staging lost or reordered an input");
        }
        flush(3); // composed from singleton uniforms because the arena is full
        const auto after = readback(world.live_commands());
        require(after[0].x == 255 && after[0].z == 1 &&
                !std::memcmp(before.data()+1, after.data()+1, (before.size()-1)*sizeof(Record)),
                "overflow partially inserted a command batch");
    }
    trace.uninstall();
    std::puts("GPU input upload traffic: idle, pointer, impulse size classes, bulk and release passed");
}
void sleeping_history_tests() {
    SceneDescription scene; scene.world.gravity_z=0;scene.world.timestep=1.0/120;
    scene.world.iterations=4;scene.world.max_step_halvings=0;
    BodyDesc b;b.position={-2,0,2};scene.bodies.push_back({"left",b});
    b.position={2,0,2};scene.bodies.push_back({"right",b});
    SceneJoint joint;joint.a=0;joint.b=1;joint.anchor_a={2,0,0};joint.anchor_b={-2,0,0};
    scene.constraints.push_back(joint);
    RigidWorldCapacity cap;cap.compact_active=cap.gpu_sleeping=true;cap.sleep_delay=.05f;
    RigidWorld reference,held;require(reference.setup(scene,cap),"sleep history reference setup");
    cap.indirect_dispatch=false;require(held.setup(scene,cap),"direct active history setup");
    for(int i=0;i<12;++i){reference.step();held.step();}
    require(readback(held.activity_state())[3].z==2,"joint island failed to sleep");
    auto h=readback(held.joint_history());
    for(int i=0;i<100;++i)held.step();
    auto after=readback(held.joint_history());
    require(std::memcmp(h.data(),after.data(),h.size()*sizeof(Record))==0,"sleep changed accepted joint history");
    reference.enqueue({reference.bodies()[0],{.001f,0,0},{-2,0,2}});
    held.enqueue({held.bodies()[0],{.001f,0,0},{-2,0,2}});
    for(int i=0;i<3;++i){reference.step();held.step();}
    auto p=readback(reference.poses()),q=readback(held.poses());
    for(unsigned i=0;i<p.size();++i){float x[4],y[4];std::memcpy(x,&p[i],16);std::memcpy(y,&q[i],16);
        for(int k=0;k<4;++k)require(std::abs(x[k]-y[k])<1e-5f,"sleep duration changed wake trajectory");}
    require(readback(held.clock())[0].z==0,"direct compact world rejected interval");
    std::puts("GPU asleep history preservation and direct/indirect wake trajectory passed");
}
void sleeping_contact_history_tests() {
    for(bool indirect : {false,true}) {
        SceneDescription scene;scene.world.gravity_z=0;scene.world.timestep=1.0/120;
        scene.world.iterations=4;scene.world.max_step_halvings=0;
        BodyDesc floor;floor.motion=Motion::fixed;floor.position={0,0,-.1f};floor.size={4,4,.2f};
        scene.bodies.push_back({"floor",floor});BodyDesc box;box.position={0,0,.5f};scene.bodies.push_back({"resting",box});
        RigidWorldCapacity cap;cap.pairs=cap.contacts=4;cap.compact_active=cap.gpu_sleeping=true;
        cap.sleep_delay=.05f;cap.indirect_dispatch=indirect;RigidWorld world;
        require(world.setup(scene,cap),"sleep contact setup");for(int i=0;i<12;++i)world.step();
        require(readback(world.activity_state())[3].z==1 && readback(world.contact_metadata())[0].x>0,"contact fixture did not sleep with contact");
        auto h=readback(world.contact_history());for(int i=0;i<40;++i)world.step();auto after=readback(world.contact_history());
        for(unsigned i=0;i<readback(world.contact_metadata())[0].x;++i) {
            require(h[11*i+7].w==after[11*i+7].w &&
                std::memcmp(&h[11*i+8],&after[11*i+8],2*sizeof(Record))==0,"sleep changed contact multiplier/penalty history");
        }
        require(readback(world.clock())[0].z==0,"sleeping contact interval rejected");
    }
    std::puts("GPU sleeping contact history preserved with direct and indirect dispatch");
}
void init() {
    sg_desc d{};d.shader_pool_size=1024;d.pipeline_pool_size=1024;d.buffer_pool_size=4096;d.view_pool_size=8192;
    d.environment=sglue_environment();d.logger.func=slog_func;sg_setup(&d);
    try {
        const char *renderer=(const char*)glGetString(GL_RENDERER);require(renderer!=nullptr,"no hardware GL renderer");
        const char *only=std::getenv("FIDGETS_GPU_OPT_ONLY");
        if(!only||std::string(only)=="activity"){activity_tests();parallel_activity_tests();world_activity_tests();pointer_activity_tests();input_upload_traffic_tests();sleeping_history_tests();sleeping_contact_history_tests();}
        if(only&&std::string(only)=="input")input_upload_traffic_tests();
        if(!only||std::string(only)=="solver")fidgets::tests::run_rigid_gpu_optimization_tests();
        if (only && std::string(only) == "iteration-groups") {
            fidgets::tests::run_rigid_gpu_iteration_group_tests(
                fidgets::tests::rigid_benchmark::tower_grid(8, 0), {});
        }
        if(only&&std::string(only)=="pointer-partition")fidgets::tests::run_rigid_gpu_pointer_partition_tests();
        if(!only||std::string(only)=="broadphase")fidgets::tests::run_broadphase_refit_tests();
        std::puts("GPU optimization checks passed");
    } catch(const std::exception &e) {std::fprintf(stderr,"GPU optimization failure: %s\n",e.what());std::exit(1);}
    sapp_request_quit();
}
void cleanup(){sg_shutdown();}
}
sapp_desc sokol_main(int,char**){sapp_desc d{};d.init_cb=init;d.cleanup_cb=cleanup;d.width=64;d.height=64;
 d.window_title="Fidgets GPU optimization checks";d.logger.func=slog_func;return d;}
