#include "physics_engine/coupling/triangle_kinematics.hpp"
#include "physics_engine/scene.hpp"
#include "physics_engine/solvers/rotation.hpp"
#include "physics_engine/world.hpp"
#include "scenes/rigid_recipes.hpp"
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
void near(float3 a, float3 b, float tolerance, const char *why) {
    const float error = fidgets::avbd::length(a - b);
    if (!std::isfinite(error) || error > tolerance) {
        std::cerr << why << ": " << a.x << "," << a.y << "," << a.z << " vs " << b.x << "," << b.y << ","
                  << b.z << "\n";
        throw std::runtime_error(why);
    }
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid granular operation accepted");
}
WorldConfig configuration(float dt = .0005f) {
    WorldConfig c;
    c.timestep = dt;
    c.gravity_z = c.damping = 0;
    c.iterations = 8;
    c.max_step_halvings = 0;
    return c;
}
struct Momentum {
    float3 linear{}, angular{};
};
Momentum momentum(const PhysicsWorld &w) {
    Momentum p;
    for (auto id : w.grains()) {
        auto s = w.state(id);
        auto linear = s.velocity * s.mass;
        p.linear += linear;
        p.angular += fidgets::avbd::cross(s.position, linear) + s.angular_velocity * s.inertia;
    }
    for (auto id : w.bodies()) {
        auto s = w.state(id);
        if (s.mass > 0) {
            auto linear = s.velocity * s.mass;
            p.linear += linear;
            p.angular += fidgets::avbd::cross(s.position, linear) +
                         inertia_multiply(s.inertia, s.rotation, s.angular_velocity);
        }
    }
    for (auto id : w.deformables())
        for (const auto &n : w.deformable(id).nodes())
            if (n.inverse_mass > 0) {
                auto linear = n.velocity / n.inverse_mass;
                p.linear += linear;
                p.angular += fidgets::avbd::cross(n.position, linear);
            }
    return p;
}
void law() {
    DemMaterial m{1000, 400, 2, 1, .6f};
    DemKinematics k{{0, 0, 1}, {.02f, 0, -.1f}, .01f, 0};
    auto r = evaluate_dem_contact(m, k, {}, .001f);
    near(r.force, {-.028f, 0, 10.2f}, 1e-6f, "Spring/damper force units");
    require(!r.sliding, "Small tangential motion should stick");
    auto second = evaluate_dem_contact(m, k, r.history, .001f);
    require(second.force.x < r.force.x, "Tangential history must accumulate");
    auto replay = evaluate_dem_contact(m, k, r.history, .001f);
    near(second.force, replay.force, 0, "Pure trial must not advance saved history");
    k.relative_velocity = {100, 0, 0};
    r = evaluate_dem_contact(m, k, {}, .001f);
    require(r.sliding, "Fast tangential contact must slide");
    near(r.force, {-6, 0, 10}, 1e-5f, "Coulomb bound");
    near(r.history.displacement, -(float3{-6, 0, 0} + float3{100, 0, 0}) / 400, 1e-7f, "Slip return mapping");
    k.relative_velocity = {0, 0, 10};
    r = evaluate_dem_contact(m, k, {{0, 0, 1}, {.001f, 0, 0}, true}, .001f);
    near(r.force, {}, 0, "Unloading dashpot must not attract");
    near(r.history.displacement, {}, 0, "Unloaded friction history clears");
    k = {{1, 0, 0}, {}, .01f, 0};
    r = evaluate_dem_contact(m, k, {{0, 0, 1}, {.001f, 0, 0}, true}, .001f);
    near(r.history.displacement, {0, 0, -.001f}, 1e-8f, "History follows changing contact normal");
    k = {{0, 0, 1}, {}, .01f, 100};
    r = evaluate_dem_contact(m, k, {{0, 0, 1}, {.001f, 0, 0}, true}, .001f);
    near(r.history.displacement, {.001f * std::cos(.1f), .001f * std::sin(.1f), 0}, 1e-8f,
         "Contact frame twist transport");
    k.overlap = -.01f;
    r = evaluate_dem_contact(m, k, {{NAN, 0, 0}, {INFINITY, 0, 0}, true}, .001f);
    require(!r.history.active, "Separated pair must retire history");
    rejects(
        [&] { evaluate_dem_contact(m, {{0, 0, -1}, {}, .01f, 0}, {{0, 0, 1}, {.001f, 0, 0}, true}, .001f); });
    rejects([&] { evaluate_dem_contact(m, {{0, 0, 1}, {NAN, 0, 0}, .01f, 0}, {}, .001f); });
    rejects([] { validate_dem_material({0, 1, 0, 0, .5f}); });
}
void exchange(unsigned kind) {
    PhysicsWorld w(configuration());
    GrainDesc a;
    a.radius = .2f;
    a.density = 50;
    a.position = {0, 0, .19f};
    a.velocity = {.2f, 0, -.1f};
    auto grain = w.create_grain(a);
    if (kind == 0) {
        auto b = a;
        b.position = {0, 0, -.19f};
        b.velocity = {-.1f, 0, .1f};
        b.density = 70;
        w.create_grain(b);
    }
    if (kind == 1) {
        BodyDesc b;
        b.size = {1, 1, .2f};
        b.position = {0, 0, -.1f};
        b.density = 10;
        w.create_body(b);
    }
    if (kind == 2) {
        DeformableDesc d;
        d.nodes = {{{-1, -1, 0}, {}, 1}, {{1, -1, 0}, {}, 2}, {{0, 1, 0}, {}, 3}};
        d.surface = {{0, 1, 2}};
        d.collision = DeformableDesc::Collision::frictional_spheres;
        w.create_deformable(d);
    }
    const auto before = momentum(w);
    for (unsigned i = 0; i < 20; ++i)
        w.step();
    const auto after = momentum(w);
    near(after.linear, before.linear, kind == 2 ? .002f : 2e-5f, "Equal and opposite linear momentum");
    near(after.angular, before.angular, kind == 2 ? .002f : 2e-5f, "Common-point angular momentum");
    require(w.granular_statistics().contacts > 0 && w.granular_statistics().retained_histories > 0,
            "Persistent DEM contact history");
    require(std::abs(w.state(grain).angular_velocity.y) > .0001f, "Tangential force must rotate a grain");
    auto groups = w.interaction_groups();
    require(groups.size() == 1 && groups[0].grains.size() == (kind == 0 ? 2u : 1u),
            "Grain interactions join the common graph");
}
void lifecycle_and_rollback() {
    auto c = configuration();
    c.granular.max_contacts = 1;
    PhysicsWorld w(c);
    GrainDesc d;
    d.radius = .2f;
    d.density = 50;
    d.position = {-.19f, 0, 0};
    auto a = w.create_grain(d);
    d.position = {.19f, 0, 0};
    auto b = w.create_grain(d);
    w.step();
    auto saved = w.state(a);
    auto history = w.granular_contacts();
    BodyDesc body;
    body.position = {5, 0, 0};
    auto rigid = w.create_body(body);
    w.enqueue({rigid, {.01f, 0, 0}, {5, 0, 0}, w.step_count()});
    d.position = {.57f, 0, 0};
    auto extra = w.create_grain(d);
    rejects([&] { w.step(); });
    require(w.step_count() == 1, "Rejected DEM step advanced clock");
    near(w.state(a).position, saved.position, 0, "Rejected DEM step changed position");
    near(w.state(a).velocity, saved.velocity, 0, "Rejected DEM step changed velocity");
    near(w.state(rigid).velocity, {}, 0, "Rejected step consumed rigid command");
    require(w.granular_contacts().size() == history.size(), "Rollback changed history count");
    near(w.granular_contacts()[0].history.displacement, history[0].history.displacement, 0,
         "Rollback changed friction history");
    w.remove_grain(extra);
    w.step();
    require(w.state(rigid).velocity.x > .009f, "Retried interval lost queued rigid impulse");
    w.set_collision_filter(a, {1, 0, 0});
    require(w.granular_contacts().empty(), "Filter edit retained excluded history");
    w.remove_grain(b);
    auto replacement = w.create_grain(d);
    require(!w.contains(b) && w.contains(replacement), "Grain generation reuse");
    w.clear();
    require(!w.contains(a) && !w.contains(replacement), "Clear retained grain handles");
    rejects([&] { w.state(a); });
    rejects([&] { w.create_grain({{}, {}, {}, {0, 0, 0, 0}}); });
}
void proposed_overlap_rollback() {
    for (unsigned kind = 0; kind < 3; ++kind) {
        auto config = configuration(.004f);
        config.max_step_halvings = 3;
        PhysicsWorld world(config);
        GrainDesc grain;
        grain.radius = .1f;
        grain.density = 1000;
        grain.position = {0, 0, .077f}; // Valid initial overlap .023 < .025.
        grain.velocity = {0, 0, -1};
        grain.material = {1, 1, 0, 0, 0};
        auto id = world.create_grain(grain);
        if (kind == 0) {
            grain.radius = .2f;
            grain.position = {0, 0, -.2f};
            grain.velocity = {};
            world.create_grain(grain);
        } else if (kind == 1) {
            BodyDesc floor;
            floor.motion = Motion::fixed;
            floor.size = {2, 2, .2f};
            floor.position = {0, 0, -.1f};
            world.create_body(floor);
        } else {
            DeformableDesc mesh;
            mesh.nodes = {{{-1, -1, 0}, {}, 0}, {{1, -1, 0}, {}, 0}, {{0, 1, 0}, {}, 0}};
            mesh.surface = {{0, 1, 2}};
            mesh.collision = DeformableDesc::Collision::frictional_spheres;
            world.create_deformable(mesh);
        }
        const auto before = world.state(id);
        bool failed = false;
        try {
            world.step();
        } catch (const StepRejected &error) {
            failed = error.reason == StepFailure::granular_stability;
        }
        require(failed && world.step_count() == 0 && world.last_step_report().attempts == 4,
                "An interval creating excessive overlap must reject before publication");
        near(world.state(id).position, before.position, 0, "Proposed overlap rollback position");
        near(world.state(id).velocity, before.velocity, 0, "Proposed overlap rollback velocity");
        require(world.granular_contacts().empty(), "Proposed overlap published contact history");
        world.set_collision_filter(id, {1, 0, 0});
        world.step();
        require(world.step_count() == 1, "World must remain usable after overlap rollback");
    }
}
void retries() {
    auto c = configuration(.01f);
    c.max_step_halvings = 8;
    PhysicsWorld w(c);
    GrainDesc d;
    d.radius = .2f;
    d.density = 50;
    d.position = {-.199f, 0, 0};
    d.material.normal_stiffness = 10000;
    w.create_grain(d);
    d.position = {.199f, 0, 0};
    w.create_grain(d);
    w.step();
    const auto report = w.last_step_report();
    require(report.accepted && report.subdivision_level > 0,
            "DEM stiffness did not request smaller common substeps");
    auto fine = c;
    fine.timestep = std::ldexp(c.timestep, -int(report.subdivision_level));
    fine.max_step_halvings = 0;
    PhysicsWorld reference(fine);
    d.position = {-.199f, 0, 0};
    reference.create_grain(d);
    d.position = {.199f, 0, 0};
    reference.create_grain(d);
    for (unsigned i = 0; i < (1u << report.subdivision_level); ++i)
        reference.step();
    near(w.state(w.grains()[0]).position, reference.state(reference.grains()[0]).position, 0,
         "Retry position differs from explicit subdivisions");
    near(w.state(w.grains()[0]).velocity, reference.state(reference.grains()[0]).velocity, 0,
         "Retry history advanced more than once");
}
void roundtrip() {
    SceneDescription scene;
    scene.world = configuration();
    scene.world.granular.max_contacts = 19;
    GrainDesc d;
    d.radius = .08f;
    d.density = 25;
    d.material = {1500, 500, 3, 2, .4f};
    d.filter = {4, 9, -3};
    scene.grains.push_back({"rainbow grain", d});
    auto text = write_scene(scene);
    auto loaded = read_scene(text);
    require(write_scene(loaded) == text, "Granular scene roundtrip");
    auto world = instantiate_scene(loaded);
    require(world.grains.size() == 1 && world.world->contains(world.grains[0]),
            "Grain handles missing from scene instance");
    require(loaded.world.granular.max_contacts == 19, "Granular capacity policy lost");
    auto invalid = text;
    auto at = invalid.find("granular 16384");
    invalid.replace(at, 14, "granular 0");
    rejects([&] { read_scene(invalid); });
}
void elastic_energy() {
    PhysicsWorld w(configuration(.0001f));
    GrainDesc d;
    d.radius = .2f;
    d.density = 50;
    d.material.normal_damping = d.material.tangent_damping = 0;
    d.position = {-.205f, 0, 0};
    d.velocity = {.2f, 0, 0};
    w.create_grain(d);
    d.position = {.205f, 0, 0};
    d.velocity = {-.2f, 0, 0};
    w.create_grain(d);
    const auto energy = [&] {
        double e = 0;
        for (auto id : w.grains()) {
            auto s = w.state(id);
            e += .5 * s.mass * fidgets::avbd::lengthSq(s.velocity) +
                 .5 * s.inertia * fidgets::avbd::lengthSq(s.angular_velocity);
        }
        return e;
    };
    const auto initial = energy();
    for (unsigned i = 0; i < 3000; ++i)
        w.step();
    const auto final = energy();
    require(std::abs(final - initial) / initial < .005,
            "Elastic DEM impact energy drift exceeds 0.5 percent");
    require(w.state(w.grains()[0]).velocity.x < 0, "Elastic grains failed to separate");
}
void load_transfer() {
    auto description = fidgets::scenes::granular_contact_tray();
    auto loaded = instantiate_scene(description);
    description.grains.clear();
    auto empty = instantiate_scene(description);
    double loaded_z[3]{}, empty_z[3]{};
    for (unsigned step = 0; step < 3000; ++step) {
        loaded.world->step();
        empty.world->step();
        if (step >= 2000) {
            loaded_z[0] += loaded.world->deformable(loaded.deformables[0]).nodes()[4].position.z;
            empty_z[0] += empty.world->deformable(empty.deformables[0]).nodes()[4].position.z;
            for (unsigned i = 1; i < 3; ++i) {
                loaded_z[i] += loaded.world->state(loaded.bodies[i]).position.z;
                empty_z[i] += empty.world->state(empty.bodies[i]).position.z;
            }
        }
    }
    for (unsigned i = 0; i < 3; ++i) {
        const double sag = (empty_z[i] - loaded_z[i]) / 1000;
        std::cout << "granular load sag " << i << ": " << sag << "\n";
        require(sag > .005, "Grain weight did not reach mesh and both rigid supports");
    }
    for (auto id : loaded.grains) {
        const auto g = loaded.world->state(id);
        require(g.position.z > 1 && std::abs(g.position.x) < 1.2 && std::abs(g.position.y) < 1,
                "Loaded basket lost a grain");
    }
}
void sieve() {
    auto c = configuration();
    c.gravity_z = -4;
    c.max_step_halvings = 4;
    PhysicsWorld w(c);
    BodyDesc bar;
    bar.motion = Motion::fixed;
    for (unsigned axis = 0; axis < 2; ++axis)
        for (int i = -4; i <= 4; ++i) {
            bar.position = {0, 0, .5f};
            bar.position[axis] = i * .2f;
            bar.size = {2, 2, .04f};
            bar.size[axis] = .04f;
            w.create_body(bar);
        }
    bar.position = {0, 0, -.1f};
    bar.size = {3, 3, .2f};
    w.create_body(bar);
    GrainDesc grain;
    grain.material = {20000, 8000, 40, 20, .6f};
    grain.radius = .045f;
    grain.position = {.1f, .1f, .9f};
    auto small = w.create_grain(grain);
    grain.radius = .11f;
    grain.position = {.5f, .5f, .9f};
    auto large = w.create_grain(grain);
    for (unsigned i = 0; i < 6000; ++i)
        w.step();
    require(w.state(small).position.z < .2f, "Small grain did not pass through sieve opening");
    require(w.state(large).position.z > .52f, "Large grain crossed a smaller sieve opening");
    require(fidgets::avbd::length(w.state(small).velocity) < .15f &&
                fidgets::avbd::length(w.state(large).velocity) < .15f,
            "Grains failed to settle");
    std::cout << "sieve heights: " << w.state(small).position.z << ", " << w.state(large).position.z << "\n";
}
void elastic_sieve(unsigned steps) {
    double mean_height[3]{};
    unsigned control = 0;
    for (float radius : {0.f, .045f, .11f}) {
        const auto scene = fidgets::scenes::elastic_granular_sieve(radius);
        auto instance = instantiate_scene(scene);
        float upward_speed = 0;
        for (unsigned step = 0; step < steps; ++step) {
            instance.world->step();
            const auto &nodes = instance.world->deformable(instance.deformables[0]).nodes();
            double height = 0;
            for (unsigned i : {14u, 15u, 20u, 21u})
                height += nodes[i].position.z / 4.;
            for (const auto &node : nodes)
                require(std::isfinite(fidgets::avbd::length(node.position)) && node.position.z > .3f &&
                            node.position.z < .6f && fidgets::avbd::length(node.velocity) < 5,
                        "Elastic sieve mesh exceeded stability envelope");
            for (const auto edge : std::array<std::array<unsigned, 2>, 4>{{
                     {14, 15}, {20, 21}, {14, 20}, {15, 21}}}) {
                const float opening = fidgets::avbd::length(
                    nodes[edge[0]].position - nodes[edge[1]].position);
                require(opening > .12f && opening < .20f,
                        "Elastic sieve opening left its grain-size separation range");
            }
            for (const auto &edge : scene.deformables[0].description.edges) {
                const float rest = fidgets::avbd::length(nodes[edge[0]].initial - nodes[edge[1]].initial);
                require(fidgets::avbd::length(nodes[edge[0]].position - nodes[edge[1]].position) < 1.15f * rest,
                        "Elastic sieve edge overstretched");
            }
            if (step >= steps - 2000)
                mean_height[control] += height / 2000.;
            if (radius > 0) {
                const auto grain = instance.world->state(instance.grains[0]);
                upward_speed = std::max(upward_speed, grain.velocity.z);
                require(std::isfinite(grain.position.z) && grain.position.z > 0 &&
                            grain.position.z < 1 && std::abs(grain.position.x) < .3f &&
                            std::abs(grain.position.y) < .3f &&
                            fidgets::avbd::length(grain.velocity) < 5,
                        "Elastic sieve grain exceeded stability envelope");
                if (radius > .08f)
                    require(grain.position.z > height + .025,
                            "Oversized grain crossed the deforming sieve");
            }
        }
        require(instance.world->step_count() == steps, "Elastic sieve stopped advancing");
        if (radius > 0) {
            const auto grain = instance.world->state(instance.grains[0]);
            std::cout << "elastic sieve steps=" << steps << " radius=" << radius << " grain-z=" << grain.position.z
                      << " mean-rim=" << mean_height[control] << " upward=" << upward_speed << "\n";
            if (radius < .08f)
                require(grain.position.z < .2f, "Small grain did not pass the elastic opening");
            else
                require(upward_speed > .01f, "Elastic sieve did not push retained grain upward");
        }
        ++control;
    }
    const auto sag = mean_height[0] - mean_height[2];
    std::cout << "elastic sieve steps=" << steps << " load sag=" << sag << "\n";
    require(sag > .002, "Retained grain did not deform the sieve relative to empty control");
}
} // namespace
void triangle_spin() {
    const std::array<float3, 3> p{{{-.7f, .2f, .1f}, {1.2f, -.3f, .4f}, {.1f, .8f, -.2f}}};
    std::array<float3, 3> v;
    const float3 omega{.3f, -.7f, 1.2f}, translation{2, -1, .4f};
    for (unsigned i = 0; i < 3; i++)
        v[i] = translation + fidgets::avbd::cross(omega, p[i]);
    near(triangle_angular_velocity(p, v), omega, 1e-6f, "Rigid triangle spin recovery");
    // A non-rigid velocity field previously gave different fits when its first
    // vertex changed. Every winding/permutation must describe the same motion.
    v[0] += {.7f, -.4f, .2f};
    v[2] += {-.1f, .6f, .3f};
    const auto expected = triangle_angular_velocity(p, v);
    std::array<unsigned, 3> order{0, 1, 2};
    do {
        std::array<float3, 3> pp, vv;
        for (unsigned i = 0; i < 3; i++) {
            pp[i] = p[order[i]];
            vv[i] = v[order[i]];
        }
        near(triangle_angular_velocity(pp, vv), expected, 1e-6f,
             "Deforming face spin depends on vertex order");
        for (unsigned i = 0; i < 3; i++) {
            pp[i] = pp[i] * .001f + float3{.01f, -.02f, .03f};
            vv[i] = vv[i] * .001f + float3{.02f, .03f, -.01f};
        }
        near(triangle_angular_velocity(pp, vv), expected, 1e-5f,
             "Triangle spin scale/translation invariance");
    } while (std::next_permutation(order.begin(), order.end()));
    near(triangle_angular_velocity({float3{}, float3{1, 0, 0}, float3{2, 0, 0}}, v), {}, 0,
         "Collinear spin fallback");
    for (float width : {1e-5f, 1e-7f}) {
        std::array<float3, 3> thin{{{-1, 0, 0}, {1, 0, 0}, {1, width, 0}}};
        const float3 spin{.5f, 0, 0};
        std::array<unsigned, 3> permutation{0, 1, 2};
        do {
            std::array<float3, 3> pp, vv;
            for (unsigned i = 0; i < 3; ++i) {
                pp[i] = thin[permutation[i]];
                vv[i] = fidgets::avbd::cross(spin, pp[i]);
            }
            near(triangle_angular_velocity(pp, vv), width > 1e-6f ? spin : float3{}, 1e-5f,
                 "Thin triangle conditioning must preserve resolved spin or return zero");
        } while (std::next_permutation(permutation.begin(), permutation.end()));
    }
}
void remote_boundary_travel() {
    for(unsigned mode=0;mode<4;++mode){
        auto c=configuration(.001f);c.gravity_z=0;c.damping=0;c.max_step_halvings=0;
        PhysicsWorld world(c);GrainDesc grain;grain.radius=.08f;grain.position={0,0,1};world.create_grain(grain);
        BodyDesc body;body.size={.1f,.1f,.1f};body.position={mode==0?-10.f:mode==3?-1.f:-.2f,0,1};body.velocity={mode==3?0.f:mode==2?400.f:100.f,0,0};
        const auto id=world.create_body(body);bool rejected=false;
        if(mode==3)world.create_joint({{},id,{1,0,1},{},1e9f,0});
        try{world.step();}catch(const StepRejected &e){rejected=true;require(e.reason==StepFailure::granular_stability,"Travel failure classification");}
        std::cerr<<"boundary travel mode="<<mode<<" rejected="<<rejected<<"\n";
        require(rejected==(mode!=0),"Travel guard requires swept grain reachability");
        require(world.step_count()==(mode==0?1u:0u),"Travel guard accepted clock");
        if(rejected)near(world.state(id).position,body.position,0,"Rejected boundary preserves position");
    }
}
int main(int argc, char **argv) {
    remote_boundary_travel();
    if (argc == 2 && std::string(argv[1]) == "--elastic-sieve") {
        elastic_sieve(8000);
        elastic_sieve(16000);
        return 0;
    }
    triangle_spin();
    law();
    roundtrip();
    elastic_energy();
    load_transfer();
    for (unsigned kind = 0; kind < 3; ++kind) {
        std::cerr << "exchange " << kind << "\n";
        exchange(kind);
    }
    std::cerr << "rollback\n";
    lifecycle_and_rollback();
    std::cerr << "retries\n";
    retries();
    proposed_overlap_rollback();
    std::cerr << "sieve\n";
    sieve();
    elastic_sieve(8000);
    elastic_sieve(16000);
    std::cout
        << "Granular laws, two-way momentum, histories, lifecycle, rollback, retries and sieve passed\n";
}
