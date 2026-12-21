#include "avbd_toy.hpp"
#include "gear_constraint.hpp"
#include "material_toys.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace fidgets;
void require(bool condition, const char *message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
bool finite(float3 p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }
void fault_recovery() {
    AvbdToy toy;
    auto *body = toy.solver().bodies;
    while (body && body->mass == 0)
        body = body->next;
    require(body, "Recovery fixture needs a dynamic body");
    const auto velocity = body->velocityLin;
    body->velocityLin.x = NAN;
    toy.advance(AvbdToy::timestep, false);
    require(!toy.physics_fault().empty() && toy.world().step_count() == 0,
            "Exhausted physics attempt did not pause the toy");
    const auto pending = toy.world().pending_time();
    toy.advance(1, false);
    require(toy.world().pending_time() == pending, "Faulted toy accumulated new wall-clock time");
    body->velocityLin = velocity;
    toy.retry_physics();
    toy.advance(AvbdToy::timestep, false);
    require(toy.physics_fault().empty() && toy.world().step_count() == 2,
            "Explicit retry did not resume the retained simulation backlog");
    body->velocityLin.x = NAN;
    toy.advance(AvbdToy::timestep, false);
    toy.reset();
    require(toy.physics_fault().empty() && toy.world().pending_time() == 0,
            "Rebuild retained a fault or failed-step backlog");
}
void folding_shape_hinges() {
    AvbdToy toy;
    toy.set_scene(AvbdToy::Scene::folding_shapes);
    std::vector<avbd::Rigid *> panels;
    for (const auto &visual : toy.visuals())
        if (visual.body->size.x == .8f && visual.body->size.y == .85f)
            panels.push_back(visual.body);
    require(panels.size() == 6, "Folding strip must contain six panels");
    for (auto *panel : panels)
        require(panel->mass > 0, "Folding panel is static instead of hinged");
    auto *first = panels.front();
    const auto initial_position = first->positionLin;
    const auto initial_axis = avbd::rotate(first->positionAng, {1, 0, 0});
    const float3 direction{0, 1, 0};
    float3 ray_origin = initial_position + float3{0, -3, 0};
    require(toy.begin_grab(ray_origin, direction), "First folding panel cannot be grabbed");
    require(toy.solver().forces->bodyB == first, "Drag did not select the first folding panel");
    for (int step = 0; step < 1200; ++step) {
        if (step < 120) {
            auto target = ray_origin + float3{.15f, 0, .5f} * (float(step + 1) / 120);
            toy.move_grab(target, direction);
        }
        if (step == 120) {
            require(avbd::length(first->positionLin - initial_position) > .1f &&
                        avbd::length(avbd::rotate(first->positionAng, {1, 0, 0}) - initial_axis) > .2f,
                    "First folding panel did not rotate when dragged");
            toy.release_grab();
        }
        toy.advance(AvbdToy::timestep, false);
        // Both ends of each hinge axis must remain attached during dragging and settling.
        for (float y : {-.18f, .18f}) {
            float3 previous_end{-1.4f, y, 1.7f};
            for (auto *panel : panels) {
                const auto start = avbd::transform(panel->positionLin, panel->positionAng, {-.4f, y, 0});
                require(finite(start) && avbd::length(start - previous_end) < .04f,
                        "Folding panel detached from its hinge");
                previous_end = avbd::transform(panel->positionLin, panel->positionAng, {.4f, y, 0});
            }
        }
    }
}
void spring_platform_support() {
    float unloaded_compression = 0;
    for (int scenario = 0; scenario < 3; ++scenario) {
        AvbdToy toy;
        toy.set_scene(AvbdToy::Scene::spring_platform);
        avbd::Rigid *platform = nullptr;
        for (const auto &visual : toy.visuals())
            if (visual.body->size.x == 2.8f)
                platform = visual.body;
        require(platform != nullptr, "Spring platform is missing");
        const float rest_height = platform->positionLin.z;
        float min_height = rest_height, max_tilt = 0, max_offset = 0;
        // The old free distance springs buckled sideways in under ten seconds.
        // Exercise a full minute, including the entire ball budget and a shove.
        for (int step = 0; step < 7200; ++step) {
            if (scenario > 0 && step % 240 == 0 && step < 17 * 240)
                toy.drop_ball(5);
            if (scenario == 2 && step == 600)
                platform->velocityLin = {2, 1, 0};
            toy.advance(AvbdToy::timestep, false);
            const auto p = platform->positionLin;
            require(finite(p), "Spring platform became non-finite");
            min_height = std::min(min_height, p.z);
            max_offset = std::max(max_offset, std::hypot(p.x, p.y));
            const auto q = platform->positionAng;
            max_tilt = std::max(max_tilt, std::hypot(q.x, q.y));
            require(p.z > 1.25f && std::hypot(p.x, p.y) < .4f,
                    "Spring platform lost support under impacts or lateral disturbance");
        }
        require(std::abs(platform->positionLin.z - rest_height) < .03f &&
                    std::hypot(platform->positionLin.x, platform->positionLin.y) < .02f,
                "Spring platform did not recover to its mounts");
        const float compression = rest_height - min_height;
        require(compression > .005f && max_tilt > .001f,
                "Spring mounts suppressed the platform's bounce or tilt");
        if (scenario == 0)
            unloaded_compression = compression;
        if (scenario == 1)
            require(compression > unloaded_compression * 1.5f,
                    "Heavy ball impacts did not increase spring compression");
        if (scenario == 2)
            require(max_offset > .08f, "Spring mount did not permit lateral deflection");
    }
}
int main(int argc, char **argv) {
    if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--dump-elastic") {
        ElasticToy elastic;
        if (argc == 4)
            elastic.lattice_shape = static_cast<ElasticToy::LatticeShape>(std::atoi(argv[3]));
        elastic.reset(false);
        for (int i = 0; i < std::atoi(argv[2]); ++i)
            elastic.step();
        std::cout << '[';
        for (size_t i = 0; i < elastic.nodes.size(); ++i) {
            auto p = elastic.nodes[i].position;
            if (i)
                std::cout << ',';
            std::cout << '[' << p.x << ',' << p.y << ',' << p.z << ']';
        }
        std::cout << "]\n";
        return 0;
    }
    fault_recovery();
    folding_shape_hinges();
    spring_platform_support();
    using Scene = AvbdToy::Scene;
    for (auto scene : {Scene::chain_curtain, Scene::spring_platform, Scene::collapsing_tower,
                       Scene::folding_shapes, Scene::suspension_bridge, Scene::ball_bowl_tray,
                       Scene::pendulum_sculpture, Scene::chain_reaction_table, Scene::gear_board}) {
        AvbdToy toy;
        toy.set_scene(scene);
        if (scene == Scene::chain_reaction_table)
            for (int step = 0; step < 240; ++step)
                toy.advance(AvbdToy::timestep, false);
        toy.nudge();
        if (scene == Scene::spring_platform || scene == Scene::suspension_bridge)
            toy.drop_ball(5);
        if (scene == Scene::ball_bowl_tray)
            toy.set_tilt(.15f, -.15f);
        for (int step = 0; step < (scene == Scene::chain_reaction_table ? 900 : 600); ++step)
            toy.advance(AvbdToy::timestep, false);
        require(toy.physics_fault().empty(), "Collectible paused after a rejected physics step");
        float minz = 100, maxp = 0;
        for (auto *b = toy.solver().bodies; b; b = b->next) {
            require(finite(b->positionLin) && finite(b->velocityLin), "Non-finite AVBD body");
            if (b->mass > 0) {
                minz = std::min(minz, b->positionLin.z);
                maxp = std::max(maxp, avbd::length(b->positionLin));
            }
        }
        std::cout << "scene " << int(scene) << " min z " << minz << " extent " << maxp << std::endl;
        require(minz > -.5f && maxp < 20, "AVBD scene escaped its bounds");
        if (scene == Scene::chain_reaction_table) {
            int fallen = 0;
            for (auto &v : toy.visuals())
                if (v.body->size.x == .13f && std::abs(v.body->positionAng.y) > .3f)
                    ++fallen;
            require(fallen == 6, "Reaction did not reach all six dominoes");
        }
        if (scene == Scene::gear_board) {
            int constraints = 0;
            for (auto *f = toy.solver().forces; f; f = f->next)
                if (auto *gear = dynamic_cast<GearConstraint *>(f)) {
                    require(std::abs(gear->error()) < .04f, "Gear phase drift");
                    ++constraints;
                }
            require(constraints == 2, "Gear ratios missing");
            toy.toggle_gears();
            require(!toy.gears_connected(), "Gear disconnect failed");
            toy.toggle_gears();
            toy.advance(.05, false);
        }
        toy.reset();
        require(!toy.grabbing(), "Rebuild retained interaction");
    }
    // Sphere contact must support gravitational settling and tangential rotation.
    avbd::Solver solver;
    solver.dt = 1.0f / 120;
    new avbd::Rigid(&solver, {8, 8, .2f}, 0, .7f, {0, 0, -.1f});
    auto *ball = new avbd::Rigid(&solver, {.5f, .5f, .5f}, 1, .7f, {0, 0, 1});
    ball->makeSphere(1);
    for (int i = 0; i < 240; ++i)
        solver.step();
    require(ball->positionLin.z > .20f && ball->positionLin.z < .30f, "Sphere failed to settle");
    ball->velocityLin = {1, 0, 0};
    for (int i = 0; i < 60; ++i)
        solver.step();
    require(std::abs(ball->velocityAng.y) > .1f, "Sphere friction did not generate rolling");
    ElasticToy elastic;
    for (int shape = 0; shape < int(ElasticToy::LatticeShape::count); ++shape) {
        elastic.lattice_shape = static_cast<ElasticToy::LatticeShape>(shape);
        elastic.reset(false);
        const auto initial = elastic.nodes;
        require(!elastic.tets.empty() && elastic.nodes.size() <= 128 && elastic.edges.size() <= 1024 &&
                    elastic.tets.size() <= 512,
                "Lattice shape exceeds the shared GPU workspace");
        for (auto &tet : elastic.tets)
            require(std::isfinite(tet.rest) && std::abs(tet.rest) > 1e-6f, "Degenerate lattice tetrahedron");
        int grab = -1;
        for (int i = 0; i < int(elastic.nodes.size()); ++i)
            if (elastic.nodes[i].inverse_mass > 0 &&
                (grab < 0 || elastic.nodes[i].position.z > elastic.nodes[grab].position.z))
                grab = i;
        require(grab >= 0, "Lattice shape has no movable nodes");
        elastic.held = true;
        elastic.grabbed = grab;
        elastic.target = initial[grab].position + avbd::float3{.45f, .2f, .25f};
        for (int i = 0; i < 45; ++i)
            elastic.step();
        require(avbd::length(elastic.nodes[grab].position - initial[grab].position) > .2f,
                "Lattice shape did not stretch under grabbing");
        elastic.held = false;
        for (int i = 0; i < 300; ++i)
            elastic.step();
        for (size_t i = 0; i < elastic.nodes.size(); ++i) {
            require(finite(elastic.nodes[i].position) && elastic.nodes[i].position.z >= .17f,
                    "Lattice shape became unstable after release");
            if (initial[i].inverse_mass == 0)
                require(avbd::length(elastic.nodes[i].position - initial[i].position) < 1e-6f,
                        "Lattice shape moved a fixed support");
        }
        elastic.reset(false);
        require(elastic.nodes.size() == initial.size() &&
                    elastic.lattice_shape == static_cast<ElasticToy::LatticeShape>(shape),
                "Rebuild lost the selected lattice shape");
    }
    elastic.lattice_shape = ElasticToy::LatticeShape::cube;
    elastic.reset(false);
    elastic.nodes.back().velocity = {2, 0, 1};
    for (int i = 0; i < 300; ++i)
        elastic.step();
    for (auto &p : elastic.nodes)
        require(finite(p.position) && p.position.z >= .17f, "Lattice instability");
    elastic.reset(true);
    elastic.platen = .65f;
    for (int i = 0; i < 180; ++i)
        elastic.step();
    float width = 0;
    for (auto &p : elastic.nodes) {
        require(finite(p.position) && p.position.z <= .651f, "Press failed to compress");
        width = std::max(width, std::abs(p.position.x));
    }
    require(width > 1.1f, "Soft blocks did not bulge");
    elastic.platen = 1.7f;
    for (int i = 0; i < 360; ++i)
        elastic.step();
    float height = 0;
    for (auto &p : elastic.nodes)
        height = std::max(height, p.position.z);
    std::cout << "press recovery " << height << std::endl;
    require(height > .85f, "Soft blocks did not recover");
    SlimeToy slime;
    slime.reset();
    auto count = slime.particles.size();
    for (int i = 0; i < 960; ++i)
        slime.step();
    float maxspeed = 0;
    for (auto &p : slime.particles) {
        require(finite(p.position) && std::isfinite(p.volume), "MPM instability");
        maxspeed = std::max(maxspeed, avbd::length(p.velocity));
    }
    std::cout << "slime " << count << " particles, speed " << maxspeed << ", skin " << slime.surface().size()
              << std::endl;
    require(slime.particles.size() == count && !slime.surface().empty(), "MPM lost material or skin");
    require(maxspeed < 3, "MPM did not settle");
    require(slime.begin_grab({0, -4, 1}, {0, 1, 0}), "Slime ray grab missed the material");
    slime.target.z += .55f;
    for (int i = 0; i < 120; ++i)
        slime.step();
    float lifted = 0;
    for (auto &p : slime.particles) {
        require(finite(p.position) && std::isfinite(p.volume), "MPM grip caused instability");
        if (p.grip_weight > .3f)
            lifted = std::max(lifted, p.position.z);
    }
    require(lifted > 1.0f, "MPM patch did not stretch with its grip");
    slime.held = false;
    SandToy sand;
    sand.reset();
    for (int i = 0; i < 1440; ++i)
        sand.step();
    float maxz = 0;
    for (auto &p : sand.grains) {
        require(finite(p.position) && p.position.z > 0, "DEM instability");
        maxz = std::max(maxz, p.position.z);
    }
    std::cout << "sand height " << maxz << std::endl;
    require(maxz < 1.4f, "Sand failed to settle");
    SandToy sieve;
    sieve.reset();
    sieve.grains.clear();
    sieve.sieve = true;
    sieve.grains.push_back({{.1f, .1f, 2.0f}, {}, {}, .055f, 0});
    sieve.grains.push_back({{.5f, .5f, 2.0f}, {}, {}, .09f, 1});
    for (int i = 0; i < 1440; ++i)
        sieve.step();
    require(sieve.grains[0].position.z < .5f, "Small grain did not pass through sieve");
    require(sieve.grains[1].position.z > 1.3f, "Large grain was not retained by sieve");
    for (int i = 0; i < 2000; ++i)
        sand.pour({0, 0, 3});
    require(sand.grains.size() == SandToy::capacity, "Pour limit failed");
    auto position = sand.grains[0].position;
    sand.advance(.1, true);
    require(avbd::length(position - sand.grains[0].position) == 0, "Pause advanced DEM");
    std::cout << "All collectible checks passed\n";
}
