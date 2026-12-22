// Play the rigid toys of the archived app by a script and print where their
// bodies end. `tests/toys.rs` plays the same script.
#include "avbd_toy.hpp"
#include <cstdio>

using namespace fidgets;

namespace {
void print(const char *name, int frame, const AvbdToy &toy) {
    const auto bodies = toy.world().bodies();
    std::printf("%s %d %zu\n", name, frame, bodies.size());
    for (auto id : bodies) {
        const auto s = toy.world().state(id);
        std::printf("%.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", s.position.x, s.position.y, s.position.z,
                    s.rotation.x, s.rotation.y, s.rotation.z, s.rotation.w);
    }
}
} // namespace

int main(int argc, char **) {
    // Any argument lets Box3D move the bodies.
    const bool box3d = argc > 1;
    using Scene = AvbdToy::Scene;
    const std::pair<const char *, Scene> toys[] = {
        {"elastic-lattice", Scene::elastic_lattice},
        {"chain-curtain", Scene::chain_curtain},
        {"spring-platform", Scene::spring_platform},
        {"collapsing-tower", Scene::collapsing_tower},
        {"folding-shapes", Scene::folding_shapes},
        {"suspension-bridge", Scene::suspension_bridge},
        {"ball-bowl-tray", Scene::ball_bowl_tray},
        {"pendulum-sculpture", Scene::pendulum_sculpture},
        {"chain-reaction-table", Scene::chain_reaction_table},
        {"gear-board", Scene::gear_board},
        {"shared-assemblies", Scene::shared_assemblies},
        {"coupled-elastic", Scene::coupled_elastic},
        {"elastic-sling", Scene::elastic_sling},
    };
    for (const auto &[name, scene] : toys) {
        AvbdToy toy;
        toy.set_scene(scene);
        toy.set_box3d(box3d);
        if (box3d && !toy.box3d_ready()) {
            std::printf("%s 0 0\n", name);
            std::fprintf(stderr, "%s: %s\n", name, toy.physics_fault().c_str());
            continue;
        }
        const avbd::float3 origin{.4f, -9, 3};
        avbd::float3 direction{};
        for (int frame = 0; frame < 150; ++frame) {
            if (frame == 0 || frame == 40 || frame == 80) print(name, frame, toy);
            if (frame == 5) toy.nudge();
            if (frame == 20) toy.set_tilt(.25f, -.15f);
            if (frame == 30) toy.drop_ball(5);
            if (frame == 45) toy.drop_block();
            if (scene == Scene::gear_board && (frame == 50 || frame == 90)) toy.toggle_gears();
            if (frame == 60) {
                // Aim at the first body that moves.
                for (auto id : toy.world().bodies())
                    if (toy.world().state(id).mass > 0) {
                        direction = toy.world().state(id).position - origin;
                        break;
                    }
                toy.begin_grab(origin, direction);
            }
            if (frame > 60 && frame < 110)
                toy.move_grab(origin, direction + avbd::float3{.02f * (frame - 60), 0, .03f * (frame - 60)});
            if (frame == 110) {
                toy.release_grab();
                toy.friction = .2f;
                toy.iterations = 20;
            }
            toy.advance(AvbdToy::timestep, false);
        }
        print(name, 150, toy);
    }
    if (box3d) return 0;
    AvbdToy playground(AvbdToy::playground_config());
    playground.set_scene(Scene::playground);
    for (int frame = 0; frame < 120; ++frame) {
        if (frame == 10) playground.nudge();
        playground.advance(.001, false);
    }
    print("playground", 120, playground);
}
