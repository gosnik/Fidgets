// Write the scenes that the archived app builds in code to a directory.
#include "avbd_toy.hpp"
#include "scenes/rigid_recipes.hpp"
#include <fstream>

using namespace fidgets;

int main(int, char **arguments) {
    const auto save = [&](const std::string &name, const physics::SceneDescription &scene) {
        std::ofstream(arguments[1] + ("/" + name) + ".fscene") << physics::write_scene(scene);
    };
    save("rigid-collision-board", scenes::rigid_collision_board());
    save("elastic-mechanism-board", scenes::elastic_mechanism_board());
    save("elastic-contact-tray", scenes::elastic_contact_tray());
    save("granular-platform", scenes::granular_platform());
    save("mixed-granular-tray", scenes::mixed_granular_tray());
    save("granular-contact-tray", scenes::granular_contact_tray());
    save("elastic-granular-sieve", scenes::elastic_granular_sieve(.1f));
    save("material-spring-plate", scenes::material_spring_plate());
    save("material-mechanism-press", scenes::material_mechanism_press(true));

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
    };
    for (const auto &[name, scene] : toys) {
        AvbdToy toy;
        toy.set_scene(scene);
        save(std::string("toy-") + name, toy.authored_scene());
    }
    AvbdToy playground(AvbdToy::playground_config());
    playground.set_scene(Scene::playground);
    auto scene = playground.authored_scene();
    save("playground", scene);
    scenes::apply_playground_gpu_profile(scene);
    save("playground-gpu", scene);
}
