#include "physics_engine/scene.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    using namespace fidgets::physics;
    try {
        if (argc < 2 || argc > 3)
            throw std::invalid_argument(
                "Usage: fidgets_scene_runner SCENE_FILE [STEPS or --canonical]");
        std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
        if (!input)
            throw std::invalid_argument("Cannot open scene file");
        const auto size = input.tellg();
        if (size < 0 || size > 16 * 1024 * 1024)
            throw std::invalid_argument("Scene file exceeds 16 MiB");
        std::string text(static_cast<std::size_t>(size), '\0');
        input.seekg(0);
        if (!input.read(text.data(), static_cast<std::streamsize>(text.size())))
            throw std::invalid_argument("Cannot read scene file");
        const auto scene = read_scene(text);
        if (argc == 3 && std::string(argv[2]) == "--canonical") {
            std::cout << write_scene(scene);
            return 0;
        }
        int steps = 600;
        if (argc == 3) {
            std::size_t parsed;
            steps = std::stoi(argv[2], &parsed);
            if (parsed != std::string(argv[2]).size() || steps < 0 || steps > 100000)
                throw std::invalid_argument("Steps must be an integer between 0 and 100000");
        }
        auto instance = instantiate_scene(scene);
        for (int i = 0; i < steps; ++i)
            instance.world->step();
        std::cout << std::setprecision(9) << "{\"backend\":\"CPU\",\"steps\":" << steps
                  << ",\"time\":" << instance.world->time()
                  << ",\"interaction_groups\":" << instance.world->interaction_groups().size()
                  << ",\"positions\":[";
        for (std::size_t i = 0; i < instance.bodies.size(); ++i) {
            const auto p = instance.world->state(instance.bodies[i]).position;
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                throw std::runtime_error("Scene simulation produced a non-finite position");
            if (i)
                std::cout << ',';
            std::cout << '[' << p.x << ',' << p.y << ',' << p.z << ']';
        }
        std::cout << "],\"deformables\":[";
        for (std::size_t mesh = 0; mesh < instance.deformables.size(); ++mesh) {
            if (mesh)
                std::cout << ',';
            std::cout << '[';
            const auto &nodes = instance.world->deformable(instance.deformables[mesh]).nodes();
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                const auto p = nodes[i].position;
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                    throw std::runtime_error(
                        "Scene simulation produced a non-finite elastic position");
                if (i)
                    std::cout << ',';
                std::cout << '[' << p.x << ',' << p.y << ',' << p.z << ']';
            }
            std::cout << ']';
        }
        std::cout << "],\"mpm\":[";
        for (std::size_t domain = 0; domain < instance.mpm.size(); ++domain) {
            if (domain)
                std::cout << ',';
            std::cout << "{\"positions\":[";
            double mass = 0, volume = 0;
            const auto &points = instance.world->mpm(instance.mpm[domain]).points();
            for (std::size_t i = 0; i < points.size(); ++i) {
                const auto &p = points[i];
                if (i)
                    std::cout << ',';
                std::cout << '[' << p.position.x << ',' << p.position.y << ',' << p.position.z
                          << ']';
                mass += p.mass;
                volume += double(p.rest_volume) * p.volume_ratio;
            }
            std::cout << "],\"mass\":" << mass << ",\"volume\":" << volume << '}';
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
