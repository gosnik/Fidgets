#include "physics_engine/world.hpp"
#include "scenes/rigid_recipes.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

// Reproducible CPU reference workloads. This is not a CPU/GPU speedup comparison.
int main(int argc, char **argv) {
    using namespace fidgets;
    const int steps = argc == 2 ? std::atoi(argv[1]) : 240;
    if (steps < 60 || steps > 100000) {
        std::cerr << "Usage: fidgets_world_benchmark [STEPS between 60 and 100000]\n";
        return 1;
    }
    std::cout
        << "{\"backend\":\"CPU AVBD reference\",\"dt\":0.008333333333333333,\"iterations\":12,\"fixtures\":[";
    bool first = true;
    for (int side : {2, 4, 8}) {
        physics::PhysicsWorld world;
        physics::BodyDesc floor;
        floor.motion = physics::Motion::fixed;
        floor.size = {float(side * 2 + 2), float(side * 2 + 2), .2f};
        floor.position.z = -.1f;
        world.create_body(floor);
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                scenes::tower(world, {float(2 * x - side + 1), float(2 * y - side + 1), 0}, 5);
        std::vector<double> milliseconds;
        std::uint64_t candidate_sum = 0, visit_sum = 0;
        for (int step = 0; step < steps; ++step) {
            auto start = std::chrono::steady_clock::now();
            world.step();
            auto end = std::chrono::steady_clock::now();
            milliseconds.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            const auto collision = world.collision_statistics();
            candidate_sum += collision.rigid.candidates;
            visit_sum += collision.rigid.node_visits;
        }
        for (auto id : world.bodies()) {
            const auto p = world.state(id).position;
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || p.z < -.2f) {
                std::cerr << "Fixture failed finite-state/floor check\n";
                return 1;
            }
        }
        std::sort(milliseconds.begin(), milliseconds.end());
        auto percentile = [&](double fraction) {
            return milliseconds[std::min(milliseconds.size() - 1,
                                         static_cast<std::size_t>(milliseconds.size() * fraction))];
        };
        if (!first)
            std::cout << ',';
        first = false;
        std::cout << "{\"name\":\""
                  << (side == 2   ? "small"
                      : side == 4 ? "medium"
                                  : "stress")
                  << "\",\"bodies\":" << world.bodies().size() << ",\"steps\":" << steps
                  << ",\"step_ms\":{\"p50\":" << percentile(.5) << ",\"p95\":" << percentile(.95)
                  << ",\"p99\":" << percentile(.99)
                  << "},\"broadphase\":{\"mean_candidates\":" << double(candidate_sum) / steps
                  << ",\"mean_node_visits\":" << double(visit_sum) / steps << "}}";
    }
    std::cout << "]}\n";
}
