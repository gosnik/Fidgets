#pragma once
#include "engine/scene_math.hpp"
#include <array>

namespace fidgets {
// Translation-only AVBD distance blocks; no rigid contacts or angular DOFs.
// std430 layout shared with the compute implementation.
struct alignas(16) CordNode {
    std::array<float,4> position{}, initial{}, velocity{}, inertial{};
};
struct alignas(16) CordEdge { std::array<float,4> state{}; }; // lambda, penalty, C0, rest
static_assert(sizeof(CordNode)==64 && sizeof(CordEdge)==16);
class AvbdCord {
public:
    static constexpr int count=33, iterations=12;
    static constexpr float dt=1.0f/120.0f;
    std::array<CordNode,count> nodes{};
    std::array<CordEdge,count-1> edges{};
    bool held=false;
    engine::Vec3 target{0,0,2.8f};
    AvbdCord() { reset(); }
    void reset();
    void step();
    engine::Vec3 position(int i) const { const auto& p=nodes[i].position; return {p[0],p[1],p[2]}; }
};
} // namespace fidgets
