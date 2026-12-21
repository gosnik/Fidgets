#pragma once
#include <array>

namespace fidgets {
// Shared std430 storage layout: two vec4s, 32-byte stride.
struct alignas(16) Particle {
    float x, y, previous_x, previous_y;
    float vx, vy, inverse_mass, padding;
};
static_assert(sizeof(Particle) == 32);

class XpbdChain {
public:
    static constexpr int count = 33;
    static constexpr int iterations = 8;
    static constexpr float timestep = 1.0f / 120.0f;
    static constexpr float rest_length = 1.6f / (count - 1);
    std::array<Particle, count> particles{};
    float compliance = .0001f;
    bool held = false;
    float target_x = 0, target_y = 0;
    XpbdChain() { reset(); }
    void reset();
    void step();
};
} // namespace fidgets
