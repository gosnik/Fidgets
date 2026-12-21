#include "xpbd.hpp"
#include <cmath>

namespace fidgets {
void XpbdChain::reset() {
    held = false;
    for (int i = 0; i < count; ++i) {
        const float x = -.8f + i * rest_length;
        particles[i] = {x, .35f, x, .35f, 0, 0, (i == 0 || i == count-1) ? 0.0f : 1.0f, 0};
    }
}

void XpbdChain::step() {
    for (int i = 0; i < count; ++i) {
        auto& p = particles[i];
        p.previous_x = p.x; p.previous_y = p.y;
        if (p.inverse_mass == 0) continue;
        p.vx *= std::exp(-1.5f * timestep);
        p.vy = p.vy * std::exp(-1.5f * timestep) - .8f * timestep;
        if (held && i == count/2) {
            p.vx += (120 * (target_x-p.x) - 8*p.vx) * timestep;
            p.vy += (120 * (target_y-p.y) - 8*p.vy) * timestep;
        }
        p.x += p.vx * timestep; p.y += p.vy * timestep;
    }
    std::array<float, count-1> lambda{}; // reset per substep, retain across iterations
    const float alpha = compliance / (timestep * timestep);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        // Each colour is an independent set: no particle has two concurrent writers.
        for (int colour = 0; colour < 2; ++colour) {
            for (int c = colour; c < count-1; c += 2) {
                auto& a = particles[c]; auto& b = particles[c+1];
                const float dx = b.x-a.x, dy = b.y-a.y;
                const float length = std::sqrt(dx*dx + dy*dy);
                if (length < 1e-7f) continue;
                const float dl = (-(length-rest_length) - alpha*lambda[c]) / (a.inverse_mass+b.inverse_mass+alpha);
                lambda[c] += dl;
                a.x -= a.inverse_mass * dl * dx/length; a.y -= a.inverse_mass * dl * dy/length;
                b.x += b.inverse_mass * dl * dx/length; b.y += b.inverse_mass * dl * dy/length;
            }
        }
    }
    for (auto& p : particles) {
        p.vx = (p.x-p.previous_x)/timestep;
        p.vy = (p.y-p.previous_y)/timestep;
    }
}
} // namespace fidgets
