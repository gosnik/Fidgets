#include "physics.hpp"
#include <algorithm>
#include <cmath>

namespace fidgets {
namespace { constexpr double tau = 6.2831853071795864769; }

void Spinner::impulse(double angular_impulse) {
    if (inertia > 0.0 && std::isfinite(angular_impulse)) {
        angular_velocity += angular_impulse / inertia;
    }
}

void Spinner::step(double dt) {
    if (dt <= 0.0 || !std::isfinite(dt) || inertia <= 0.0) return;
    const double decay = std::max(0.0, drag) / inertia;
    // Exact integration of viscous drag preserves predictable coast-down.
    const double factor = std::exp(-decay * dt);
    angle += angular_velocity * (decay > 0.0 ? -std::expm1(-decay * dt) / decay : dt);
    angular_velocity *= factor;
    angle = std::remainder(angle, tau);
}

void SpringSlider::step(double dt) {
    if (dt <= 0.0 || !std::isfinite(dt) || mass <= 0.0) return;
    // A soft mouse joint keeps dragging physical instead of teleporting the body.
    const double grab_force = held ? 120.0 * (std::clamp(target, 0.0, 1.0) - position) - 5.0 * velocity : 0.0;
    const double force = -stiffness * (position - 0.5) - damping * velocity + grab_force;
    velocity += (force / mass) * dt;
    position += velocity * dt;
    if (position < 0.0) {
        position = 0.0;
        velocity = std::abs(velocity) * restitution;
    } else if (position > 1.0) {
        position = 1.0;
        velocity = -std::abs(velocity) * restitution;
    }
}

void Playground::advance(double elapsed) {
    if (paused || elapsed <= 0.0 || !std::isfinite(elapsed)) return;
    // Cap catch-up work after suspended browser tabs or debugger stops.
    accumulator_ += std::min(elapsed, 0.1);
    while (accumulator_ + 1e-12 >= timestep) {
        spinner.step(timestep);
        slider.step(timestep);
        accumulator_ -= timestep;
    }
}

void Playground::reset() {
    spinner.angle = spinner.angular_velocity = 0.0;
    slider.position = slider.target = 0.5;
    slider.velocity = 0.0;
    slider.held = false;
    accumulator_ = 0.0;
}
} // namespace fidgets
