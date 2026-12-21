#include "physics.hpp"
#include "xpbd.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

void check(bool condition, const char* message) {
    if (!condition) { std::cerr << message << '\n'; std::exit(1); }
}

int main() {
    fidgets::Spinner spinner;
    spinner.impulse(.25);
    check(std::abs(spinner.angular_velocity - 10) < 1e-12, "Impulse must respect inertia");
    spinner.step(1);
    check(std::abs(spinner.angular_velocity - 10 * std::exp(-.32)) < 1e-12, "Bearing drag must follow exponential decay");
    spinner.drag = 0;
    const double speed = spinner.angular_velocity;
    spinner.step(10);
    check(spinner.angular_velocity == speed, "Frictionless spinner must conserve angular momentum");

    fidgets::Playground a, b;
    a.spinner.impulse(.3); b.spinner.impulse(.3);
    a.slider.position = b.slider.position = .9;
    for (int i = 0; i < 60; ++i) a.advance(1.0 / 60);
    for (int i = 0; i < 144; ++i) b.advance(1.0 / 144);
    check(std::abs(a.slider.position-b.slider.position) < 1e-10, "Spring simulation must be independent of render rate");
    check(std::abs(a.spinner.angle-b.spinner.angle) < 1e-10, "Spinner simulation must be independent of render rate");
    for (int i = 0; i < 600; ++i) a.advance(1.0 / 60);
    check(std::abs(a.slider.position-.5) < 1e-5 && std::abs(a.slider.velocity) < 1e-5, "Damped spring must settle at rest");

    a.slider.held = true; a.slider.target = 1;
    for (int i = 0; i < 120; ++i) a.advance(1.0 / 60);
    check(a.slider.position > .9 && a.slider.position <= 1, "Grab joint must pull toward pointer");
    a.slider.held = false;
    a.slider.velocity = 100;
    a.advance(.05);
    check(a.slider.position >= 0 && a.slider.position <= 1, "End stops must contain fast movement");
    a.paused = true;
    const double position = a.slider.position;
    a.advance(1);
    check(a.slider.position == position, "Pause must freeze physics");
    a.reset();
    check(a.slider.position == .5 && a.slider.velocity == 0 && !a.slider.held && a.spinner.angular_velocity == 0, "Reset must clear motion and grab state");
    a.paused = false;
    a.advance(std::numeric_limits<double>::quiet_NaN());
    a.advance(-1);
    check(a.slider.position == .5, "Invalid frame durations must be ignored");
    a.spinner.impulse(.3);
    b.reset(); b.spinner.impulse(.3);
    a.advance(60); b.advance(.1);
    check(std::abs(a.spinner.angle-b.spinner.angle) < 1e-10, "Long stalls must cap catch-up time");
    fidgets::XpbdChain chain;
    chain.held = true; chain.target_x = .2f; chain.target_y = -.6f;
    for (int i = 0; i < 240; ++i) chain.step();
    check(chain.particles[16].y < -.1f, "XPBD grab must deform chain");
    chain.held = false;
    for (int i = 0; i < 1200; ++i) chain.step();
    check(chain.particles.front().x == -.8f && chain.particles.front().y == .35f, "XPBD fixed anchor must not move");
    check(chain.particles.back().y == .35f, "XPBD second anchor must not move");
    for (const auto& p : chain.particles) {
        check(std::isfinite(p.x) && std::isfinite(p.y) && std::abs(p.x) < 2 && std::abs(p.y) < 2, "XPBD must remain stable after release");
    }
    fidgets::XpbdChain stiff, soft;
    stiff.compliance = .000001f; soft.compliance = .002f;
    for (int i = 0; i < 1200; ++i) { stiff.step(); soft.step(); }
    check(soft.particles[16].y < stiff.particles[16].y, "Greater compliance must allow more deformation");
    chain.reset();
    check(!chain.held && chain.particles[16].y == .35f && chain.particles[16].vy == 0, "XPBD reset must clear deformation and velocity");
    std::cout << "Physics checks passed\n";
}
