#pragma once

namespace fidgets {

// SI units: seconds, radians, metres, kilograms, newtons.
struct Spinner {
    double angle = 0.0;
    double angular_velocity = 0.0;
    double inertia = 0.025; // kg m^2
    double drag = 0.008;    // viscous bearing friction
    void impulse(double angular_impulse);
    void step(double dt);
};

struct SpringSlider {
    double position = 0.5;
    double velocity = 0.0;
    double mass = 0.25;
    double stiffness = 18.0;
    double damping = 0.7;
    double restitution = 0.35;
    bool held = false;
    double target = 0.5;
    void step(double dt);
};

class Playground {
public:
    static constexpr double timestep = 1.0 / 240.0;
    Spinner spinner;
    SpringSlider slider;
    bool paused = false;
    void advance(double elapsed);
    void reset();
private:
    double accumulator_ = 0.0;
};

} // namespace fidgets
