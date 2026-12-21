#include "physics_engine/solvers/rotation.hpp"
#include "physics_engine/world.hpp"
#include <cstdlib>
#include <iostream>
using namespace fidgets;
using namespace fidgets::physics;
namespace {
void require(bool ok, const char *message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
avbd::float3 momentum(BodyState s) { return inertia_multiply(s.inertia, s.rotation, s.angular_velocity); }
float energy(BodyState s) { return .5f * avbd::dot(s.angular_velocity, momentum(s)); }
WorldConfig inertial(double dt) {
    WorldConfig c;
    c.timestep = dt;
    c.gravity_z = c.damping = 0;
    return c;
}
BodyDesc top() {
    BodyDesc b;
    b.size = {3, 1, .3f};
    b.rotation = avbd::normalize(avbd::quat{.3f, -.2f, .1f, 1});
    b.angular_velocity = {.3f, 2, .7f};
    return b;
}
void tensor() {
    avbd::float3 principal{1, 3, 7}, omega{2, -1, .3f};
    auto q = avbd::normalize(avbd::quat{.2f, .3f, -.5f, 1});
    auto matrix = world_inertia(principal, q);
    std::cout << "Tensor difference " << avbd::length(matrix * omega - inertia_multiply(principal, q, omega))
              << std::endl;
    require(avbd::length(matrix * omega - inertia_multiply(principal, q, omega)) < 2e-6f,
            "World tensor disagrees with body/world transforms");
    require(avbd::length(inverse_inertia_multiply(principal, q, matrix * omega) - omega) < 2e-6f,
            "Inverse inertia failed to undo the world tensor");
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            require(std::abs(matrix[i][j] - matrix[j][i]) < 1e-7f, "Rotated inertia lost symmetry");
}
void free_top() {
    PhysicsWorld world(inertial(1. / 240));
    auto id = world.create_body(top());
    auto initial = world.state(id);
    auto angular = momentum(initial);
    float initial_energy = energy(initial);
    float error = 0, energy_error = 0, velocity_change = 0;
    for (int i = 0; i < 2400; ++i) {
        world.step();
        auto state = world.state(id);
        error = std::max(error, avbd::length(momentum(state) - angular) / avbd::length(angular));
        energy_error = std::max(energy_error, std::abs(energy(state) / initial_energy - 1));
        velocity_change =
            std::max(velocity_change, avbd::length(state.angular_velocity - initial.angular_velocity));
    }
    std::cout << "Free top relative momentum " << error << " energy " << energy_error << " precession "
              << velocity_change << '\n';
    require(error < .0001f && energy_error < .0001f, "Free anisotropic top lost momentum or energy");
    require(velocity_change > .1f, "Anisotropic top did not precess");
}
// Independent continuous Euler/quaternion ODE, integrated with a small-step RK4.
using State = std::array<double, 7>; // body omega, then quaternion xyzw
State derivative(const State &s, const avbd::float3 &inertia) {
    State d{};
    for (int i = 0; i < 3; ++i)
        d[i] = (inertia[(i + 1) % 3] - inertia[(i + 2) % 3]) / inertia[i] * s[(i + 1) % 3] * s[(i + 2) % 3];
    d[3] = .5 * (s[6] * s[0] + s[4] * s[2] - s[5] * s[1]);
    d[4] = .5 * (s[6] * s[1] + s[5] * s[0] - s[3] * s[2]);
    d[5] = .5 * (s[6] * s[2] + s[3] * s[1] - s[4] * s[0]);
    d[6] = -.5 * (s[3] * s[0] + s[4] * s[1] + s[5] * s[2]);
    return d;
}
State plus(State a, const State &b, double factor) {
    for (int i = 0; i < 7; ++i)
        a[i] += b[i] * factor;
    return a;
}
BodyState reference(BodyState start) {
    auto local = avbd::rotate(avbd::conjugate(start.rotation), start.angular_velocity);
    State s{local.x,          local.y,          local.z,         start.rotation.x,
            start.rotation.y, start.rotation.z, start.rotation.w};
    constexpr int steps = 20000;
    constexpr double dt = 1. / steps;
    for (int i = 0; i < steps; ++i) {
        auto a = derivative(s, start.inertia), b = derivative(plus(s, a, dt / 2), start.inertia),
             c = derivative(plus(s, b, dt / 2), start.inertia), d = derivative(plus(s, c, dt), start.inertia);
        for (int j = 0; j < 7; ++j)
            s[j] += dt * (a[j] + 2 * b[j] + 2 * c[j] + d[j]) / 6;
        double norm = std::sqrt(s[3] * s[3] + s[4] * s[4] + s[5] * s[5] + s[6] * s[6]);
        for (int j = 3; j < 7; ++j)
            s[j] /= norm;
    }
    start.rotation = {float(s[3]), float(s[4]), float(s[5]), float(s[6])};
    start.angular_velocity = avbd::rotate(start.rotation, {float(s[0]), float(s[1]), float(s[2])});
    return start;
}
void refinement() {
    float previous = INFINITY;
    for (int steps : {30, 60, 120}) {
        PhysicsWorld world(inertial(1. / steps));
        auto id = world.create_body(top());
        auto expected = reference(world.state(id));
        for (int i = 0; i < steps; ++i)
            world.step();
        auto actual = world.state(id);
        float error = avbd::length(actual.angular_velocity - expected.angular_velocity);
        for (avbd::float3 axis : {avbd::float3{1, 0, 0}, {0, 1, 0}, {0, 0, 1}})
            error +=
                avbd::length(avbd::rotate(actual.rotation, axis) - avbd::rotate(expected.rotation, axis));
        std::cout << "Top RK4 error dt " << 1. / steps << " = " << error << '\n';
        require(error < previous * .4f, "Free-rotation trajectory did not show second-order refinement");
        previous = error;
    }
}
class Torque final : public avbd::Force {
  public:
    avbd::float3 value;
    Torque(PhysicsWorld &world, BodyId id, avbd::float3 torque)
        : Force(&world.reference_solver(), nullptr, &world.reference_body(id)), value(torque) {}
    bool initialize() override { return true; }
    void updatePrimal(avbd::Rigid *, float, avbd::float3x3 &, avbd::float3x3 &, avbd::float3x3 &,
                      avbd::float3 &, avbd::float3 &rhs) override {
        rhs -= value;
    }
    void updateDual(float) override {}
};
void driven_and_covariant() {
    PhysicsWorld a(inertial(1. / 240)), b(inertial(1. / 240));
    const auto frame = avbd::normalize(avbd::quat{.5f, .1f, -.3f, 1});
    auto desc = top();
    auto ia = a.create_body(desc);
    desc.rotation = frame * desc.rotation;
    desc.angular_velocity = avbd::rotate(frame, desc.angular_velocity);
    auto ib = b.create_body(desc);
    avbd::float3 torque{.1f, .3f, -.2f};
    for (auto *world : {&a, &b})
        world->register_reference_history<Torque>([](auto &f) { return save_fields(f.value); },
                                                  [](const auto &) { return true; });
    new Torque(a, ia, torque);
    new Torque(b, ib, avbd::rotate(frame, torque));
    auto initial = momentum(a.state(ia));
    float worst = 0;
    for (int i = 0; i < 480; ++i) {
        a.step();
        b.step();
        auto sa = a.state(ia), sb = b.state(ib);
        worst = std::max(worst, avbd::length(momentum(sa) - initial - torque * float(a.time())));
        require(avbd::length(sb.angular_velocity - avbd::rotate(frame, sa.angular_velocity)) < .003f,
                "Angular response depends on world-axis alignment");
    }
    std::cout << "Driven top angular impulse error " << worst << '\n';
    require(worst < .002f, "External torque did not produce the matching angular impulse");
}
void angular_retry() {
    auto config = inertial(1. / 60);
    PhysicsWorld world(config);
    CpuPolicy retry_policy; retry_policy.preflight = false; world.set_cpu_policy(retry_policy);
    BodyDesc desc;
    desc.angular_velocity = {0, 0, 100};
    auto id = world.create_body(desc);
    auto initial = momentum(world.state(id));
    world.step();
    auto report = world.last_step_report();
    require(report.accepted && report.committed_substeps == 4 &&
                report.last_rejection == StepFailure::angular_prediction,
            "Fast angular prediction did not use bounded timestep subdivision");
    require(avbd::length(momentum(world.state(id)) - initial) < .001f,
            "Angular retry changed free-spin momentum");
    config.max_step_halvings = 1;
    PhysicsWorld exhausted(config);
    auto body = exhausted.create_body(desc);
    bool caught = false;
    try {
        exhausted.step();
    } catch (const StepRejected &e) {
        caught = e.reason == StepFailure::angular_prediction;
    }
    require(caught && exhausted.time() == 0 && exhausted.state(body).rotation.w == 1,
            "Exhausted angular prediction failed to restore the interval");
}
void offcentre_command() {
    PhysicsWorld world(inertial(1. / 240));
    auto id = world.create_body(top());
    const avbd::float3 impulse{.2f, -.1f, .4f}, point{.7f, .3f, .2f};
    auto expected = momentum(world.state(id)) + avbd::cross(point, impulse);
    world.enqueue({id, impulse, point, 0});
    for (int i = 0; i < 60; ++i)
        world.step();
    require(avbd::length(momentum(world.state(id)) - expected) < .0001f,
            "Off-centre command lost angular impulse on a rotating asymmetric body");
}
} // namespace
int main() {
    tensor();
    free_top();
    refinement();
    driven_and_covariant();
    angular_retry();
    offcentre_command();
    std::cout << "Rotation checks passed\n";
}
