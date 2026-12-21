// Trajectories of the retained C++ AVBD joints and springs, read by
// tests/robot_constraints.rs. See tests/reference/generate.sh.
#include "gear_constraint.hpp"
#include "mounted_spring.hpp"
#include "physics_engine/solvers/avbd_stages.hpp"
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>
using namespace fidgets;
using namespace fidgets::avbd;

struct Scene {
    Solver solver;
    std::vector<Rigid *> bodies;
    std::vector<Joint *> joints;
    GearConstraint *gear = nullptr;
    Scene(int iterations) {
        solver.clear();
        solver.defaultParams();
        solver.dt = 1.0f / 120.0f;
        solver.iterations = iterations;
        solver.gravity = -10.0f;
        solver.alpha = 0.85f;
        solver.betaLin = 10000.0f;
        solver.betaAng = 100.0f;
        solver.gamma = 0.999f;
    }
    Rigid *body(float3 size, float density, float3 position, float3 velocity = {0, 0, 0}, float3 spin = {0, 0, 0}) {
        auto *b = new Rigid(&solver, size, density, 0.5f, position, velocity);
        b->velocityAng = spin;
        bodies.push_back(b);
        return b;
    }
    Joint *joint(Rigid *a, Rigid *b, float3 ra, float3 rb, float linear, float angular, float fracture = INFINITY) {
        auto *j = new Joint(&solver, a, b, ra, rb, linear, angular, fracture);
        joints.push_back(j);
        return j;
    }
};

static void print(const char *kind, int step, const Scene &s) {
    for (std::size_t i = 0; i < s.bodies.size(); ++i) {
        const auto &b = *s.bodies[i];
        std::printf("%s %d %zu %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", kind, step, i,
                    b.positionLin.x, b.positionLin.y, b.positionLin.z, b.positionAng.x, b.positionAng.y, b.positionAng.z,
                    b.positionAng.w, b.velocityLin.x, b.velocityLin.y, b.velocityLin.z, b.velocityAng.x, b.velocityAng.y,
                    b.velocityAng.z, b.mass, b.moment.x, b.moment.y, b.moment.z);
    }
}

static void run(const char *name, Scene &s, int steps) {
    std::printf("case %s\n", name);
    print("initial", 0, s);
    for (std::size_t i = 0; i < s.joints.size(); ++i) std::printf("arm %d %zu %.9g\n", 0, i, s.joints[i]->torqueArm);
    physics::AvbdStages stages(s.solver);
    std::vector<bool> broken(s.joints.size());
    for (int step = 1; step <= steps; ++step) {
        // Keep retired joints alive so their break can be reported.
        stages.begin(nullptr, [](Force *) { return true; });
        // The Rust solver starts from free motion, not from the adaptive guess.
        for (auto *b : s.bodies)
            if (b->mass > 0) b->positionLin = b->inertialLin;
        for (int i = 0; i < s.solver.iterations; ++i) {
            stages.primal();
            stages.dual();
        }
        stages.finish();
        for (std::size_t i = 0; i < s.joints.size(); ++i)
            if (s.joints[i]->broken && !broken[i]) {
                broken[i] = true;
                std::printf("broke %d %zu\n", step, i);
            }
        if (step % 20) continue;
        print("body", step, s);
        for (std::size_t i = 0; i < s.joints.size(); ++i) {
            const auto &j = *s.joints[i];
            std::printf("joint %d %zu %.9g %.9g %.9g %.9g %.9g %.9g\n", step, i, j.lambdaLin.x, j.lambdaLin.y, j.lambdaLin.z,
                        j.lambdaAng.x, j.lambdaAng.y, j.lambdaAng.z);
        }
        if (s.gear) std::printf("gear %d 0 %.9g %.9g %.9g\n", step, s.gear->angleA, s.gear->angleB, s.gear->lambda);
    }
}

static const quat tilt = {0.f, 0.19866933f, 0.f, 0.98006658f};

int main() {
    {
        Scene s(20);
        auto *b = s.body({.6f, .3f, .2f}, 2.f, {1.f, 0, 2.f}, {0, 1.5f, 0}, {0, 0, 1.f});
        s.joint(nullptr, b, {.7f, .1f, 2.1f}, {-.3f, .1f, .1f}, INFINITY, 0);
        run("ball", s, 240);
    }
    {
        Scene s(20);
        auto *base = s.body({1, 1, 1}, 0, {0, 0, 0});
        base->positionAng = tilt;
        auto *b = s.body({.6f, .3f, .2f}, 2.f, {.8f, 0, .1f}, {0, .5f, 0}, {.5f, 0, 0});
        s.joint(base, b, {.5f, 0, 0}, {-.3f, 0, 0}, 400.f, 3.f);
        run("soft", s, 240);
    }
    {
        Scene s(20);
        auto *base = s.body({.5f, .4f, .2f}, 0, {0, 0, 0});
        auto *b = s.body({.6f, .3f, .2f}, 2.f, {.55f, 0, 0});
        s.joint(base, b, {.25f, 0, 0}, {-.3f, 0, 0}, INFINITY, INFINITY);
        run("weld", s, 240);
    }
    {
        Scene s(20);
        auto *base = s.body({.5f, .4f, .2f}, 0, {0, 0, 0});
        auto *b = s.body({.6f, .3f, .2f}, 2.f, {.55f, 0, 0});
        s.joint(base, b, {.25f, 0, 0}, {-.3f, 0, 0}, INFINITY, INFINITY, .11f);
        run("fracture", s, 120);
    }
    {
        Scene s(20);
        auto *b = s.body({.6f, .3f, .2f}, 2.f, {1.f, 0, 2.f}, {0, 1.f, 0}, {0, .5f, 0});
        new Spring(&s.solver, nullptr, b, {.2f, .1f, 2.5f}, {-.3f, .1f, .1f}, 30.f, .6f);
        run("spring", s, 240);
    }
    {
        Scene s(20);
        auto *base = s.body({1, 1, .2f}, 0, {0, 0, 0});
        auto *b = s.body({.8f, .8f, .2f}, 2.f, {.05f, 0, 1.f}, {.4f, .2f, 0});
        for (int i = 0; i < 4; ++i) {
            const float x = i & 1 ? .3f : -.3f, y = i & 2 ? .3f : -.3f;
            new MountedSpring(&s.solver, base, b, {x, y, .1f}, {x, y, -.1f}, 40.f, .9f, 25.f, .6f);
        }
        run("mounted", s, 240);
    }
    {
        // Bodies are visited last to first, so B leads each sweep here.
        Scene s(40);
        s.solver.gravity = 0;
        auto *a = s.body({1.f, 1.f, .2f}, 1.f, {0, 0, 0}, {0, 0, 0}, {0, 0, 7.f});
        auto *b = s.body({2.f, 2.f, .2f}, 1.f, {1.5f, 0, 0});
        for (auto *r : {a, b})
            for (float z : {-.1f, .1f}) {
                float3 p = r->positionLin;
                p.z = z;
                s.joint(nullptr, r, p, {0, 0, z}, INFINITY, 0);
            }
        s.gear = new GearConstraint(&s.solver, a, b, 2.f);
        run("gears", s, 480);
    }
    {
        Scene s(40);
        s.solver.gravity = 0;
        auto *a = s.body({.6f, .3f, .2f}, 2.f, {0, 0, 0}, {0, 0, 0}, {.5f, 1.f, 2.f});
        auto *b = s.body({.4f, .4f, .4f}, 1.f, {.5f, 0, 0}, {0, .5f, .2f});
        s.joint(a, b, {.3f, 0, 0}, {-.2f, 0, 0}, INFINITY, INFINITY);
        run("free_weld", s, 240);
    }
}
