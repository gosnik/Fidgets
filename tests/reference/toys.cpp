// Prints states of the archived sand and slime toys.
#include "material_toys.hpp"
#include <cstdio>

using namespace fidgets;

static void print(float3 v) { std::printf(" %.9g %.9g %.9g", v.x, v.y, v.z); }

int main() {
    for (int tool = 0; tool < 3; ++tool) {
        SandToy toy;
        toy.reset();
        toy.tool = tool;
        toy.sieve = tool == 1;
        for (int step = 0; step < 360; ++step) {
            if (step == 60) { toy.held = true; toy.target = {-.6f, .1f, .4f}; toy.previous_target = toy.target; }
            if (toy.held && tool != 2) {
                toy.previous_target = toy.target;
                toy.target.x += .003f;
            }
            if (tool == 2 && step % 12 == 0) toy.pour({.2f, .3f, 2.8f});
            if (step == 200) { toy.held = false; toy.tilt_x = .3f; toy.tilt_y = -.4f; }
            toy.step();
            if (step % 120 == 119) {
                std::printf("sand %d %d %zu", tool, step + 1, toy.grains.size());
                for (std::size_t i = 0; i < toy.grains.size(); i += 37) {
                    print(toy.grains[i].position); print(toy.grains[i].velocity); print(toy.grains[i].spin);
                }
                std::printf("\n");
            }
        }
    }
    for (int tool = 0; tool < 3; ++tool) {
        SlimeToy toy;
        toy.reset();
        toy.tool = tool;
        const float3 direction{0, 1, 0};
        for (int step = 0; step < 180; ++step) {
            if (step == 30) toy.begin_grab({.1f, -5, .8f}, direction);
            if (step > 30 && step < 120) toy.move_grab({.1f + .004f * (step - 30), -5, .8f + .006f * (step - 30)}, direction);
            if (step == 120) toy.held = false;
            toy.step();
            if (step % 60 == 59) {
                std::printf("slime %d %d %zu", tool, step + 1, toy.particles.size());
                for (std::size_t i = 0; i < toy.particles.size(); i += 23) {
                    const auto &p = toy.particles[i];
                    print(p.position); print(p.velocity); print(p.strain[1]); std::printf(" %.9g", p.volume);
                }
                std::printf("\n");
            }
        }
        const auto surface = toy.surface();
        std::printf("skin %d %zu", tool, surface.size());
        for (std::size_t i = 0; i < surface.size(); i += 397) {
            print(surface[i].position); print(surface[i].normal);
            std::printf(" %.9g %.9g", surface[i].u, surface[i].v);
        }
        std::printf("\n");
    }
}
