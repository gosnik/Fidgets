#pragma once
#include "xpbd.hpp"
#include "sokol_gfx.h"

namespace fidgets {
// GPU-resident state: compute and rendering share storage buffers, no readback.
// The caller chooses this implementation only when setup reports compute support.
class GpuXpbdChain {
public:
    bool setup(const XpbdChain& initial);
    void reset(const XpbdChain& initial);
    void step(const XpbdChain& parameters);
    void draw(); // inside a render pass, caller supplies viewport/scissor
    void shutdown();
    bool available() const { return ready_; }
private:
    bool ready_ = false;
    sg_buffer particles_{}, multipliers_{};
    sg_view particle_view_{}, multiplier_view_{};
    sg_pipeline predict_{}, solve_{}, finish_{}, display_{};
    sg_shader shaders_[4]{};
};
} // namespace fidgets
