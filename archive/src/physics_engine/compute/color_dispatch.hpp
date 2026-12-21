#pragma once
#include "record.hpp"
#include "sokol_gfx.h"
#include <cassert>

namespace fidgets::physics::compute {
// WebGPU command validation can dominate a sweep of many short indirect passes.
enum class ColorDispatchPolicy { automatic, direct, indirect };

// A color sweep uses single-group passes, one group per 128 bodies, and
// (above 4096 bodies) an intermediate reduction of those body groups.
struct ColorDispatch {
    sg_buffer commands{};
    unsigned color = 0;
    unsigned body_groups = 0;
    sg_view guarded_step{}; // GPU step settings followed by the color enable flag.

    void run(unsigned groups) const {
        if (!commands.id) {
            sg_dispatch(groups, 1, 1);
            return;
        }
        assert(groups == 1 || groups == body_groups || groups == (body_groups + 127) / 128);
        const unsigned slot = groups == 1 ? 0 : groups == body_groups ? 1 : 2;
        sg_dispatch_indirect(commands, (3 * color + slot) * sizeof(Record));
    }
};
} // namespace fidgets::physics::compute
