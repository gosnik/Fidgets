#pragma once
#include <cstdint>

namespace fidgets::physics::compute {
// Shared std430/WGSL storage element, independent of the graphics API.
struct alignas(16) Record {
    std::uint32_t x = 0, y = 0, z = 0, w = 0;
};
static_assert(sizeof(Record) == 16 && alignof(Record) == 16);
} // namespace fidgets::physics::compute
