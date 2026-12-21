#pragma once
#include <cstdint>

namespace fidgets::physics {
struct CollisionFilter {
    std::uint32_t category = 1, mask = UINT32_MAX;
    // Matching positive groups bypass masks; matching negative groups suppress
    // collision. Zero uses masks. This does not override mechanical exclusions.
    std::int32_t group = 0;
    bool operator==(CollisionFilter b) const {
        return category == b.category && mask == b.mask && group == b.group;
    }
};
inline bool allows_collision(CollisionFilter a, CollisionFilter b) {
    if (a.group != 0 && a.group == b.group)
        return a.group > 0;
    return (a.category & b.mask) != 0 && (b.category & a.mask) != 0;
}
} // namespace fidgets::physics
