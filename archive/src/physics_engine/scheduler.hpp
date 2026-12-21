#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace fidgets::physics {
// Host submission budget, not a GPU accepted-time mirror. Keep excess elapsed
// time for subsequent frames. The backend alone decides whether a submitted
// interval commits. A throwing submission leaves that interval pending.
template <class Submit>
std::uint32_t submit_intervals(double &pending, double elapsed, double interval, std::uint32_t budget,
                               bool paused, Submit &&submit) {
    if (!std::isfinite(interval) || interval <= 0 || budget == 0 || !std::isfinite(pending) || pending < 0)
        throw std::invalid_argument("Invalid physics submission schedule");
    if (paused)
        return 0;
    if (!std::isfinite(elapsed) || elapsed < 0 || !std::isfinite(pending + elapsed))
        throw std::invalid_argument("Invalid elapsed physics time");
    pending += elapsed;
    std::uint32_t count = 0;
    while (count < budget && pending + interval * 1e-10 >= interval) {
        submit();
        pending = std::max(0.0, pending - interval);
        ++count;
    }
    return count;
}
} // namespace fidgets::physics
