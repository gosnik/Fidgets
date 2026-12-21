#pragma once
#include <stdexcept>
namespace fidgets::physics {
enum class StepFailure { none, nonfinite, collision_search, interface_residual, angular_prediction, granular_stability, mpm_stability };
class StepRejected : public std::runtime_error {
  public:
    StepRejected(StepFailure reason, const char *message) : std::runtime_error(message), reason(reason) {}
    const StepFailure reason;
};
} // namespace fidgets::physics
