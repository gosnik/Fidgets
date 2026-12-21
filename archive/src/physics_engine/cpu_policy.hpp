#pragma once
#include "step_failure.hpp"
#include <array>
#include <cstddef>
#include <cstdint>

namespace fidgets::physics {
// Runtime execution policy, separate from portable physical scene parameters.
struct CpuPolicy {
  bool profiling = false;
  bool sleeping = false;
  bool adaptive_iterations = false;
  bool preflight = true;
  unsigned minimum_iterations = 4;
  unsigned converged_iterations = 2;
  float linear_tolerance = 1e-5f;
  float angular_tolerance = 1e-5f;
  // Metres/second, radians/second, and seconds respectively.
  float sleep_linear_velocity = .01f;
  float sleep_angular_velocity = .01f;
  float sleep_delay = .5f;
};
struct CpuProfile {
  double total_ms = 0, checkpoint_ms = 0, commands_ms = 0;
  double broadphase_ms = 0, preparation_ms = 0, primal_ms = 0, dual_ms = 0,
         finish_ms = 0;
  double domains_ms = 0, validation_ms = 0;
  std::size_t bodies = 0, awake_bodies = 0, forces = 0, contacts = 0;
  std::size_t checkpoint_bytes = 0, buffer_growths = 0;
  std::size_t moved_proxies = 0, broadphase_rebuilds = 0,
              manifold_allocations = 0;
  std::uint32_t iterations = 0, attempts = 0, rejected_attempts = 0,
                preflight_level = 0;
};
struct CheckpointStatistics {
  std::size_t bytes = 0, buffer_growths = 0;
};
} // namespace fidgets::physics
